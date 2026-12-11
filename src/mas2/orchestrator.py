"""Clean main orchestration loop for mas2."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from filelock import FileLock

from mas2.agents.analysis import analyze
from mas2.agents.evaluator import evaluate_round
from mas2.agents.planner import plan_trials
from mas2.controller import BudgetLedger, admit_candidates, update_epoch_estimate
from mas2.llm import LLMGateway, LLMSettings
from mas2.memory import SharedMemory
from mas2.schemas import (
    CheckpointRef,
    EpochMetric,
    SegmentResult,
    TaskConfig,
    TrainingConfig,
    WindowEvidence,
    config_hash,
)
from mas2.training.datasets import prepare_dataset
from mas2.training.models import describe_model
from mas2.training.worker import resolve_device, run_training_segment


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _append_event(log_path: Path, kind: str, **payload: Any) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"kind": kind, **payload}
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_experiment(
    spec: TaskConfig,
    run_dir: str | Path,
    *,
    resume: bool = False,
    gateway: LLMGateway | None = None,
    worker_fn: Callable[..., SegmentResult] = run_training_segment,
) -> dict[str, Any]:
    """Execute a full cost-aware MAS training run with checkpoint durability."""
    directory = Path(run_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / "run.lock"), timeout=0):
        return _run_locked(
            spec,
            directory,
            resume=resume,
            gateway=gateway or LLMGateway(LLMSettings.from_env(spec.model_id)),
            worker_fn=worker_fn,
        )


def _run_locked(
    spec: TaskConfig,
    directory: Path,
    *,
    resume: bool,
    gateway: LLMGateway,
    worker_fn: Callable[..., SegmentResult],
) -> dict[str, Any]:
    state_path = directory / "state.json"
    log_path = directory / "events.jsonl"
    memory = SharedMemory(directory / "memory.sqlite")
    policy = spec.policy
    device = resolve_device(spec.device)
    model_summary = describe_model(spec)
    context_key = f"{spec.dataset}:{spec.seed}:{spec.train_samples}:{spec.val_samples}:{model_summary}"

    if state_path.exists():
        if not resume:
            raise ValueError(f"Run already exists at {directory}; pass resume=True or choose a new directory.")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["status"] in ("COMPLETED", "EARLY_STOPPED"):
            return state
        active = TrainingConfig.model_validate(state["active_config"])
        checkpoint = CheckpointRef.model_validate(state["checkpoint"]) if state.get("checkpoint") else None
        history = [EpochMetric.model_validate(e) for e in state.get("history", [])]
    else:
        manifest = prepare_dataset(spec)
        _write_json(directory / "config.json", spec.model_dump(mode="json"))
        _write_json(directory / "dataset_manifest.json", manifest)
        active = spec.training.model_copy(deep=True)
        checkpoint = None
        history = []
        state = {
            "status": "RUNNING",
            "device": device,
            "model_summary": model_summary,
            "epoch": 0,
            "round": 0,
            "best_accuracy": -1.0,
            "best_checkpoint": None,
            "checkpoint": None,
            "active_config": active.model_dump(mode="json"),
            "active_config_hash": config_hash(active),
            "epoch_estimate": policy.epoch_seconds_estimate,
            "has_measured_epoch": False,
            "next_analysis_epoch": 0,
            "consecutive_rejects": 0,
            "llm_seconds": 0.0,
            "wall_seconds": 0.0,
            "budget": BudgetLedger(policy.budget_seconds).snapshot(),
            "history": [],
            "reason": "",
        }

    ledger = BudgetLedger(policy.budget_seconds, state["budget"]["consumed"])
    estimate = float(state.get("epoch_estimate", policy.epoch_seconds_estimate))
    has_measured = bool(state.get("has_measured_epoch", False))
    started = time.monotonic()
    prev_wall = float(state.get("wall_seconds", 0.0))

    def save(**updates: Any) -> None:
        state.update(updates)
        state.update(
            checkpoint=checkpoint.model_dump(mode="json") if checkpoint else None,
            active_config=active.model_dump(mode="json"),
            active_config_hash=config_hash(active),
            epoch_estimate=round(estimate, 3),
            has_measured_epoch=has_measured,
            budget=ledger.snapshot(),
            history=[e.model_dump(mode="json") for e in history],
            wall_seconds=round(prev_wall + time.monotonic() - started, 3),
        )
        _write_json(state_path, state)

    def commit_segment(seg: SegmentResult) -> None:
        nonlocal checkpoint, active, estimate, has_measured
        if not seg.events or not seg.checkpoint or not seg.training_config:
            return
        checkpoint = seg.checkpoint
        active = seg.training_config
        history.extend(seg.events)
        state["epoch"] = checkpoint.epoch
        accs = [e.val_accuracy for e in seg.events if e.val_accuracy is not None]
        if accs and max(accs) > state["best_accuracy"]:
            state["best_accuracy"] = max(accs)
            state["best_checkpoint"] = (seg.best_checkpoint or checkpoint).model_dump(mode="json")
        estimate = update_epoch_estimate(estimate, seg.seconds, len(seg.events), has_measured)
        has_measured = True

    save(status="RUNNING")
    numerical_attempts = 0

    while state["epoch"] < policy.max_epochs:
        remaining = policy.max_epochs - state["epoch"]
        epochs_to_run = min(spec.observation_interval, remaining)
        requested = (estimate * epochs_to_run + policy.worker_overhead_seconds) * (1.0 + policy.safety_margin)
        if epochs_to_run > 1 and requested > ledger.available:
            epochs_to_run = 1
            requested = (estimate + policy.worker_overhead_seconds) * (1.0 + policy.safety_margin)
        if not ledger.reserve("main", requested):
            save(status="BUDGET_EXHAUSTED", reason="Insufficient worker budget for another epoch.")
            return state

        seg_dir = directory / "segments" / f"main-after-{state['epoch']:04d}"
        seg = worker_fn(spec, checkpoint, epochs_to_run, "main", seg_dir, requested, training_config=active)
        ledger.settle("main", seg.seconds)
        _append_event(log_path, "segment", status=seg.status, epochs=len(seg.events), seconds=round(seg.seconds, 3))
        commit_segment(seg)
        save()

        if seg.status == "NUMERICAL_ERROR":
            if numerical_attempts >= 2:
                save(status="NUMERICAL_ERROR", reason=seg.error or "Numerical error persisted after recovery.")
                return state
            numerical_attempts += 1
            failed_ev = EpochMetric(epoch=state["epoch"] + 1, branch_id="main", learning_rate=active.learning_rate, config_hash=config_hash(active))
            recent = history[-(spec.window - 1):] if spec.window > 1 else []
            recent = [*recent, failed_ev]
            evidence = WindowEvidence(epochs=[e.epoch for e in recent], branch_id="main", recent_events=recent, numerical_error=True)
        elif seg.status == "EARLY_STOPPED":
            save(status="EARLY_STOPPED", reason="Early stopping criterion reached.")
            return state
        elif seg.status != "COMPLETE":
            save(status=seg.status, reason=seg.error or "Main segment did not complete.")
            return state
        else:
            numerical_attempts = 0
            remaining = policy.max_epochs - state["epoch"]
            if remaining < policy.promotion_window:
                continue
            if state["epoch"] < state.get("next_analysis_epoch", 0):
                _append_event(log_path, "observation_deferred", epoch=state["epoch"], next_epoch=state["next_analysis_epoch"])
                continue
            recent = history[-spec.window:]
            evidence = WindowEvidence(epochs=[e.epoch for e in recent], branch_id="main", recent_events=recent, numerical_error=False)

        # --- MAS Round ---
        state["round"] += 1
        round_id = state["round"]
        prev_records = memory.retrieve(context_key, round_id, limit=6)
        progress_info = {
            "completed_epochs": state["epoch"],
            "max_epochs": policy.max_epochs,
            "first_val_accuracy": round(history[0].val_accuracy, 4) if history and history[0].val_accuracy is not None else None,
            "best_val_accuracy": round(state["best_accuracy"], 4) if state["best_accuracy"] >= 0 else None,
        }

        detection, diagnosis, ana_meta = analyze(
            spec, evidence, active, model_summary, prev_records, progress_info, gateway
        )
        state["llm_seconds"] += ana_meta.get("latency_seconds", 0.0)
        _append_event(log_path, "analysis", round=round_id, metadata=ana_meta)

        if diagnosis is None:
            save()
            continue

        remaining = policy.max_epochs - state["epoch"]
        if policy.max_trials <= 0 or (not evidence.numerical_error and remaining < policy.promotion_window):
            save()
            continue

        # Adaptive minimum verification horizon: 10 epochs on fast datasets, promotion_window on slow ones
        min_h = 1 if evidence.numerical_error else policy.promotion_window
        if (
            not evidence.numerical_error
            and estimate <= 5.0
            and policy.max_verification_epochs >= 8
            and remaining >= policy.max_verification_epochs
        ):
            min_h = min(10, policy.max_verification_epochs)

        candidates, req_h, plan_meta = plan_trials(
            spec, diagnosis, active, model_summary, prev_records, remaining, min_h, gateway
        )
        state["llm_seconds"] += plan_meta.get("latency_seconds", 0.0)
        _append_event(log_path, "planning", round=round_id, metadata=plan_meta)
        if not candidates:
            save()
            continue

        base_hash = config_hash(active)
        cooldown_blocks = memory.exact_cooldown_blocks(
            context_key, base_hash, {c.trial_id: c.config_hash for c in candidates}, round_id, policy.cooldown_rounds
        )
        deprioritized = memory.recently_rejected_families(context_key, base_hash, round_id, policy.cooldown_rounds)
        admission = admit_candidates(
            candidates,
            req_h,
            ledger=ledger,
            policy=policy,
            epoch_estimate=estimate,
            remaining_epochs=remaining,
            round_id=round_id,
            current_config=active,
            train_samples=spec.train_samples,
            cooldown_blocks=cooldown_blocks,
            deprioritized_families=deprioritized,
            min_horizon=1 if evidence.numerical_error else policy.promotion_window,
        )
        _append_event(log_path, "admission", round=round_id, admission=admission.to_dict())
        if not admission.approved:
            save()
            continue

        # --- Paired Verification (Control + Admitted Trials from same checkpoint) ---
        round_dir = directory / "rounds" / f"round-{round_id:03d}"
        h = admission.horizon
        ctrl_budget = ledger.reservations.get(admission.control_key, policy.budget_seconds) if admission.control_key else policy.budget_seconds
        ctrl_seg = worker_fn(spec, checkpoint, h, "control", round_dir / "control", ctrl_budget, training_config=active)
        if admission.control_key:
            ledger.settle(admission.control_key, ctrl_seg.seconds)

        trial_segs: dict[str, SegmentResult] = {}
        trial_eval_input: dict[str, tuple[list[EpochMetric], bool]] = {}
        for cand in admission.approved:
            tkey = admission.trial_keys[cand.trial_id]
            tbudget = ledger.reservations.get(tkey, policy.budget_seconds)
            tseg = worker_fn(spec, checkpoint, h, cand.trial_id, round_dir / cand.trial_id, tbudget, training_config=cand.training_config)
            ledger.settle(tkey, tseg.seconds)
            trial_segs[cand.trial_id] = tseg
            if tseg.status == "COMPLETE":
                trial_eval_input[cand.trial_id] = (tseg.events, tseg.weights_reinitialized)

        comp_epoch = state["epoch"] + h
        cands_by_id = {c.trial_id: c for c in admission.approved}
        hyp_map = {h_item.hypothesis_id: f"{h_item.cause}: {h_item.mechanism}" for h_item in diagnosis.hypotheses}
        verdict, eval_meta = evaluate_round(
            spec,
            ctrl_seg.events if ctrl_seg.status == "COMPLETE" else [],
            ctrl_seg.status,
            trial_eval_input,
            cands_by_id,
            comp_epoch,
            hyp_map,
            gateway=gateway,
        )
        state["llm_seconds"] += eval_meta.get("latency_seconds", 0.0)
        _append_event(
            log_path,
            "evaluation",
            round=round_id,
            horizon=h,
            comparison_epoch=comp_epoch,
            verdict=verdict.model_dump(mode="json"),
            metadata=eval_meta,
            control_events=[e.model_dump(mode="json") for e in ctrl_seg.events],
            trial_events={tid: [e.model_dump(mode="json") for e in ts.events] for tid, ts in trial_segs.items()},
        )

        # Record full closed-loop trajectory into SharedMemory
        ctrl_end = ctrl_seg.events[-1] if ctrl_seg.events else None
        for cand in admission.approved:
            ts = trial_segs[cand.trial_id]
            status = "ACCEPT" if (verdict.decision == "PROMOTE" and verdict.selected_branch == cand.trial_id) else (
                "REJECT" if ts.status == "COMPLETE" else "FAILED"
            )
            t_start = ts.events[0] if ts.events else None
            t_end = ts.events[-1] if ts.events else None
            memory.record(
                context_key,
                round_id,
                base_hash,
                cand.config_hash,
                status=status,
                diff=cand.diff,
                verification_epochs=h,
                hypothesis_cause=hyp_map.get(cand.hypothesis_id, ""),
                ctrl_acc_end=ctrl_end.val_accuracy if ctrl_end else None,
                trial_acc_start=t_start.val_accuracy if t_start else None,
                trial_acc_end=t_end.val_accuracy if t_end else None,
                ctrl_loss_end=ctrl_end.val_loss if ctrl_end else None,
                trial_loss_start=t_start.val_loss if t_start else None,
                trial_loss_end=t_end.val_loss if t_end else None,
                seconds=ts.seconds,
                reason=verdict.reason,
            )

        selected_seg = trial_segs[verdict.selected_branch] if verdict.decision == "PROMOTE" else ctrl_seg
        if selected_seg.status == "COMPLETE":
            commit_segment(selected_seg)
            if verdict.decision == "PROMOTE":
                numerical_attempts = 0
                state["consecutive_rejects"] = 0
                cooldown = policy.intervention_cooldown_epochs
            else:
                rejects = state.get("consecutive_rejects", 0) + 1
                state["consecutive_rejects"] = rejects
                cooldown = policy.intervention_cooldown_epochs * (2 ** min(rejects - 1, 3))
            state["next_analysis_epoch"] = state["epoch"] + cooldown
        save()

        if ctrl_seg.status == "NUMERICAL_ERROR":
            if verdict.decision == "PROMOTE" and selected_seg.status == "COMPLETE":
                continue
            if numerical_attempts >= 2:
                save(status="NUMERICAL_ERROR", reason="Control hit NUMERICAL_ERROR and no trial recovered.")
                return state
        elif ctrl_seg.status != "COMPLETE":
            save(status="INCONCLUSIVE", reason=f"Control ended with status={ctrl_seg.status}.")
            return state

    save(status="COMPLETED", reason="Configured max_epochs reached.")
    return state
