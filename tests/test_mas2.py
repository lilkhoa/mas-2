"""Unit and end-to-end tests for mas2."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from mas2.agents.evaluator import evaluate_round
from mas2.agents.planner import compile_plan
from mas2.controller import BudgetLedger, admit_candidates, update_epoch_estimate
from mas2.memory import SharedMemory
from mas2.orchestrator import run_experiment
from mas2.schemas import (
    CompiledCandidate,
    DiagnosisOutput,
    EpochMetric,
    Hypothesis,
    LLMEvalOutput,
    PlanOutput,
    PolicyConfig,
    TaskConfig,
    TrainingConfig,
    TrialProposal,
)
from mas2.training.datasets import prepare_dataset
from mas2.training.worker import run_training_segment


def _m(ep: int, acc: float, loss: float, branch: str = "main") -> EpochMetric:
    return EpochMetric(epoch=ep, branch_id=branch, train_loss=loss, val_loss=loss, val_accuracy=acc, learning_rate=0.01, grad_norm=0.2)


def test_ema_epoch_estimate_adapts_downward():
    # First real measurement replaces an overly conservative initial guess (25s -> 12s)
    est = update_epoch_estimate(25.0, segment_seconds=60.0, segment_epochs=5, has_measured=False)
    assert abs(est - 12.0) < 1e-6
    # Subsequent measurement smooths with EMA
    est2 = update_epoch_estimate(est, segment_seconds=50.0, segment_epochs=5, has_measured=True, alpha=0.4)
    assert abs(est2 - 11.2) < 1e-6


def test_controller_shrinks_horizon_and_rotates_family(tmp_path: Path):
    active = TrainingConfig()
    diag = DiagnosisOutput(
        hypotheses=[
            Hypothesis(hypothesis_id="h1", rank=1, cause="Activation"),
            Hypothesis(hypothesis_id="h2", rank=2, cause="LR"),
        ],
    )
    plan = PlanOutput(
        proposals=[
            TrialProposal(proposal_id="p1", hypothesis_id="h1", changes={"hidden_activation": "relu"}),
            TrialProposal(proposal_id="p2", hypothesis_id="h1", changes={"hidden_activation": "selu"}),
            TrialProposal(proposal_id="p3", hypothesis_id="h2", changes={"learning_rate": 0.05}),
        ],
    )
    cands = compile_plan(active, plan, diag)
    assert len(cands) == 3

    mem = SharedMemory(tmp_path / "mem.sqlite")
    mem.record("ctx", 1, cands[0].base_config_hash, "other-arch", status="REJECT", diff={"hidden_activation": {"before": "keep", "after": "tanh"}}, verification_epochs=5)
    deprioritized = mem.recently_rejected_families("ctx", cands[0].base_config_hash, round_id=2, cooldown_rounds=2)

    # Budget only allows H=3 (not H=5): with epoch_est=10s, overhead=5s, margin=0.2 -> H=3 needs (35+35+15)*1.2 = 102s
    ledger = BudgetLedger(total_seconds=115.0)
    policy = PolicyConfig(max_trials=1, promotion_window=2, worker_overhead_seconds=5.0, safety_margin=0.2)
    adm = admit_candidates(
        cands, 5, ledger=ledger, policy=policy, epoch_estimate=10.0,
        remaining_epochs=20, round_id=2, current_config=active, train_samples=64,
        deprioritized_families=deprioritized,
    )
    assert adm.horizon == 3
    assert len(adm.approved) == 1
    assert adm.approved[0].proposal_id == "p3"  # Rotated from architecture (p1, p2) to optimization (p3)!


def test_evaluator_rejects_flatline_random_init_trap():
    spec = TaskConfig(dataset="circle", val_samples=300)
    ctrl = [_m(9, 0.4867, 0.7952, "control"), _m(10, 0.4867, 0.7952, "control")]
    # Reinitialized relu sits completely flat at ln(2) ~ 0.6936 with +3 lucky samples -> must KEEP_MAIN!
    flat_trial = [_m(1, 0.4967, 0.6936, "t1"), _m(9, 0.4967, 0.6936, "t1"), _m(10, 0.4967, 0.6936, "t1")]
    verdict, _ = evaluate_round(spec, ctrl, "COMPLETE", {"t1": (flat_trial, True)}, {}, 10, {}, gateway=None)
    assert verdict.decision == "KEEP_MAIN"


def test_evaluator_promotes_selu_with_strong_acc_and_dropping_loss():
    spec = TaskConfig(dataset="circle", val_samples=300)
    ctrl = [_m(9, 0.4967, 0.6932, "control"), _m(10, 0.4967, 0.6932, "control")]
    # Mirrors 023 selu: +5.67% acc on both epochs and loss plummeting 0.78 -> 0.7035 -> 0.6971
    selu_trial = [_m(1, 0.49, 0.78, "t1"), _m(9, 0.5533, 0.7035, "t1"), _m(10, 0.5533, 0.6971, "t1")]
    verdict, _ = evaluate_round(spec, ctrl, "COMPLETE", {"t1": (selu_trial, True)}, {}, 10, {}, gateway=None)
    assert verdict.decision == "PROMOTE"
    assert verdict.mode == "fast_path"


def test_evaluator_calls_llm_in_gray_zone_and_skips_llm_on_healthy():
    spec = TaskConfig(dataset="circle", val_samples=300)
    calls = []

    class MockGW:
        def structured(self, role, payload, schema_cls, prompt):
            calls.append(role)
            return LLMEvalOutput(decision="PROMOTE", selected_branch="t1"), {"explanation": "Real learning breakthrough.", "latency_seconds": 0.1}

    # Gray zone (020/021 Round 1): acc flat, but val_loss drops steeply 0.75 -> 0.7116 -> 0.7085 vs frozen 0.7508
    ctrl = [_m(9, 0.5067, 0.7508, "control"), _m(10, 0.5067, 0.7508, "control")]
    lr_trial = [_m(1, 0.50, 0.7500, "t1"), _m(9, 0.4967, 0.7116, "t1"), _m(10, 0.5000, 0.7085, "t1")]
    verdict, _ = evaluate_round(spec, ctrl, "COMPLETE", {"t1": (lr_trial, False)}, {}, 10, {}, gateway=MockGW())
    assert verdict.decision == "PROMOTE"
    assert verdict.mode == "llm_gray_zone"
    assert calls == ["evaluator"]

    # Healthy run where trial is worse -> must NOT call LLM (0 extra cost!)
    calls.clear()
    ctrl_h = [_m(9, 0.87, 0.41, "control"), _m(10, 0.87, 0.41, "control")]
    bad_trial = [_m(1, 0.80, 0.55, "t1"), _m(9, 0.82, 0.49, "t1"), _m(10, 0.83, 0.48, "t1")]
    verdict_h, _ = evaluate_round(spec, ctrl_h, "COMPLETE", {"t1": (bad_trial, False)}, {}, 10, {}, gateway=MockGW())
    assert verdict_h.decision == "KEEP_MAIN"
    assert verdict_h.mode == "fast_path"
    assert calls == []


def test_worker_keeps_val_loss_unsmoothed(tmp_path: Path):
    spec = TaskConfig(
        dataset="synthetic", data_dir=str(tmp_path / "data"), device="cpu",
        train_samples=16, val_samples=16, training=TrainingConfig(learning_rate=0.1, batch_size=4),
    )
    prepare_dataset(spec)
    # Train 3 epochs so logits are non-uniform, then compare smoothing=0 vs smoothing=0.2 at lr=0
    pre = run_training_segment(spec, None, 3, "main", tmp_path / "pre", 60.0)
    assert pre.status == "COMPLETE"
    c1 = run_training_segment(spec, pre.checkpoint, 1, "c1", tmp_path / "c1", 60.0, training_config=TrainingConfig(learning_rate=0.0, batch_size=4))
    c2 = run_training_segment(spec, pre.checkpoint, 1, "c2", tmp_path / "c2", 60.0, training_config=TrainingConfig(learning_rate=0.0, batch_size=4, label_smoothing=0.2))
    assert c1.status == c2.status == "COMPLETE"
    assert abs(c1.events[0].val_loss - c2.events[0].val_loss) < 1e-6
    assert abs(c1.events[0].train_loss - c2.events[0].train_loss) > 1e-4


def test_end_to_end_orchestration_closed_loop_memory_and_backoff(tmp_path: Path):
    admitted_proposals = []

    class FakeGW:
        def structured(self, role, payload, schema_cls, prompt):
            if role == "detection":
                eps = [e["epoch"] for e in payload["recent_events"]]
                data = {"status": "DIAGNOSED", "evidence_epochs": eps}
            elif role == "diagnosis":
                eps = [e["epoch"] for e in payload["recent_events"]]
                data = {
                    "hypotheses": [
                        {"hypothesis_id": "h1", "rank": 1, "cause": "Reg"},
                        {"hypothesis_id": "h2", "rank": 2, "cause": "Clip"},
                    ],
                }
            elif role == "planner":
                data = {
                    "proposals": [
                        {"proposal_id": "p1", "hypothesis_id": "h1", "changes": {"weight_decay": 0.001}},
                        {"proposal_id": "p2", "hypothesis_id": "h1", "changes": {"weight_decay": 0.01}},
                        {"proposal_id": "p3", "hypothesis_id": "h2", "changes": {"grad_clip_norm": 5.0}},
                    ],
                }
            else:
                data = {"decision": "KEEP_MAIN", "selected_branch": "main"}
            return schema_cls.model_validate(data), {"explanation": f"Mock {role}", "latency_seconds": 0.05}

    spec = TaskConfig(
        dataset="synthetic", data_dir=str(tmp_path / "data"), device="cpu",
        train_samples=16, val_samples=16, observation_interval=1, window=2,
        training=TrainingConfig(learning_rate=0.0),
        policy=PolicyConfig(
            max_epochs=12, budget_seconds=300.0, max_trials=1, verification_epochs=2,
            promotion_window=2, intervention_cooldown_epochs=2, epoch_seconds_estimate=4.0,
            worker_overhead_seconds=4.0,
        ),
    )
    run_dir = tmp_path / "run"
    state = run_experiment(spec, run_dir, gateway=FakeGW())
    assert state["status"] == "COMPLETED"
    assert state["consecutive_rejects"] == 2
    events = [json.loads(l) for l in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    for e in events:
        if e["kind"] == "admission" and e["admission"]["approved"]:
            admitted_proposals.append(e["admission"]["approved"][0]["proposal_id"])
    assert admitted_proposals == ["p1", "p3"]

    # Verify closed-loop memory stored full loss trajectory fields
    mem = SharedMemory(run_dir / "memory.sqlite")
    recs = mem.retrieve(f"synthetic:11:16:16:{state['model_summary']}", before_round=99, limit=10)
    assert len(recs) == 2
    assert all("trial_loss_start" in r and "trial_loss_end" in r and "ctrl_loss_end" in r for r in recs)


def test_collector_records_all_four_telemetry_groups_in_shared_memory(tmp_path: Path):
    from mas2.collector import Collector

    spec = TaskConfig(
        dataset="synthetic", data_dir=str(tmp_path / "data"), device="cpu",
        train_samples=16, val_samples=16,
        training=TrainingConfig(learning_rate=0.05, batch_size=4, grad_clip_norm=0.01),
    )
    prepare_dataset(spec)
    seg = run_training_segment(spec, None, 2, "main", tmp_path / "seg", 60.0)
    assert seg.status == "COMPLETE" and len(seg.events) == 2

    mem = SharedMemory(tmp_path / "mem.sqlite")
    collector = Collector(mem)
    collector.record_segment("ctx", seg, branch_id="main")
    win = collector.build_window("ctx", branch_id="main", window=5)
    assert win.epochs == [1, 2]
    e2 = win.recent_events[-1]
    # Group 1: performance
    assert e2.train_loss is not None and e2.val_loss is not None and e2.val_accuracy is not None
    # Group 2: pre-clip grad norm (> clip threshold 0.01), first/last layer ratio, zero-grad ratio
    assert e2.grad_norm is not None and e2.grad_norm > 0.01
    assert e2.grad_first_last_ratio is not None and e2.grad_first_last_ratio >= 0.0
    assert e2.zero_grad_ratio is not None and 0.0 <= e2.zero_grad_ratio <= 1.0
    # Group 3: branch, config_hash, checkpoint_path, cumulative optimizer_steps
    assert e2.branch_id == "main" and e2.config_hash and e2.checkpoint_path is not None
    assert e2.optimizer_steps == 8  # 16 samples / batch_size 4 = 4 steps/epoch * 2 epochs
    # Group 4: timing & resource
    assert e2.seconds > 0.0 and e2.num_gpus == 0


def test_parse_explained_json_extracts_explanation_and_json():
    from mas2.llm import parse_explained_json
    from mas2.schemas import DetectionOutput

    raw = (
        "GIẢI THÍCH: Mô hình kẹt ở val_accuracy 0.503 và val_loss đứng yên 0.693.\n"
        'OUTPUT: {"status": "DIAGNOSED", "evidence_epochs": [6, 10]}'
    )
    parsed, explanation = parse_explained_json(raw, DetectionOutput)
    assert parsed.status == "DIAGNOSED"
    assert parsed.evidence_epochs == [6, 10]
    assert "0.503" in explanation

    # Also handles markdown code fence cleanly
    fenced = 'GIẢI THÍCH: Ổn định.\nOUTPUT:\n```json\n{"status": "ABSTAIN", "evidence_epochs": [1, 5]}\n```'
    parsed2, exp2 = parse_explained_json(fenced, DetectionOutput)
    assert parsed2.status == "ABSTAIN" and exp2 == "Ổn định."


def test_rmsprop_momentum_toggle_resumes_without_keyerror(tmp_path: Path):
    spec = TaskConfig(
        dataset="synthetic",
        train_samples=32,
        val_samples=16,
        device="cpu",
        training=TrainingConfig(optimizer="rmsprop", learning_rate=0.01, momentum=0.0, batch_size=8),
        policy=PolicyConfig(max_epochs=6, budget_seconds=60.0),
    )
    seg1 = run_training_segment(spec, None, 2, "main", tmp_path / "seg1", 30.0)
    assert seg1.status == "COMPLETE" and seg1.checkpoint is not None
    new_cfg = spec.training.model_copy(update={"momentum": 0.9})
    seg2 = run_training_segment(spec, seg1.checkpoint, 2, "trial", tmp_path / "seg2", 30.0, training_config=new_cfg)
    assert seg2.status == "COMPLETE" and len(seg2.events) == 2


def test_diagnosis_output_fills_missing_rank():
    diag = DiagnosisOutput.model_validate({
        "hypotheses": [
            {"hypothesis_id": "h1", "rank": 1, "cause": "LR too high"},
            {"hypothesis_id": "h2", "cause": "Missing grad clipping"},
        ]
    })
    assert [h.rank for h in diag.hypotheses] == [1, 2]


def test_evaluator_promotes_fast_converged_reinitialized_branch():
    """Cases 033 & 006 regression: branch recovering immediately in ep 1 with huge loss advantage must PROMOTE."""
    spec = TaskConfig(dataset="synthetic", train_samples=1000, val_samples=1000)
    ctrl = [EpochMetric(epoch=ep, branch_id="control", val_loss=3.06, val_accuracy=0.10) for ep in range(21, 31)]
    # Exact 033 R2 pattern: ep 21 already 0.138 (96%), ep 30 also 0.138 (96%) -> losses[-1] == losses[0]
    trial = [
        EpochMetric(epoch=21, branch_id="trial-1", val_loss=0.138, val_accuracy=0.96),
        EpochMetric(epoch=29, branch_id="trial-1", val_loss=0.092, val_accuracy=0.98),
        EpochMetric(epoch=30, branch_id="trial-1", val_loss=0.138, val_accuracy=0.96),
    ]
    cand = CompiledCandidate(
        trial_id="trial-1", proposal_id="p1", hypothesis_id="h1", hypothesis_rank=1,
        base_config_hash="base", config_hash="new",
        training_config=TrainingConfig(learning_rate=0.01, weight_init="kaiming"),
        diff={"learning_rate": {"before": 1.0, "after": 0.01}, "weight_init": {"before": "keep", "after": "kaiming"}},
    )
    verdict, _ = evaluate_round(spec, ctrl, "COMPLETE", {"trial-1": (trial, True)}, {"trial-1": cand}, 30, {"h1": "dying ReLU"})
    assert verdict.decision == "PROMOTE"
    assert verdict.selected_branch == "trial-1"


def test_rule_baseline_recovers_numerical_error_and_respects_budget(tmp_path: Path):
    from mas2.rule_baseline import run_rule_baseline
    from mas2.schemas import CheckpointRef, SegmentResult

    spec = TaskConfig(
        dataset="synthetic",
        train_samples=32,
        val_samples=16,
        device="cpu",
        observation_interval=2,
        training=TrainingConfig(optimizer="sgd", learning_rate=0.01, batch_size=8),
        policy=PolicyConfig(max_epochs=6, budget_seconds=60.0),
    )

    calls = {"n": 0}

    def fake_worker(s, start, epochs, branch_id, out_dir, budget_seconds, training_config=None):
        calls["n"] += 1
        cfg = training_config or s.training
        # Fail with NUMERICAL_ERROR until grad_clip_norm is enabled (1st priority solution for explode)
        if cfg.grad_clip_norm is None:
            return SegmentResult(status="NUMERICAL_ERROR", events=[], seconds=1.0, training_config=cfg)
        start_ep = start.epoch if start else 0
        evs = [_m(start_ep + k, 0.75 + 0.02 * (start_ep + k), 0.50 - 0.05 * (start_ep + k), branch_id) for k in range(1, epochs + 1)]
        ckpt = CheckpointRef(path=str(out_dir / "fake.pt"), epoch=start_ep + epochs, config_hash="h", dataset_version="v")
        return SegmentResult(status="COMPLETE", events=evs, checkpoint=ckpt, training_config=cfg, seconds=1.0)

    res = run_rule_baseline(spec, tmp_path / "rule_run", worker_fn=fake_worker)
    assert res["status"] == "COMPLETED"
    assert res["interventions"] == 1
    assert res["applied_patches"][0]["symptom"] == "explode"
    assert res["applied_patches"][0]["patch"] == {"grad_clip_norm": 1.0}
    assert res["best_accuracy"] >= 0.80
    assert res["worker_seconds"] <= spec.policy.budget_seconds



