"""Hybrid 2-Tier Branch Evaluator: Deterministic Fast-Path + Gray-Zone LLM Evaluator."""

from __future__ import annotations

from math import isclose
from typing import Any

from mas2.llm import LLMError, LLMGateway
from mas2.prompts import load_prompt
from mas2.schemas import (
    CompiledCandidate,
    EpochMetric,
    EvalDecision,
    LLMEvalOutput,
    TaskConfig,
)


def _measured(events: list[EpochMetric]) -> dict[int, EpochMetric]:
    return {e.epoch: e for e in events if e.val_accuracy is not None and e.val_loss is not None}


def _has_intrinsic_progress(events: list[EpochMetric], reinitialized: bool) -> bool:
    """Reject flat-line random-init resets that show zero internal loss decrease."""
    losses = [e.val_loss for e in events if e.val_loss is not None]
    if len(losses) < 2:
        return True
    if reinitialized:
        # A newly initialized branch must show real overall loss drop (blocks flat-line random-init traps
        # while allowing fast-converging branches whose final epoch plateaus after a large drop)
        return losses[-1] < losses[0] - 1e-3
    return losses[-1] < losses[0] - 1e-5 or losses[-1] < losses[-2] - 1e-5


def evaluate_round(
    spec: TaskConfig,
    control_events: list[EpochMetric],
    control_status: str,
    trial_results: dict[str, tuple[list[EpochMetric], bool]],
    candidates_by_id: dict[str, CompiledCandidate],
    comparison_epoch: int,
    hypothesis_map: dict[str, str],
    gateway: LLMGateway | None = None,
) -> tuple[EvalDecision, dict[str, Any]]:
    """
    Hybrid 2-Tier Evaluator:
      0. Numerical recovery: if control hit NUMERICAL_ERROR, promote best complete trial.
      1. Fast-Path PROMOTE: clear sustained val_accuracy gain over promotion_window AND
         intrinsic loss progress (prevents flat-line random-init traps; allows selu/arch warmup).
      2. Gray-Zone LLM Evaluator: if accuracy hasn't crossed the argmax boundary yet, but a
         trial has strictly decreasing val_loss beating a stagnant control -> ask LLM Evaluator.
      3. Fast-Path KEEP_MAIN: everything else (0 LLM cost, 0 false promotes on healthy runs).
    """
    base = _measured(control_events)
    trial_maps = {tid: _measured(evs) for tid, (evs, _) in trial_results.items()}
    endpoints = {tid: m[comparison_epoch] for tid, m in trial_maps.items() if comparison_epoch in m}

    # Tier 0: Numerical recovery
    if control_status == "NUMERICAL_ERROR":
        if endpoints:
            winner = min(endpoints, key=lambda t: (-endpoints[t].val_accuracy, endpoints[t].val_loss, t))
            dec = EvalDecision(
                decision="PROMOTE",
                selected_branch=winner,
                gain=None,
                mode="numerical_recovery",
                reason="Trial completed verification with finite metrics after control NUMERICAL_ERROR.",
            )
            return dec, {"mode": "numerical_recovery", "latency_seconds": 0.0}
        dec = EvalDecision(
            decision="INCONCLUSIVE",
            mode="incomplete",
            reason="Control hit NUMERICAL_ERROR and no trial completed the horizon.",
        )
        return dec, {"mode": "incomplete", "latency_seconds": 0.0}

    window = spec.policy.promotion_window
    epochs = list(range(comparison_epoch - window + 1, comparison_epoch + 1))
    threshold = max(spec.policy.min_gain, spec.policy.min_correct_gain / spec.val_samples)

    fast_eligible: dict[str, list[float]] = {}
    gray_candidates: list[str] = []
    paired_gains: dict[str, list[float]] = {}

    for tid, endpoint in endpoints.items():
        tmap = trial_maps[tid]
        if not all(ep in base and ep in tmap for ep in epochs):
            continue
        raw_evs, reinit = trial_results[tid]
        gains = [tmap[ep].val_accuracy - base[ep].val_accuracy for ep in epochs]
        paired_gains[tid] = [round(g, 4) for g in gains]
        intrinsic = _has_intrinsic_progress(raw_evs, reinitialized=reinit)

        # Tier 1: Fast-Path PROMOTE (sustained accuracy win + real loss progress)
        # Real progress = internal loss drop OR >=20% relative val_loss reduction below control,
        # which blocks flat-line random-init traps without rejecting fast-converged winners.
        acc_win = all(
            g > 0 and (g >= threshold or isclose(g, threshold, rel_tol=0.0, abs_tol=1e-12))
            for g in gains
        )
        clear_loss_advantage = endpoint.val_loss < base[comparison_epoch].val_loss * 0.8
        if acc_win and (intrinsic or clear_loss_advantage):
            fast_eligible[tid] = gains
            continue

        # Candidate for Tier 2 (Gray Zone): accuracy hasn't separated yet, but val_loss is
        # actively dropping inside the trial AND strictly lower than control at comparison_epoch
        losses = [e.val_loss for e in raw_evs if e.val_loss is not None]
        if (
            len(losses) >= 2
            and losses[-1] < losses[0] - 1e-3
            and losses[-1] < losses[-2] - 1e-4
            and endpoint.val_loss < base[comparison_epoch].val_loss - 1e-3
        ):
            gray_candidates.append(tid)

    if fast_eligible:
        winner = min(
            fast_eligible,
            key=lambda t: (-sum(fast_eligible[t]), -endpoints[t].val_accuracy, endpoints[t].val_loss, t),
        )
        dec = EvalDecision(
            decision="PROMOTE",
            selected_branch=winner,
            gain=round(fast_eligible[winner][-1], 4),
            mode="fast_path",
            reason="Trial met sustained accuracy gain across the comparison window with active loss progress.",
        )
        return dec, {
            "mode": "fast_path",
            "paired_gains": paired_gains,
            "threshold": threshold,
            "latency_seconds": 0.0,
        }

    # Tier 2: Gray-Zone LLM Evaluator
    if gray_candidates and spec.policy.use_llm_gray_zone and gateway is not None:
        def _curve(evs: list[EpochMetric]) -> list[dict[str, Any]]:
            return [
                {
                    "epoch": e.epoch,
                    "train_loss": round(e.train_loss, 4) if e.train_loss is not None else None,
                    "val_loss": round(e.val_loss, 4) if e.val_loss is not None else None,
                    "val_accuracy": round(e.val_accuracy, 4) if e.val_accuracy is not None else None,
                }
                for e in evs
            ]

        payload = {
            "dataset": spec.dataset,
            "comparison_epoch": comparison_epoch,
            "control_curve": _curve(control_events),
            "gray_zone_trials": [
                {
                    "trial_id": tid,
                    "diff": candidates_by_id[tid].diff if tid in candidates_by_id else {},
                    "hypothesis": hypothesis_map.get(candidates_by_id[tid].hypothesis_id, "") if tid in candidates_by_id else "",
                    "curve": _curve(trial_results[tid][0]),
                }
                for tid in gray_candidates
            ],
        }
        try:
            llm_out, meta = gateway.structured("evaluator", payload, LLMEvalOutput, load_prompt("evaluator"))
            latency = meta.get("latency_seconds", 0.0)
            explanation = meta.get("explanation", "") or f"LLM evaluator decided {llm_out.decision}."
            if llm_out.decision == "PROMOTE" and llm_out.selected_branch in gray_candidates:
                winner = llm_out.selected_branch
                gain = endpoints[winner].val_accuracy - base[comparison_epoch].val_accuracy
                dec = EvalDecision(
                    decision="PROMOTE",
                    selected_branch=winner,
                    gain=round(gain, 4),
                    mode="llm_gray_zone",
                    reason=explanation,
                )
                return dec, {
                    "mode": "llm_gray_zone",
                    "paired_gains": paired_gains,
                    "llm_output": llm_out.model_dump(),
                    "explanation": explanation,
                    "latency_seconds": latency,
                }
            dec = EvalDecision(
                decision="KEEP_MAIN",
                gain=0.0,
                mode="llm_gray_zone",
                reason=explanation,
            )
            return dec, {
                "mode": "llm_gray_zone",
                "paired_gains": paired_gains,
                "llm_output": llm_out.model_dump(),
                "explanation": explanation,
                "latency_seconds": latency,
            }
        except LLMError as exc:
            # Safe fallback to KEEP_MAIN on evaluator LLM error
            dec = EvalDecision(
                decision="KEEP_MAIN",
                gain=0.0,
                mode="llm_gray_zone",
                reason=f"Gray-zone LLM evaluator failed ({exc}); safely keeping main.",
            )
            return dec, {"mode": "llm_gray_zone", "error": str(exc), "latency_seconds": 0.0}

    # Tier 3: Fast-Path KEEP_MAIN or INCONCLUSIVE
    if paired_gains:
        dec = EvalDecision(
            decision="KEEP_MAIN",
            gain=0.0,
            mode="fast_path",
            reason="No trial met sustained accuracy gain or gray-zone loss-breakthrough criteria.",
        )
        return dec, {"mode": "fast_path", "paired_gains": paired_gains, "threshold": threshold, "latency_seconds": 0.0}

    dec = EvalDecision(
        decision="INCONCLUSIVE",
        mode="incomplete",
        reason="Paired verification window is incomplete.",
    )
    return dec, {"mode": "incomplete", "latency_seconds": 0.0}
