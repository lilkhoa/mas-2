"""Planner Agent and deterministic plan compiler/validator (3 proposals for 2 hypotheses)."""

from __future__ import annotations

from typing import Any

from mas2.llm import LLMError, LLMGateway
from mas2.prompts import load_prompt
from mas2.schemas import (
    CompiledCandidate,
    DiagnosisOutput,
    PlanOutput,
    TaskConfig,
    TrainingConfig,
    apply_changes,
    config_hash,
    training_capabilities,
)


class PlanValidationError(ValueError):
    """Raised when a Planner output violates schema, NO_OP, duplicate, or hypothesis coverage rules."""


def compile_plan(
    active: TrainingConfig,
    plan: PlanOutput,
    diagnosis: DiagnosisOutput,
) -> list[CompiledCandidate]:
    """Deterministically validate and compile 3 LLM proposals into concrete TrainingConfigs."""
    base_hash = config_hash(active)
    rank_by_id = {h.hypothesis_id: h.rank for h in diagnosis.hypotheses}
    seen_hashes: set[str] = set()
    covered_hyps: set[str] = set()
    candidates: list[CompiledCandidate] = []
    errors: list[str] = []

    for idx, prop in enumerate(plan.proposals, 1):
        if prop.hypothesis_id not in rank_by_id:
            errors.append(f"Proposal '{prop.proposal_id}' references unknown hypothesis_id '{prop.hypothesis_id}'.")
            continue
        try:
            updated_cfg, diff = apply_changes(active, prop.changes)
        except Exception as exc:
            errors.append(f"Proposal '{prop.proposal_id}' invalid patch: {exc}")
            continue
        cand_hash = config_hash(updated_cfg)
        if cand_hash in seen_hashes:
            errors.append(f"Proposal '{prop.proposal_id}' duplicates another candidate config ({cand_hash}).")
            continue
        seen_hashes.add(cand_hash)
        covered_hyps.add(prop.hypothesis_id)
        candidates.append(
            CompiledCandidate(
                trial_id=f"trial-{idx}",
                proposal_id=prop.proposal_id,
                proposal_order=idx,
                hypothesis_id=prop.hypothesis_id,
                hypothesis_rank=rank_by_id[prop.hypothesis_id],
                base_config_hash=base_hash,
                config_hash=cand_hash,
                training_config=updated_cfg,
                diff=diff,
                expected_effect=prop.expected_effect,
            )
        )

    if not candidates:
        raise PlanValidationError("; ".join(errors) or "Planner produced no valid candidates.")
    missing_hyps = set(rank_by_id) - covered_hyps
    if missing_hyps and len(candidates) < 2:
        raise PlanValidationError(f"Plan failed to cover hypotheses: {sorted(missing_hyps)}")
    return candidates


def plan_trials(
    spec: TaskConfig,
    diagnosis: DiagnosisOutput,
    current_config: TrainingConfig,
    model_summary: str,
    history: list[dict[str, Any]],
    remaining_epochs: int,
    gateway: LLMGateway,
) -> tuple[list[CompiledCandidate], dict[str, Any]]:
    """Call Planner Agent with up to 1 repair retry on validation errors."""
    total_latency = 0.0
    last_error: str | None = None
    last_response: dict[str, Any] | None = None

    for attempt in range(2):
        payload: dict[str, Any] = {
            "dataset": spec.dataset,
            "model_summary": model_summary,
            "diagnosis": diagnosis.model_dump(),
            "current_config": current_config.model_dump(),
            "capabilities": training_capabilities(),
            "history": history,
            "remaining_epochs": remaining_epochs,
        }
        if last_error:
            payload["repair_attempt"] = {"previous_response": last_response, "validation_error": last_error}
        try:
            plan, meta = gateway.structured("planner", payload, PlanOutput, load_prompt("planner"))
            total_latency += meta.get("latency_seconds", 0.0)
            last_response = plan.model_dump()
            candidates = compile_plan(current_config, plan, diagnosis)
            return candidates, {
                "outcome": "planned",
                "attempts": attempt + 1,
                "explanation": meta.get("explanation", ""),
                "plan": last_response,
                "latency_seconds": round(total_latency, 3),
            }
        except (LLMError, PlanValidationError) as exc:
            last_error = str(exc)

    return [], {
        "outcome": "planning_failed",
        "error": last_error,
        "latency_seconds": round(total_latency, 3),
    }
