"""Two-stage Analysis Agent: Detection (WHAT) -> Diagnosis (WHY)."""

from __future__ import annotations

from typing import Any

from mas2.llm import LLMError, LLMGateway
from mas2.prompts import load_prompt
from mas2.schemas import (
    DetectionOutput,
    DiagnosisOutput,
    TaskConfig,
    TrainingConfig,
    WindowEvidence,
)


def _format_events(evidence: WindowEvidence) -> list[dict[str, Any]]:
    rows = []
    for e in evidence.recent_events:
        rows.append({
            "epoch": e.epoch,
            "train_loss": round(e.train_loss, 4) if e.train_loss is not None else None,
            "val_loss": round(e.val_loss, 4) if e.val_loss is not None else None,
            "val_accuracy": round(e.val_accuracy, 4) if e.val_accuracy is not None else None,
            "grad_norm": round(e.grad_norm, 4) if e.grad_norm is not None else None,
            "grad_first_last_ratio": round(e.grad_first_last_ratio, 4) if e.grad_first_last_ratio is not None else None,
            "zero_grad_ratio": round(e.zero_grad_ratio, 4) if e.zero_grad_ratio is not None else None,
            "learning_rate": e.learning_rate,
        })
    return rows


def analyze(
    spec: TaskConfig,
    evidence: WindowEvidence,
    current_config: TrainingConfig,
    model_summary: str,
    history: list[dict[str, Any]],
    training_progress: dict[str, Any],
    gateway: LLMGateway,
) -> tuple[DetectionOutput | None, DiagnosisOutput | None, dict[str, Any]]:
    """Run Detection, then Diagnosis if DIAGNOSED. NUMERICAL_ERROR skips Detection directly to Diagnosis."""
    total_latency = 0.0
    events_view = _format_events(evidence)

    # Stage 1: Detection (bypassed on deterministic NUMERICAL_ERROR)
    if evidence.numerical_error:
        detection = DetectionOutput(
            thought="Worker reported NUMERICAL_ERROR (NaN/Inf loss or gradient).",
            status="DIAGNOSED",
            evidence_epochs=evidence.epochs[-1:],
            reason="Phát hiện lỗi tràn số (NUMERICAL_ERROR: loss/accuracy không hữu hạn).",
        )
        det_meta: dict[str, Any] = {"skipped": True, "reason": "numerical_error"}
    else:
        det_payload = {
            "dataset": spec.dataset,
            "model_summary": model_summary,
            "training_progress": training_progress,
            "numerical_error": False,
            "recent_events": events_view,
        }
        try:
            detection, det_meta = gateway.structured(
                "detection", det_payload, DetectionOutput, load_prompt("detection")
            )
            total_latency += det_meta.get("latency_seconds", 0.0)
        except LLMError as exc:
            return None, None, {"outcome": "detection_failed", "error": str(exc), "latency_seconds": total_latency}

    if detection.status == "ABSTAIN":
        return detection, None, {
            "outcome": "abstained",
            "detection": detection.model_dump(),
            "latency_seconds": round(total_latency, 3),
        }

    # Stage 2: Diagnosis (1..3 ranked root-cause hypotheses grounded in config + closed-loop memory)
    diag_payload = {
        "dataset": spec.dataset,
        "model_summary": model_summary,
        "detection": detection.model_dump(),
        "current_config": current_config.model_dump(),
        "recent_events": events_view,
        "training_progress": training_progress,
        "history": history,
    }
    try:
        diagnosis, diag_meta = gateway.structured(
            "diagnosis", diag_payload, DiagnosisOutput, load_prompt("diagnosis")
        )
        total_latency += diag_meta.get("latency_seconds", 0.0)
    except LLMError as exc:
        return detection, None, {
            "outcome": "diagnosis_failed",
            "error": str(exc),
            "detection": detection.model_dump(),
            "latency_seconds": round(total_latency, 3),
        }

    # Normalize unique ranks 1..N deterministically
    sorted_hyps = sorted(diagnosis.hypotheses, key=lambda h: h.rank)
    normalized = [h.model_copy(update={"rank": i}) for i, h in enumerate(sorted_hyps, 1)]
    diagnosis = diagnosis.model_copy(update={"hypotheses": normalized})

    return detection, diagnosis, {
        "outcome": "diagnosed",
        "detection": detection.model_dump(),
        "diagnosis": diagnosis.model_dump(),
        "latency_seconds": round(total_latency, 3),
    }
