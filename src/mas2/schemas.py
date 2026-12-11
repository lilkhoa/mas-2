"""Core data contracts, configuration hashing, and parameter capabilities for mas2."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# 1. Training & Task Configuration
# ---------------------------------------------------------------------------

class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Group 1: Optimization & LR
    optimizer: Literal["sgd", "adam", "adamw", "rmsprop"] = "sgd"
    learning_rate: float = Field(default=0.01, ge=0.0, le=10.0)
    momentum: float = Field(default=0.9, ge=0.0, lt=1.0)
    beta1: float = Field(default=0.9, ge=0.0, lt=1.0)
    beta2: float = Field(default=0.999, ge=0.0, lt=1.0)
    epsilon: float = Field(default=1e-8, gt=0.0, le=1.0)
    scheduler: Literal["none", "step", "cosine", "plateau"] = "none"
    scheduler_step_size: int = Field(default=30, ge=1, le=1000)
    scheduler_gamma: float = Field(default=0.1, gt=0.0, lt=1.0)
    scheduler_t_max: int = Field(default=100, ge=1, le=2000)
    scheduler_patience: int = Field(default=5, ge=1, le=100)

    # Group 2: Regularization & Generalization
    weight_decay: float = Field(default=0.0, ge=0.0, le=1.0)
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=0.5)
    early_stop_patience: int | None = Field(default=None, ge=2, le=200)

    # Group 3: Stability & Gradient Control
    grad_clip_norm: float | None = Field(default=None, gt=0.0, le=100.0)
    grad_clip_value: float | None = Field(default=None, gt=0.0, le=100.0)

    # Group 4: Batching
    batch_size: int = Field(default=64, ge=1, le=2048)
    gradient_accumulation: int = Field(default=1, ge=1, le=64)

    # Group 5: Architecture / Initialization
    hidden_activation: Literal["keep", "relu", "leaky_relu", "tanh", "sigmoid", "elu", "selu"] = "keep"
    use_batchnorm: bool = False
    weight_init: Literal["keep", "xavier", "kaiming", "lecun"] = "keep"


class PolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_epochs: int = Field(default=50, ge=1, le=2000)
    budget_seconds: float = Field(default=900.0, gt=0.0)
    max_trials: int = Field(default=1, ge=0, le=3)
    max_verification_epochs: int = Field(default=10, ge=2, le=50)
    promotion_window: int = Field(default=2, ge=1, le=5)
    min_gain: float = Field(default=0.005, ge=0.0, le=0.5)
    min_correct_gain: int = Field(default=3, ge=1, le=50)
    cooldown_rounds: int = Field(default=2, ge=0, le=20)
    intervention_cooldown_epochs: int = Field(default=5, ge=0, le=100)
    epoch_seconds_estimate: float = Field(default=2.0, gt=0.0)
    worker_overhead_seconds: float = Field(default=5.0, ge=0.0)
    safety_margin: float = Field(default=0.20, ge=0.0, le=1.0)
    use_llm_gray_zone: bool = True


class TaskConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: Literal["synthetic", "blobs", "circle", "mnist", "cifar10"] = "synthetic"
    data_dir: str = "data"
    device: Literal["cpu", "cuda", "auto"] = "auto"
    seed: int = 11
    train_samples: int = Field(default=700, ge=8)
    val_samples: int = Field(default=300, ge=8)
    observation_interval: int = Field(default=5, ge=1, le=20)
    window: int = Field(default=5, ge=2, le=20)
    model_id: str = "Qwen/Qwen3.5-4B"
    model_spec_path: str | None = None
    initial_weights_path: str | None = None
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)


# ---------------------------------------------------------------------------
# 2. Execution Telemetry & Checkpoints
# ---------------------------------------------------------------------------

class CheckpointRef(BaseModel):
    path: str
    epoch: int
    config_hash: str
    dataset_version: str


class EpochMetric(BaseModel):
    # Group 1: Training & validation performance
    epoch: int
    train_loss: float | None = None
    val_loss: float | None = None
    val_accuracy: float | None = None
    learning_rate: float | None = None
    # Group 2: Gradient & numerical stability (measured BEFORE clipping)
    grad_norm: float | None = None
    grad_first_last_ratio: float | None = None
    zero_grad_ratio: float | None = None
    numerical_error: bool = False
    # Group 3: Branch & checkpoint reference
    branch_id: str
    config_hash: str = ""
    checkpoint_path: str | None = None
    optimizer_steps: int = 0
    # Group 4: Resource & timing
    seconds: float = 0.0
    num_gpus: int = 0
    peak_vram_mb: float | None = None


class SegmentResult(BaseModel):
    status: Literal["COMPLETE", "NUMERICAL_ERROR", "EARLY_STOPPED", "BUDGET_EXHAUSTED", "FAILED"]
    events: list[EpochMetric] = Field(default_factory=list)
    checkpoint: CheckpointRef | None = None
    best_checkpoint: CheckpointRef | None = None
    training_config: TrainingConfig | None = None
    seconds: float = 0.0
    error: str | None = None
    weights_reinitialized: bool = False


class WindowEvidence(BaseModel):
    epochs: list[int]
    branch_id: str
    recent_events: list[EpochMetric]
    numerical_error: bool = False


# ---------------------------------------------------------------------------
# 3. Agent Outputs (Structured JSON Schemas)
# ---------------------------------------------------------------------------

class DetectionOutput(BaseModel):
    thought: str = Field(max_length=400)
    status: Literal["ABSTAIN", "DIAGNOSED"]
    evidence_epochs: list[int] = Field(default_factory=list, max_length=10)
    reason: str = Field(max_length=260)


class Hypothesis(BaseModel):
    hypothesis_id: str
    rank: int = Field(ge=1, le=3)
    cause: str = Field(max_length=220)
    mechanism: str = Field(max_length=320)
    evidence_epochs: list[int] = Field(min_length=1, max_length=10)
    confidence: float = Field(ge=0.0, le=1.0)


class DiagnosisOutput(BaseModel):
    thought: str = Field(max_length=400)
    hypotheses: list[Hypothesis] = Field(min_length=1, max_length=3)
    reason: str = Field(max_length=260)


class TrialProposal(BaseModel):
    proposal_id: str
    hypothesis_id: str
    changes: dict[str, Any]
    reason: str = Field(max_length=220)
    expected_effect: str = Field(max_length=220)


class PlanOutput(BaseModel):
    thought: str = Field(max_length=400)
    verification_epochs: int = Field(ge=1, le=50)
    proposals: list[TrialProposal] = Field(min_length=1, max_length=3)
    reason: str = Field(max_length=260)


class CompiledCandidate(BaseModel):
    trial_id: str
    proposal_id: str
    hypothesis_id: str
    hypothesis_rank: int
    base_config_hash: str
    config_hash: str
    training_config: TrainingConfig
    diff: dict[str, dict[str, Any]]
    reason: str
    expected_effect: str


class EvalDecision(BaseModel):
    decision: Literal["PROMOTE", "KEEP_MAIN", "INCONCLUSIVE"]
    selected_branch: str = "main"
    gain: float | None = None
    mode: Literal["numerical_recovery", "fast_path", "llm_gray_zone", "incomplete"] = "fast_path"
    reason: str


class LLMEvalOutput(BaseModel):
    thought: str = Field(max_length=400)
    decision: Literal["PROMOTE", "KEEP_MAIN"]
    selected_branch: str
    reason: str = Field(max_length=260)


# ---------------------------------------------------------------------------
# 4. Configuration Utilities & Parameter Families
# ---------------------------------------------------------------------------

FIELD_FAMILY: dict[str, str] = {
    "hidden_activation": "architecture",
    "use_batchnorm": "architecture",
    "weight_init": "architecture",
    "learning_rate": "optimization",
    "optimizer": "optimization",
    "momentum": "optimization",
    "beta1": "optimization",
    "beta2": "optimization",
    "epsilon": "optimization",
    "scheduler": "optimization",
    "scheduler_step_size": "optimization",
    "scheduler_gamma": "optimization",
    "scheduler_t_max": "optimization",
    "scheduler_patience": "optimization",
    "weight_decay": "regularization",
    "label_smoothing": "regularization",
    "early_stop_patience": "regularization",
    "grad_clip_norm": "stability",
    "grad_clip_value": "stability",
    "batch_size": "batching",
    "gradient_accumulation": "batching",
}


def patch_family(diff: dict[str, Any] | None) -> frozenset[str]:
    if not isinstance(diff, dict) or not diff:
        return frozenset({"other"})
    return frozenset(FIELD_FAMILY.get(k, "other") for k in diff)


def config_hash(cfg: TrainingConfig | dict[str, Any]) -> str:
    data = cfg.model_dump(mode="json") if isinstance(cfg, TrainingConfig) else cfg
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def apply_changes(base: TrainingConfig, changes: dict[str, Any]) -> tuple[TrainingConfig, dict[str, dict[str, Any]]]:
    if not changes:
        raise ValueError("Patch changes cannot be empty (NO_OP).")
    raw = base.model_dump()
    diff: dict[str, dict[str, Any]] = {}
    for key, val in changes.items():
        if key not in raw:
            raise ValueError(f"Unknown training config field: '{key}'")
        if raw[key] != val:
            diff[key] = {"before": raw[key], "after": val}
            raw[key] = val
    if not diff:
        raise ValueError("Patch produces no change from active config (NO_OP).")
    updated = TrainingConfig.model_validate(raw)
    return updated, diff


def training_capabilities() -> dict[str, Any]:
    return {
        "optimization": {
            "optimizer": ["sgd", "adam", "adamw", "rmsprop"],
            "learning_rate": "float in [0.0, 10.0]",
            "momentum": "float in [0.0, 1.0) (sgd/rmsprop)",
            "beta1": "float in [0.0, 1.0) (adam/adamw)",
            "beta2": "float in [0.0, 1.0) (adam/adamw)",
            "epsilon": "float in (0.0, 1.0]",
            "scheduler": ["none", "step", "cosine", "plateau"],
        },
        "regularization": {
            "weight_decay": "float in [0.0, 1.0]",
            "label_smoothing": "float in [0.0, 0.5)",
            "early_stop_patience": "int in [2, 200] or null",
        },
        "stability": {
            "grad_clip_norm": "float in (0.0, 100.0] or null",
            "grad_clip_value": "float in (0.0, 100.0] or null",
        },
        "batching": {
            "batch_size": "int in [1, 2048]",
            "gradient_accumulation": "int in [1, 64]",
        },
        "architecture": {
            "hidden_activation": ["keep", "relu", "leaky_relu", "tanh", "sigmoid", "elu", "selu"],
            "use_batchnorm": "bool",
            "weight_init": ["keep", "xavier", "kaiming", "lecun"],
        },
    }
