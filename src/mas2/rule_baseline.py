"""Fair PyTorch Rule-Based (AUTOTRAINER-style) baseline under the same BudgetLedger & worker."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from mas2.controller import BudgetLedger
from mas2.schemas import (
    CheckpointRef,
    EpochMetric,
    SegmentResult,
    TaskConfig,
    TrainingConfig,
    apply_changes,
    config_hash,
)
from mas2.training.datasets import prepare_dataset
from mas2.training.worker import resolve_device, run_training_segment


def detect_rule_symptom(
    events: list[EpochMetric],
    status: str,
    completed_epochs: int,
    max_epochs: int,
    best_accuracy: float,
) -> str | None:
    """AUTOTRAINER-style fixed-threshold symptom detector."""
    if status == "NUMERICAL_ERROR":
        return "explode"
    if not events:
        return None

    recent = events[-5:]
    losses = [e.val_loss for e in recent if e.val_loss is not None]
    accs = [e.val_accuracy for e in recent if e.val_accuracy is not None]
    gnorms = [e.grad_norm for e in recent if e.grad_norm is not None]
    ratios = [e.grad_first_last_ratio for e in recent if e.grad_first_last_ratio is not None]
    zeros = [e.zero_grad_ratio for e in recent if e.zero_grad_ratio is not None]

    # 1. Exploding gradient / post-explosion dying ReLU
    if any(g > 100.0 for g in gnorms) or any(l > 1e4 for l in losses):
        return "explode"
    if zeros and zeros[-1] >= 0.95 and (not accs or accs[-1] <= 0.25):
        return "explode"

    # 2. Vanishing gradient
    if len(recent) >= 3 and (
        (ratios and ratios[-1] < 1e-3 and best_accuracy < 0.80)
        or (gnorms and max(gnorms) < 1e-4 and best_accuracy < 0.80)
    ):
        return "vanish"

    # 3. Oscillating / unstable loss or accuracy drop
    if len(losses) >= 4:
        diffs = [losses[i + 1] - losses[i] for i in range(len(losses) - 1)]
        sign_flips = sum(1 for i in range(len(diffs) - 1) if diffs[i] * diffs[i + 1] < 0)
        amp = (max(losses) - min(losses)) / max(min(losses), 1e-6)
        if sign_flips >= 2 and amp > 0.10:
            return "unstable"
    if accs and best_accuracy > 0.5 and (best_accuracy - accs[-1]) > 0.05:
        return "unstable"

    # 4. Slow convergence / not converging
    if len(recent) >= 5 and len(losses) >= 5 and len(accs) >= 5:
        loss_drop = losses[0] - losses[-1]
        acc_gain = max(accs) - accs[0]
        if completed_epochs >= 10 and best_accuracy < 0.85 and loss_drop < 1e-3 and acc_gain < 0.005:
            return "not_converge"
        if completed_epochs >= max(10, int(0.20 * max_epochs)) and best_accuracy < 0.45 and acc_gain < 0.02:
            return "not_converge"

    return None


def _priority_solutions(symptom: str, base_cfg: TrainingConfig) -> list[dict[str, Any]]:
    """AUTOTRAINER-style fixed-order solution lists per symptom (mapped to TrainingConfig)."""
    lr = base_cfg.learning_rate
    bs = base_cfg.batch_size

    if symptom == "explode":
        return [
            {"grad_clip_norm": 1.0},
            {"learning_rate": max(1e-6, round(lr * 0.1, 8))},
            {"use_batchnorm": True},
            {"hidden_activation": "relu", "weight_init": "kaiming"},
            {"learning_rate": max(1e-6, round(lr * 0.01, 8)), "grad_clip_norm": 1.0},
            {"optimizer": "adam", "learning_rate": 0.001, "grad_clip_norm": 1.0},
            {"hidden_activation": "selu", "weight_init": "kaiming", "learning_rate": 0.001},
        ]
    if symptom == "vanish":
        return [
            {"use_batchnorm": True},
            {"hidden_activation": "selu", "weight_init": "kaiming"},
            {"hidden_activation": "relu", "weight_init": "kaiming"},
            {"optimizer": "adam", "learning_rate": 0.001},
            {"weight_init": "xavier", "use_batchnorm": True},
            {"learning_rate": min(0.01, round(lr * 10.0, 8))},
        ]
    if symptom == "not_converge":
        return [
            {"learning_rate": min(0.01, round(lr * 10.0, 8))},
            {"optimizer": "adam", "learning_rate": 0.001},
            {"use_batchnorm": True},
            {"learning_rate": min(0.01, round(lr * 100.0, 8))},
            {"hidden_activation": "relu", "weight_init": "kaiming", "learning_rate": 0.001},
            {"batch_size": max(16, bs // 2)},
            {"optimizer": "sgd", "learning_rate": 0.01, "momentum": 0.9},
        ]
    if symptom == "unstable":
        return [
            {"learning_rate": max(1e-5, round(lr * 0.1, 8))},
            {"grad_clip_norm": 1.0},
            {"batch_size": min(512, bs * 2)},
            {"optimizer": "adam", "learning_rate": 0.001},
            {"scheduler": "plateau", "scheduler_gamma": 0.5, "scheduler_patience": 5},
        ]
    return []


def run_rule_baseline(
    spec: TaskConfig,
    run_dir: str | Path,
    *,
    worker_fn: Callable[..., SegmentResult] = run_training_segment,
) -> dict[str, Any]:
    """
    Execute AUTOTRAINER-style rule-based repair under the exact same budget_seconds as MAS2:
    - Monitors every observation_interval epochs (or immediately on NUMERICAL_ERROR).
    - When a fixed-threshold symptom fires, applies the next untried solution in the priority
      list and restarts training from epoch 0 (no paired control branch, no LLM).
    - Tracks best_accuracy across the active run and strictly enforces BudgetLedger(budget_seconds).
    """
    directory = Path(run_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    prepare_dataset(spec)
    policy = spec.policy
    device = resolve_device(spec.device)
    spec = spec.model_copy(update={"device": device})

    ledger = BudgetLedger(policy.budget_seconds)
    base_cfg = spec.training.model_copy(deep=True)
    active_cfg = base_cfg.model_copy(deep=True)
    tried_hashes: set[str] = {config_hash(base_cfg)}

    checkpoint: CheckpointRef | None = None
    history: list[EpochMetric] = []
    epoch = 0
    best_acc = -1.0
    overall_best_acc = -1.0
    interventions = 0
    detected_symptoms: list[str] = []
    applied_patches: list[dict[str, Any]] = []
    status = "RUNNING"
    started = time.monotonic()

    seg_idx = 0
    while epoch < policy.max_epochs:
        if ledger.available <= 1.0:
            status = "BUDGET_EXHAUSTED"
            break

        remaining = policy.max_epochs - epoch
        step_epochs = min(spec.observation_interval, remaining)
        seg_idx += 1
        seg_dir = directory / "segments" / f"seg-{seg_idx:04d}-ep{epoch:04d}"
        seg = worker_fn(
            spec,
            checkpoint,
            step_epochs,
            f"rule-s{seg_idx}",
            seg_dir,
            ledger.available,
            training_config=active_cfg,
        )
        ledger.settle(f"seg-{seg_idx}", seg.seconds)

        if seg.events:
            history.extend(seg.events)
            checkpoint = seg.checkpoint
            epoch = checkpoint.epoch if checkpoint else epoch + len(seg.events)
            accs = [e.val_accuracy for e in seg.events if e.val_accuracy is not None]
            if accs:
                seg_max = max(accs)
                if seg_max > best_acc:
                    best_acc = seg_max
                if seg_max > overall_best_acc:
                    overall_best_acc = seg_max

        if seg.status == "BUDGET_EXHAUSTED":
            status = "BUDGET_EXHAUSTED"
            break
        if seg.status == "EARLY_STOPPED":
            status = "EARLY_STOPPED"
            break

        symptom = detect_rule_symptom(history, seg.status, epoch, policy.max_epochs, best_acc)
        if symptom is not None:
            detected_symptoms.append(symptom)
            # Pick next untried solution in fixed priority order
            chosen_cfg: TrainingConfig | None = None
            chosen_patch: dict[str, Any] | None = None
            for patch in _priority_solutions(symptom, base_cfg):
                try:
                    cand_cfg, diff = apply_changes(base_cfg, patch)
                except ValueError:
                    continue
                if not diff:
                    continue
                ch = config_hash(cand_cfg)
                if ch in tried_hashes:
                    continue
                tried_hashes.add(ch)
                chosen_cfg = cand_cfg
                chosen_patch = patch
                break

            if chosen_cfg is not None:
                interventions += 1
                applied_patches.append({"symptom": symptom, "at_epoch": epoch, "patch": chosen_patch})
                # AUTOTRAINER restarts training from epoch 0 with the patched configuration
                active_cfg = chosen_cfg
                checkpoint = None
                history = []
                epoch = 0
                best_acc = -1.0
                continue
            elif seg.status == "NUMERICAL_ERROR":
                status = "NUMERICAL_ERROR"
                break

        if seg.status != "COMPLETE":
            status = seg.status
            break
    else:
        status = "COMPLETED"

    summary = {
        "mode": "rule_autotrainer_900s",
        "status": status,
        "epochs_completed": epoch,
        "interventions": interventions,
        "detected_symptoms": detected_symptoms,
        "applied_patches": applied_patches,
        "best_accuracy": best_acc if best_acc >= 0 else None,
        "overall_best_accuracy": overall_best_acc if overall_best_acc >= 0 else None,
        "worker_seconds": round(ledger.consumed, 3),
        "wall_seconds": round(time.monotonic() - started, 3),
        "final_config": active_cfg.model_dump(mode="json"),
    }
    (directory / "config.json").write_text(json.dumps(spec.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    (directory / "rule_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
