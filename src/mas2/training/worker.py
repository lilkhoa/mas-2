"""PyTorch training segment worker with fixed unsmoothed val_loss and checkpoint forking."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from mas2.schemas import CheckpointRef, EpochMetric, SegmentResult, TaskConfig, TrainingConfig, config_hash
from mas2.training.datasets import load_datasets
from mas2.training.models import create_model


def resolve_device(requested: str) -> str:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _make_optimizer(model: nn.Module, cfg: TrainingConfig) -> torch.optim.Optimizer:
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.learning_rate, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2), eps=cfg.epsilon, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2), eps=cfg.epsilon, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "rmsprop":
        return torch.optim.RMSprop(model.parameters(), lr=cfg.learning_rate, momentum=cfg.momentum, eps=cfg.epsilon, weight_decay=cfg.weight_decay)
    raise ValueError(f"Unsupported optimizer: {cfg.optimizer}")


def _make_scheduler(optimizer: torch.optim.Optimizer, cfg: TrainingConfig):
    if cfg.scheduler == "none":
        return None
    if cfg.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.scheduler_step_size, gamma=cfg.scheduler_gamma)
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.scheduler_t_max)
    if cfg.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=cfg.scheduler_gamma, patience=cfg.scheduler_patience)
    raise ValueError(f"Unsupported scheduler: {cfg.scheduler}")


def _apply_optimizer_params(optimizer: torch.optim.Optimizer, cfg: TrainingConfig) -> None:
    for group in optimizer.param_groups:
        group["lr"] = cfg.learning_rate
        group["weight_decay"] = cfg.weight_decay
        if cfg.optimizer in ("sgd", "rmsprop"):
            group["momentum"] = cfg.momentum
        if cfg.optimizer in ("adam", "adamw"):
            group["betas"] = (cfg.beta1, cfg.beta2)
        if cfg.optimizer in ("adam", "adamw", "rmsprop"):
            group["eps"] = cfg.epsilon


def run_training_segment(
    spec: TaskConfig,
    start: CheckpointRef | None,
    epochs: int,
    branch_id: str,
    output_dir: str | Path,
    budget_seconds: float,
    training_config: TrainingConfig | None = None,
) -> SegmentResult:
    began = time.monotonic()
    deadline = began + budget_seconds
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if budget_seconds <= 0:
        return SegmentResult(status="BUDGET_EXHAUSTED")

    device = resolve_device(spec.device)
    random.seed(spec.seed)
    np.random.seed(spec.seed)
    torch.manual_seed(spec.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(spec.seed)
        torch.backends.cudnn.benchmark = False

    train_ds, val_ds, ds_version = load_datasets(spec)
    generator = torch.Generator().manual_seed(spec.seed)

    previous = torch.load(start.path, map_location=device, weights_only=False) if start else None
    old_cfg = TrainingConfig.model_validate(previous["training_config"]) if previous else spec.training
    cfg = (training_config or old_cfg).model_copy(deep=True)
    model = create_model(spec, cfg).to(device)

    arch_changed = bool(
        previous and (
            old_cfg.hidden_activation != cfg.hidden_activation
            or old_cfg.use_batchnorm != cfg.use_batchnorm
            or old_cfg.weight_init != cfg.weight_init
        )
    )
    reinit_triggered = bool(previous and cfg.weight_init != "keep" and old_cfg.weight_init != cfg.weight_init)

    if previous and not reinit_triggered:
        if hasattr(model, "load_compatible_state"):
            model.load_compatible_state(previous["model"])
        else:
            model.load_state_dict(previous["model"])

    optimizer = _make_optimizer(model, cfg)
    momentum_toggled = bool(previous and ((old_cfg.momentum > 0.0) != (cfg.momentum > 0.0)))
    optimizer_reset = bool(previous and (old_cfg.optimizer != cfg.optimizer or arch_changed or momentum_toggled))
    if previous and not optimizer_reset:
        optimizer.load_state_dict(previous["optimizer"])
    _apply_optimizer_params(optimizer, cfg)

    scheduler = _make_scheduler(optimizer, cfg)
    if previous and scheduler is not None and not optimizer_reset and old_cfg.scheduler == cfg.scheduler and previous.get("scheduler"):
        scheduler.load_state_dict(previous["scheduler"])

    start_epoch = int(previous["epoch"]) if previous else 0
    total_steps = int(previous.get("optimizer_steps", 0)) if previous else 0
    best_val_loss = float(previous.get("best_val_loss", float("inf"))) if previous else float("inf")
    bad_epochs = int(previous.get("bad_epochs", 0)) if previous else 0
    if previous and config_hash(cfg) != config_hash(old_cfg):
        best_val_loss, bad_epochs = float("inf"), 0

    if previous:
        random.setstate(previous["python_rng"])
        np.random.set_state(previous["numpy_rng"])
        torch.set_rng_state(previous["torch_rng"].cpu())
        generator.set_state(previous["generator_state"].cpu())
        if device == "cuda" and previous.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in previous["cuda_rng"]])

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, generator=generator, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    # Train loss may use label_smoothing; validation loss is ALWAYS unsmoothed for fair cross-branch comparison
    train_ce = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    val_ce = nn.CrossEntropyLoss()
    bce = nn.BCEWithLogitsLoss()

    def loss_and_correct(logits: torch.Tensor, targets: torch.Tensor, *, training: bool) -> tuple[torch.Tensor, int]:
        if logits.ndim == 2 and logits.shape[1] == 1:
            yf = targets.float().unsqueeze(1)
            if training and cfg.label_smoothing > 0:
                yf = yf * (1.0 - cfg.label_smoothing) + 0.5 * cfg.label_smoothing
            lv = bce(logits, yf)
            preds = (logits.squeeze(1) >= 0.0).long()
            return lv, int((preds == targets).sum().item())
        lv = (train_ce if training else val_ce)(logits, targets)
        return lv, int((logits.argmax(1) == targets).sum().item())

    target_epoch = min(start_epoch + epochs, spec.policy.max_epochs)
    events: list[EpochMetric] = []
    last_ckpt: CheckpointRef | None = None
    best_ckpt: CheckpointRef | None = None
    best_acc = -1.0
    cfg_h = config_hash(cfg)
    status = "COMPLETE"
    error_msg: str | None = None

    num_gpus = 1 if device == "cuda" else 0

    def _measure_pre_clip_gradients() -> tuple[float, float | None, float]:
        """Measure pre-clip L2 grad norm, first/last weight layer grad ratio, and zero-grad fraction."""
        sq_sum = 0.0
        zero_elems = 0
        total_elems = 0
        layer_norms: list[float] = []
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            g = param.grad.detach()
            gn_sq = float(g.pow(2).sum().item())
            sq_sum += gn_sq
            if param.ndim >= 2:  # weight matrices / conv kernels
                layer_norms.append(math.sqrt(gn_sq))
                zero_elems += int((g == 0).sum().item())
                total_elems += g.numel()
        total_norm = math.sqrt(sq_sum)
        ratio = None
        if len(layer_norms) >= 2 and layer_norms[-1] > 1e-12:
            ratio = layer_norms[0] / layer_norms[-1]
        zero_ratio = (zero_elems / total_elems) if total_elems > 0 else 0.0
        return total_norm, ratio, zero_ratio

    for current in range(start_epoch + 1, target_epoch + 1):
        if time.monotonic() + 0.2 >= deadline:
            status = "BUDGET_EXHAUSTED"
            break
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        ep_start = time.monotonic()
        model.train()
        tr_loss_sum = 0.0
        tr_count = 0
        grad_sum = 0.0
        ratio_sum = 0.0
        ratio_count = 0
        zero_ratio_sum = 0.0
        step_count = 0
        numerical = False
        optimizer.zero_grad(set_to_none=True)

        for b_idx, (x, y) in enumerate(train_loader):
            if time.monotonic() + 0.2 >= deadline:
                status = "BUDGET_EXHAUSTED"
                break
            x, y = x.to(device), y.to(device)
            loss, _ = loss_and_correct(model(x), y, training=True)
            if not torch.isfinite(loss):
                numerical = True
                break
            (loss / cfg.gradient_accumulation).backward()
            tr_loss_sum += float(loss.item()) * x.size(0)
            tr_count += x.size(0)

            if (b_idx + 1) % cfg.gradient_accumulation == 0 or (b_idx + 1) == len(train_loader):
                pre_norm, fl_ratio, z_ratio = _measure_pre_clip_gradients()
                if not math.isfinite(pre_norm):
                    numerical = True
                    break
                if cfg.grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                if cfg.grad_clip_value is not None:
                    torch.nn.utils.clip_grad_value_(model.parameters(), cfg.grad_clip_value)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                grad_sum += pre_norm
                if fl_ratio is not None and math.isfinite(fl_ratio):
                    ratio_sum += fl_ratio
                    ratio_count += 1
                zero_ratio_sum += z_ratio
                step_count += 1
                total_steps += 1

        if numerical:
            status = "NUMERICAL_ERROR"
            error_msg = f"Non-finite loss or gradient at epoch {current}."
            break
        if status == "BUDGET_EXHAUSTED":
            break

        # Validation pass (unsmoothed)
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_count = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                vloss, vcorr = loss_and_correct(logits, y, training=False)
                if not torch.isfinite(vloss):
                    numerical = True
                    break
                val_loss_sum += float(vloss.item()) * x.size(0)
                val_correct += vcorr
                val_count += x.size(0)

        if numerical or val_count == 0:
            status = "NUMERICAL_ERROR"
            error_msg = f"Non-finite validation loss at epoch {current}."
            break

        tr_loss = tr_loss_sum / max(tr_count, 1)
        val_loss = val_loss_sum / val_count
        val_acc = val_correct / val_count
        grad_mean = grad_sum / max(step_count, 1)
        fl_ratio_mean = (ratio_sum / ratio_count) if ratio_count > 0 else None
        zero_ratio_mean = zero_ratio_sum / max(step_count, 1)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device == "cuda" else None

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            bad_epochs = 0
        else:
            bad_epochs += 1

        # Save checkpoint at final epoch or new best accuracy
        saved_ckpt_path: str | None = None
        need_save = (current == target_epoch) or (val_acc > best_acc) or (
            cfg.early_stop_patience is not None and bad_epochs >= cfg.early_stop_patience
        )
        if need_save:
            ckpt_path = out_dir / f"epoch-{current:04d}.pt"
            payload = {
                "epoch": current,
                "optimizer_steps": total_steps,
                "config_hash": cfg_h,
                "training_config": cfg.model_dump(mode="json"),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "best_val_loss": best_val_loss,
                "bad_epochs": bad_epochs,
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "generator_state": generator.get_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None,
            }
            torch.save(payload, ckpt_path)
            saved_ckpt_path = str(ckpt_path)
            ref = CheckpointRef(path=saved_ckpt_path, epoch=current, config_hash=cfg_h, dataset_version=ds_version)
            last_ckpt = ref
            if val_acc > best_acc:
                best_acc = val_acc
                best_ckpt = ref

        ep_sec = time.monotonic() - ep_start
        events.append(
            EpochMetric(
                epoch=current,
                branch_id=branch_id,
                train_loss=tr_loss,
                val_loss=val_loss,
                val_accuracy=val_acc,
                learning_rate=cur_lr,
                grad_norm=grad_mean,
                grad_first_last_ratio=fl_ratio_mean,
                zero_grad_ratio=zero_ratio_mean,
                numerical_error=False,
                config_hash=cfg_h,
                checkpoint_path=saved_ckpt_path,
                optimizer_steps=total_steps,
                seconds=round(ep_sec, 4),
                num_gpus=num_gpus,
                peak_vram_mb=peak_vram_mb,
            )
        )

        if cfg.early_stop_patience is not None and bad_epochs >= cfg.early_stop_patience:
            status = "EARLY_STOPPED"
            break

    return SegmentResult(
        status=status,
        events=events,
        checkpoint=last_ckpt,
        best_checkpoint=best_ckpt or last_ckpt,
        training_config=cfg,
        seconds=round(time.monotonic() - began, 3),
        error=error_msg,
        weights_reinitialized=reinit_triggered or arch_changed,
    )
