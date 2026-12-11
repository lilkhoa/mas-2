"""BudgetLedger and Cost-Aware Controller with EMA estimation, family rotation, and dynamic horizon shrinking."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from mas2.schemas import CompiledCandidate, PolicyConfig, TrainingConfig, patch_family


class BudgetLedger:
    """Tracks worker compute budget (in seconds) with reservation/settlement accounting."""

    def __init__(self, total_seconds: float, consumed_seconds: float = 0.0):
        self.total = float(total_seconds)
        self.consumed = float(consumed_seconds)
        self.reservations: dict[str, float] = {}

    @property
    def reserved(self) -> float:
        return sum(self.reservations.values())

    @property
    def available(self) -> float:
        return max(0.0, self.total - self.consumed - self.reserved)

    def reserve(self, key: str, seconds: float) -> bool:
        if seconds < 0 or seconds > self.available + 1e-9:
            return False
        self.reservations[key] = float(seconds)
        return True

    def settle(self, key: str, actual_seconds: float) -> None:
        self.reservations.pop(key, None)
        self.consumed += max(0.0, float(actual_seconds))

    def release(self, key: str) -> None:
        self.reservations.pop(key, None)

    def snapshot(self) -> dict[str, float]:
        return {
            "total": round(self.total, 3),
            "consumed": round(self.consumed, 3),
            "reserved": round(self.reserved, 3),
            "available": round(self.available, 3),
        }


def update_epoch_estimate(
    current_estimate: float,
    segment_seconds: float,
    segment_epochs: int,
    has_measured: bool,
    alpha: float = 0.4,
) -> float:
    """EMA estimator so fast GPUs are never stuck at an overestimated initial guess."""
    if segment_epochs <= 0 or segment_seconds <= 0:
        return current_estimate
    observed = segment_seconds / segment_epochs
    if not has_measured:
        return observed
    return (1.0 - alpha) * current_estimate + alpha * observed


def _branch_cost(epoch_s: float, horizon: int, overhead_s: float, margin: float) -> float:
    return (epoch_s * horizon + overhead_s) * (1.0 + margin)


def _candidate_epoch_cost(
    base: TrainingConfig,
    cand: TrainingConfig,
    epoch_estimate: float,
    train_samples: int,
) -> float:
    old_batches = math.ceil(train_samples / max(base.batch_size, 1))
    new_batches = math.ceil(train_samples / max(cand.batch_size, 1))
    factor = max(1.0, new_batches / max(old_batches, 1))
    if cand.optimizer != base.optimizer:
        factor *= 1.3
    return epoch_estimate * factor


@dataclass
class SkippedCandidate:
    trial_id: str
    proposal_id: str
    hypothesis_rank: int
    code: str
    reason: str
    estimated_seconds: float


@dataclass
class AdmissionDecision:
    round_id: int
    horizon: int
    original_horizon: int
    approved: list[CompiledCandidate] = field(default_factory=list)
    skipped: list[SkippedCandidate] = field(default_factory=list)
    control_key: str | None = None
    trial_keys: dict[str, str] = field(default_factory=dict)
    reserved_total: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "horizon": self.horizon,
            "original_horizon": self.original_horizon,
            "approved": [
                {"trial_id": c.trial_id, "proposal_id": c.proposal_id, "rank": c.hypothesis_rank, "diff": c.diff}
                for c in self.approved
            ],
            "skipped": [
                {"trial_id": s.trial_id, "code": s.code, "reason": s.reason, "estimated_seconds": round(s.estimated_seconds, 2)}
                for s in self.skipped
            ],
            "reserved_total": round(self.reserved_total, 2),
        }


def choose_verification_horizon(
    policy: PolicyConfig,
    epoch_estimate: float,
    remaining_epochs: int,
    *,
    numerical_error: bool = False,
) -> int:
    """Deterministically choose verification horizon H based on speed and remaining epochs."""
    if numerical_error:
        target = min(5, policy.max_verification_epochs)
    elif epoch_estimate <= 5.0 and policy.max_verification_epochs >= 8:
        target = min(10, policy.max_verification_epochs)
    else:
        target = min(5, policy.max_verification_epochs)
    return max(1, min(target, remaining_epochs))


def admit_candidates(
    candidates: list[CompiledCandidate],
    requested_horizon: int,
    *,
    ledger: BudgetLedger,
    policy: PolicyConfig,
    epoch_estimate: float,
    remaining_epochs: int,
    round_id: int,
    current_config: TrainingConfig,
    train_samples: int,
    cooldown_blocks: dict[str, str] | None = None,
    deprioritized_families: set[frozenset[str]] | None = None,
    min_horizon: int | None = None,
) -> AdmissionDecision:
    """Admit up to policy.max_trials candidates with family rotation and dynamic horizon shrinking."""
    blocked = cooldown_blocks or {}
    deprioritized = deprioritized_families or set()
    floor_h = max(1, min_horizon if min_horizon is not None else policy.promotion_window)
    top_h = min(requested_horizon, policy.max_verification_epochs, remaining_epochs)

    ordered = sorted(
        candidates,
        key=lambda c: (1 if patch_family(c.diff) in deprioritized else 0, c.hypothesis_rank, c.proposal_order),
    )

    # Try requested horizon first; if budget cannot fit even 1 trial, dynamically shrink H down to floor_h
    chosen_h = top_h
    approved: list[CompiledCandidate] = []
    skipped: list[SkippedCandidate] = []
    reserved_total = 0.0
    control_cost = 0.0
    trial_costs: dict[str, float] = {}

    for h in range(top_h, floor_h - 1, -1):
        c_cost = _branch_cost(epoch_estimate, h, policy.worker_overhead_seconds, policy.safety_margin)
        cont_cost = _branch_cost(epoch_estimate, 1, policy.worker_overhead_seconds, policy.safety_margin) if h < remaining_epochs else 0.0
        cur_approved: list[CompiledCandidate] = []
        cur_skipped: list[SkippedCandidate] = []
        cur_total = 0.0
        cur_tcosts: dict[str, float] = {}

        for cand in ordered:
            t_epoch = _candidate_epoch_cost(current_config, cand.training_config, epoch_estimate, train_samples)
            t_cost = _branch_cost(t_epoch, h, policy.worker_overhead_seconds, policy.safety_margin)
            next_total = (cur_total + t_cost) if cur_approved else (c_cost + cont_cost + t_cost)
            if cand.trial_id in blocked:
                cur_skipped.append(SkippedCandidate(cand.trial_id, cand.proposal_id, cand.hypothesis_rank, "SKIPPED_COOLDOWN", blocked[cand.trial_id], t_cost))
            elif len(cur_approved) >= policy.max_trials:
                cur_skipped.append(SkippedCandidate(cand.trial_id, cand.proposal_id, cand.hypothesis_rank, "SKIPPED_POLICY", "max_trials reached", t_cost))
            elif next_total > ledger.available:
                cur_skipped.append(SkippedCandidate(cand.trial_id, cand.proposal_id, cand.hypothesis_rank, "SKIPPED_BUDGET", f"Need {next_total:.1f}s > avail {ledger.available:.1f}s (H={h})", t_cost))
            else:
                cur_approved.append(cand)
                cur_tcosts[cand.trial_id] = t_cost
                cur_total = next_total

        if cur_approved or h == floor_h:
            chosen_h = h
            approved, skipped = cur_approved, cur_skipped
            reserved_total = cur_total
            control_cost = c_cost
            trial_costs = cur_tcosts
            break

    control_key = None
    trial_keys: dict[str, str] = {}
    if approved:
        control_key = f"r{round_id}:control"
        ledger.reserve(control_key, control_cost)
        for cand in approved:
            tkey = f"r{round_id}:{cand.trial_id}"
            ledger.reserve(tkey, trial_costs[cand.trial_id])
            trial_keys[cand.trial_id] = tkey

    return AdmissionDecision(
        round_id=round_id,
        horizon=chosen_h,
        original_horizon=top_h,
        approved=approved,
        skipped=skipped,
        control_key=control_key,
        trial_keys=trial_keys,
        reserved_total=reserved_total,
    )
