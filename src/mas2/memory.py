"""Closed-loop SQLite SharedMemory storing full trial trajectories and outcomes."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from mas2.schemas import patch_family


class SharedMemory:
    """Stores trial outcomes with full loss/accuracy trajectories for closed-loop reasoning."""

    def __init__(self, db_path: str | Path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    context TEXT NOT NULL,
                    round_id INTEGER NOT NULL,
                    base_hash TEXT NOT NULL,
                    candidate_hash TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    PRIMARY KEY (context, round_id, base_hash, candidate_hash)
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS epoch_metrics (
                    context TEXT NOT NULL,
                    branch_id TEXT NOT NULL,
                    epoch INTEGER NOT NULL,
                    metric_json TEXT NOT NULL,
                    PRIMARY KEY (context, branch_id, epoch)
                )
                """
            )

    def record_epoch_metrics(self, context: str, metrics: list[dict[str, Any]]) -> None:
        if not metrics:
            return
        with sqlite3.connect(self.path) as db:
            db.executemany(
                "INSERT OR REPLACE INTO epoch_metrics VALUES (?, ?, ?, ?)",
                [
                    (context, m["branch_id"], int(m["epoch"]), json.dumps(m, allow_nan=False))
                    for m in metrics
                ],
            )

    def retrieve_epoch_metrics(self, context: str, branch_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        with sqlite3.connect(self.path) as db:
            rows = db.execute(
                "SELECT metric_json FROM epoch_metrics WHERE context=? AND branch_id=? ORDER BY epoch ASC",
                (context, branch_id),
            ).fetchall()
        records = [json.loads(r[0]) for r in rows]
        return records[-limit:] if limit is not None else records

    def record(
        self,
        context: str,
        round_id: int,
        base_hash: str,
        candidate_hash: str,
        *,
        status: str,
        diff: dict[str, Any],
        verification_epochs: int,
        hypothesis_cause: str = "",
        ctrl_acc_end: float | None = None,
        trial_acc_start: float | None = None,
        trial_acc_end: float | None = None,
        ctrl_loss_end: float | None = None,
        trial_loss_start: float | None = None,
        trial_loss_end: float | None = None,
        seconds: float = 0.0,
        reason: str = "",
    ) -> None:
        entry = {
            "round_id": round_id,
            "base_config_hash": base_hash,
            "config_hash": candidate_hash,
            "status": status,
            "diff": diff,
            "family": sorted(patch_family(diff)),
            "verification_epochs": verification_epochs,
            "hypothesis_cause": hypothesis_cause,
            "ctrl_acc_end": _r(ctrl_acc_end),
            "trial_acc_start": _r(trial_acc_start),
            "trial_acc_end": _r(trial_acc_end),
            "ctrl_loss_end": _r(ctrl_loss_end),
            "trial_loss_start": _r(trial_loss_start),
            "trial_loss_end": _r(trial_loss_end),
            "seconds": round(seconds, 2),
            "reason": reason,
        }
        with sqlite3.connect(self.path) as db:
            db.execute(
                "INSERT OR REPLACE INTO experiments VALUES (?, ?, ?, ?, ?)",
                (context, round_id, base_hash, candidate_hash, json.dumps(entry, allow_nan=False)),
            )

    def retrieve(self, context: str, before_round: int, limit: int | None = 6) -> list[dict[str, Any]]:
        with sqlite3.connect(self.path) as db:
            rows = db.execute(
                "SELECT record_json FROM experiments WHERE context=? AND round_id<? ORDER BY round_id DESC",
                (context, before_round),
            ).fetchall()
        records = [json.loads(r[0]) for r in rows]
        return records[:limit] if limit is not None else records

    def exact_cooldown_blocks(
        self,
        context: str,
        base_hash: str,
        candidate_hashes: dict[str, str],
        round_id: int,
        cooldown_rounds: int,
    ) -> dict[str, str]:
        rows = self.retrieve(context, round_id, limit=None)
        blocked: dict[str, str] = {}
        for trial_id, cand_hash in candidate_hashes.items():
            for row in rows:
                if (
                    row["base_config_hash"] == base_hash
                    and row["config_hash"] == cand_hash
                    and row["status"] in ("REJECT", "FAILED")
                    and round_id - row["round_id"] <= cooldown_rounds
                ):
                    blocked[trial_id] = "Identical candidate was recently rejected from this base config."
                    break
        return blocked

    def recently_rejected_families(
        self,
        context: str,
        base_hash: str,
        round_id: int,
        cooldown_rounds: int,
    ) -> set[frozenset[str]]:
        rows = self.retrieve(context, round_id, limit=None)
        window = max(cooldown_rounds, 3)
        rejected: set[frozenset[str]] = set()
        for row in rows:
            if (
                row["base_config_hash"] == base_hash
                and row["status"] in ("REJECT", "FAILED")
                and round_id - row["round_id"] <= window
            ):
                rejected.add(patch_family(row.get("diff")))
        return rejected


def _r(value: float | None) -> float | None:
    return round(value, 4) if isinstance(value, (int, float)) else None
