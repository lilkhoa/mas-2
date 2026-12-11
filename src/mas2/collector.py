"""Deterministic Collector module: persists per-epoch telemetry to SharedMemory and builds evidence windows."""

from __future__ import annotations

from mas2.memory import SharedMemory
from mas2.schemas import EpochMetric, SegmentResult, TrainingConfig, WindowEvidence, config_hash


class Collector:
    """Records per-epoch telemetry into SharedMemory and supplies clean observation windows to Analysis."""

    def __init__(self, memory: SharedMemory):
        self.memory = memory

    def record_segment(self, context: str, segment: SegmentResult, *, branch_id: str = "main") -> list[EpochMetric]:
        """Persist every epoch metric of a committed segment into SharedMemory."""
        if not segment.events:
            return []
        normalized = [e.model_copy(update={"branch_id": branch_id}) for e in segment.events]
        self.memory.record_epoch_metrics(context, [e.model_dump(mode="json") for e in normalized])
        return normalized

    def build_window(
        self,
        context: str,
        *,
        branch_id: str = "main",
        window: int = 5,
        numerical_error: bool = False,
        failed_epoch: int | None = None,
        active_config: TrainingConfig | None = None,
    ) -> WindowEvidence:
        """Read the latest `window` epoch records from SharedMemory."""
        rows = self.memory.retrieve_epoch_metrics(context, branch_id, limit=window - 1 if numerical_error and window > 1 else window)
        events = [EpochMetric.model_validate(r) for r in rows]
        if numerical_error:
            ep = failed_epoch if failed_epoch is not None else ((events[-1].epoch + 1) if events else 1)
            events.append(
                EpochMetric(
                    epoch=ep,
                    branch_id=branch_id,
                    learning_rate=active_config.learning_rate if active_config else None,
                    config_hash=config_hash(active_config) if active_config else "",
                    numerical_error=True,
                )
            )
        return WindowEvidence(
            epochs=[e.epoch for e in events],
            branch_id=branch_id,
            recent_events=events,
            numerical_error=numerical_error,
        )
