"""Per-frame priority budget filter for MaxSight. Caps alerts per frame to avoid user overload in crowded scenes."""

import logging
from typing import Any

from ml.runtime_constants import CRITICAL_URGENCY_THRESHOLD

logger = logging.getLogger(__name__)

# Distance ordinal for priority: near=0 -> higher priority, far=2 -> lower.
DISTANCE_ORDINAL = {"near": 0, "medium": 1, "far": 2}


def _distance_ordinal(d: dict[str, Any]) -> int:
    dist = d.get("distance", "medium")
    if isinstance(dist, str):
        return DISTANCE_ORDINAL.get(dist.lower(), 1)
    return 1


def _priority_score(det: dict[str, Any]) -> float:
    """Priority = urgency * confidence * (1 / (distance_ordinal + 1))."""
    urgency = int(det.get("urgency", 0)) + 1  # 0-3 -> 1-4.
    confidence = float(det.get("confidence", 0.5))
    do = _distance_ordinal(det) + 1
    return urgency * confidence * (1.0 / do)


def _rank(det: dict[str, Any]) -> tuple[int, float]:
    """Urgency first, so a confident nearby chair can never outrank an uncertain distant car."""
    return int(det.get("urgency", 0)), _priority_score(det)


class PriorityBudgetFilter:
    """Keep every danger detection, then fill the rest of the budget by urgency and priority score."""

    def __init__(self, max_alerts_per_frame: int = 5):
        self.max_alerts_per_frame = max_alerts_per_frame

    def filter_alerts(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return detections, most urgent first. The limit never drops a danger detection (SG-07)."""
        ranked = sorted(detections, key=_rank, reverse=True)
        n_critical = sum(int(d.get("urgency", 0)) >= CRITICAL_URGENCY_THRESHOLD for d in ranked)
        result = ranked[: max(self.max_alerts_per_frame, n_critical)]
        dropped = len(detections) - len(result)
        if dropped > 0:
            logger.debug(
                "Priority filter dropped %d detections (max_per_frame=%d)",
                dropped,
                self.max_alerts_per_frame,
            )
        return result
