"""Danger alerts (urgency 3) must never be dropped by a limit, a cooldown or uncertainty (SG-07)."""

from __future__ import annotations

import pytest
import torch
from ml.runtime_constants import ALERTS_PER_MINUTE_CAP
from ml.utils.alert_cooldown import AlertCooldownFilter
from ml.utils.error_handling import EthicalGuard, UncertaintySuppressor
from ml.utils.output_scheduler import AlertFrequency, CrossModalScheduler, OutputConfig
from ml.utils.priority_filter import PriorityBudgetFilter


def _detection(name: str, urgency: int, **extra) -> dict:
    base = {
        "class_name": name,
        "urgency": urgency,
        "confidence": 0.9,
        "distance": "near",
        "priority": 50,
        "box": [0.5, 0.5, 0.1, 0.1],
    }
    return {**base, **extra}


def _names(detections: list[dict]) -> list[str]:
    return [d["class_name"] for d in detections]


class TestPriorityFilter:
    def test_unsure_distant_danger_beats_confident_nearby_objects(self):
        danger = _detection("vehicle", 3, confidence=0.2, distance="far")
        crowd = [_detection(f"chair{i}", 1, confidence=0.99) for i in range(6)]

        kept = PriorityBudgetFilter(max_alerts_per_frame=3).filter_alerts([*crowd, danger])

        assert kept[0] is danger
        assert len(kept) == 3

    def test_every_danger_is_kept_when_there_are_more_than_the_limit(self):
        dangers = [_detection(f"vehicle{i}", 3) for i in range(4)]
        others = [_detection("chair", 1)]

        kept = PriorityBudgetFilter(max_alerts_per_frame=2).filter_alerts([*others, *dangers])

        assert sorted(_names(kept)) == sorted(_names(dangers))

    def test_order_is_by_urgency_first_even_below_the_limit(self):
        dets = [_detection("chair", 0), _detection("vehicle", 3, confidence=0.1)]

        kept = PriorityBudgetFilter(max_alerts_per_frame=5).filter_alerts(dets)

        assert _names(kept) == ["vehicle", "chair"]


class TestCooldown:
    def test_object_that_becomes_dangerous_is_not_held_back(self):
        cooldown = AlertCooldownFilter(cooldown_frames=10)
        cooldown.filter_alerts([_detection("vehicle", 1)], frame_id=0)

        assert _names(cooldown.filter_alerts([_detection("vehicle", 3)], frame_id=1)) == ["vehicle"]

    def test_lower_urgency_still_cools_down(self):
        cooldown = AlertCooldownFilter(cooldown_frames=10)
        cooldown.filter_alerts([_detection("chair", 1)], frame_id=0)

        assert cooldown.filter_alerts([_detection("chair", 1)], frame_id=1) == []


class TestScheduler:
    @staticmethod
    def _scheduler() -> CrossModalScheduler:
        return CrossModalScheduler(OutputConfig(alert_frequency=AlertFrequency.HIGH))

    def test_low_priority_danger_is_not_rate_limited(self):
        scheduler = self._scheduler()
        danger = [_detection("vehicle", 3, priority=10)]

        for step in range(5):
            outputs = scheduler.schedule_outputs(danger, {}, timestamp=100.0 + step * 0.1)
            assert any("DANGER" in o.content for o in outputs), f"dropped at step {step}"

    def test_two_dangers_in_one_frame_are_both_scheduled(self):
        dangers = [_detection("vehicle", 3, priority=10), _detection("bicycle", 3, priority=10)]

        outputs = self._scheduler().schedule_outputs(dangers, {}, timestamp=100.0)

        assert sum("DANGER" in o.content for o in outputs) == 2

    def test_other_alerts_respect_the_per_minute_cap_and_danger_does_not(self):
        scheduler = self._scheduler()
        other = danger = 0
        for step in range(40):
            dets = [_detection(f"chair{step}", 1), _detection("vehicle", 3)]
            for out in scheduler.schedule_outputs(dets, {}, timestamp=100.0 + step):
                if "DANGER" in out.content:
                    danger += 1
                else:
                    other += 1

        assert danger == 40
        assert 0 < other <= ALERTS_PER_MINUTE_CAP

    def test_cap_frees_up_after_a_minute(self):
        scheduler = self._scheduler()
        for step in range(40):
            scheduler.schedule_outputs([_detection(f"chair{step}", 1)], {}, 100.0 + step)

        assert scheduler.schedule_outputs([_detection("bench", 1)], {}, timestamp=300.0)

    def test_highest_priority_objects_win_the_per_frame_limit(self):
        dets = [_detection(f"chair{i}", 0, priority=10) for i in range(5)]
        dets.append(_detection("bench", 1, priority=95))

        outputs = self._scheduler().schedule_outputs(dets, {}, timestamp=100.0)

        assert any("bench" in o.content for o in outputs)


class TestUncertaintyNeverLowersUrgency:
    @pytest.mark.parametrize("mode", ["soft", "hard", "graded"])
    def test_urgency_is_unchanged_and_confidence_drops(self, mode):
        outputs = {"urgency": torch.tensor([3, 1]), "confidence": torch.tensor([0.9, 0.8])}

        result = UncertaintySuppressor(suppression_mode=mode).suppress_outputs(
            outputs, torch.tensor(0.95)
        )

        assert torch.equal(result["urgency"], outputs["urgency"])
        assert (result["confidence"] < outputs["confidence"]).all()

    def test_guard_keeps_the_box_of_an_uncertain_danger(self):
        outputs = {
            "urgency": torch.tensor([3, 1]),
            "confidence": torch.tensor([0.9, 0.8]),
            "boxes": torch.tensor([[0.1, 0.1, 0.2, 0.2], [0.6, 0.6, 0.2, 0.2]]),
            "labels": torch.tensor([3, 5]),
        }

        guarded = EthicalGuard(suppression_mode="soft").guard_outputs(outputs, torch.tensor(0.95))

        assert guarded["outputs"]["labels"].tolist() == [3]
        assert torch.equal(guarded["outputs"]["boxes"], outputs["boxes"][:1])
