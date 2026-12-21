"""Therapy prompts must not compete with a danger alert."""

from __future__ import annotations

import pytest
import torch
from ml.runtime_constants import THERAPY_DANGER_HOLD_S
from ml.therapy.therapy_engine import TherapyEngine

STRESSED = {"environment_stress_level": 0.95, "uncertainty": 0.1, "navigation_difficulty": 0.9}
DANGER_SIGNALS = {
    "urgency number": {"urgency": 3.0},
    "urgency tensor": {"urgency": torch.tensor([0, 3])},
    "urgency scores": {"urgency_scores": torch.tensor([[0.0, 0.1, 0.2, 5.0]])},
    "one detection": {"detections": [{"class_name": "vehicle", "urgency": 3}]},
}


def test_therapy_prompts_without_danger():
    assert TherapyEngine().update(STRESSED, current_time=100.0)


@pytest.mark.parametrize("signal", DANGER_SIGNALS)
def test_no_prompt_while_danger_is_present(signal):
    engine = TherapyEngine()

    assert engine.update({**STRESSED, **DANGER_SIGNALS[signal]}, current_time=100.0) == []
    assert engine.suppression_counts == {"danger_alert_active": 1}


def test_hold_covers_a_frame_that_misses_the_danger_then_ends():
    engine = TherapyEngine()
    engine.update({"urgency": 3.0}, current_time=100.0)

    assert engine.update(STRESSED, current_time=100.0 + THERAPY_DANGER_HOLD_S - 0.1) == []
    assert engine.update(STRESSED, current_time=100.0 + THERAPY_DANGER_HOLD_S + 0.1)


def test_warning_level_does_not_hold_therapy():
    assert TherapyEngine().update({**STRESSED, "urgency": 2.0}, current_time=100.0)
