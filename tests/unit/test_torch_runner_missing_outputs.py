"""The Stage A runner must fail on a missing or invalid output instead of inventing a value."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ml.runtime.stage_a.torch_runner import StageAOutputError, TorchStageARunner
from ml.runtime.stage_a.types import CameraFrame

GOOD = {
    "urgency_scores": torch.tensor([[0.1, 0.2, 0.3, 4.0]]),
    "distance_zones": torch.tensor([[[3.0, 0.1, 0.1], [2.0, 0.3, 0.1]]]),
    "uncertainty": torch.tensor([0.25]),
}


def _infer(tmp_path, outputs):
    runner = TorchStageARunner(tmp_path / "model.pt")
    runner._model = lambda images, condition_tensor=None: outputs
    frame = CameraFrame(image=np.zeros((64, 64, 3), dtype=np.uint8), frame_id="f", timestamp=1.0)
    return runner.infer(frame)


def test_valid_outputs_are_mapped_and_direction_is_unknown(tmp_path):
    result = _infer(tmp_path, GOOD)

    assert (result.urgency, result.distance_zone, result.uncertainty) == (3, "near", 0.25)
    assert result.direction == "unknown"


@pytest.mark.parametrize("name", GOOD)
def test_missing_output_raises(tmp_path, name):
    with pytest.raises(StageAOutputError, match=name):
        _infer(tmp_path, {k: v for k, v in GOOD.items() if k != name})


@pytest.mark.parametrize("name", GOOD)
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_output_raises(tmp_path, name, bad):
    broken = torch.full_like(GOOD[name], bad)

    with pytest.raises(StageAOutputError, match=name):
        _infer(tmp_path, {**GOOD, name: broken})


@pytest.mark.parametrize(("name", "width"), [("urgency_scores", 5), ("distance_zones", 4)])
def test_unexpected_number_of_classes_raises(tmp_path, name, width):
    with pytest.raises(StageAOutputError, match=name):
        _infer(tmp_path, {**GOOD, name: torch.zeros(1, width)})
