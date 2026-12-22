"""Stage A entry points: frame shapes the camera can produce, the lazy runner import, the verify module."""

from __future__ import annotations

import numpy as np
import pytest

import ml.runtime.stage_a as stage_a
from ml.runtime.stage_a import signature_contract, verify
from ml.runtime.stage_a.preprocess import frame_to_nchw_float
from ml.runtime.stage_a.types import CameraFrame


def _frame(image: np.ndarray) -> CameraFrame:
    return CameraFrame(image=image, frame_id="f1", timestamp=1.0)


def test_grayscale_frame_becomes_three_equal_channels() -> None:
    gray = np.full((8, 8), 128, dtype=np.uint8)

    out = frame_to_nchw_float(_frame(gray), size=4)

    assert out.shape == (1, 3, 4, 4)
    assert out.dtype == np.float32
    expected = frame_to_nchw_float(_frame(np.stack([gray] * 3, axis=-1)), size=4)
    np.testing.assert_array_equal(out, expected)


def test_alpha_channel_is_dropped() -> None:
    rgb = np.random.default_rng(0).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    rgba = np.concatenate([rgb, np.full((8, 8, 1), 255, dtype=np.uint8)], axis=-1)

    np.testing.assert_array_equal(
        frame_to_nchw_float(_frame(rgba), size=4), frame_to_nchw_float(_frame(rgb), size=4)
    )


def test_torch_runner_is_imported_only_when_asked_for() -> None:
    pytest.importorskip("torch")
    from ml.runtime.stage_a.torch_runner import TorchStageARunner

    assert stage_a.TorchStageARunner is TorchStageARunner


def test_unknown_stage_a_attribute_raises() -> None:
    with pytest.raises(AttributeError, match="no attribute 'NoSuchRunner'"):
        _ = stage_a.NoSuchRunner


def test_verify_module_hands_out_the_signature_contract_checks() -> None:
    assert verify.verify_artifact_signature is signature_contract.verify_artifact_signature
    assert verify.check_artifact_signature is signature_contract.check_artifact_signature
    assert verify.SignatureError is signature_contract.SignatureError
