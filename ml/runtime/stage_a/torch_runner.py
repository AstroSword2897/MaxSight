"""Torch Stage A runner: adapts MaxSightCNN Stage-A outputs to frozen HazardResult."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import torch

from ml.runtime.stage_a.preprocess import frame_to_nchw_float
from ml.runtime.stage_a.types import CameraFrame, HazardResult

_ZONE_NAMES = ("near", "medium", "far")
_URGENCY_LEVELS = 4
_UNKNOWN_DIRECTION = "unknown"
_WEIGHT_SUFFIXES = frozenset({".pt", ".pth"})


class StageAOutputError(RuntimeError):
    """The model did not return a usable output. Callers must report hazard detection as unavailable."""


def _required_output(outputs: dict[str, Any], name: str, width: int | None = None) -> torch.Tensor:
    """Return a finite model output for the single image, or raise."""
    value = outputs.get(name)
    if not torch.is_tensor(value) or value.numel() == 0:
        raise StageAOutputError(f"model returned no {name}")
    if not torch.isfinite(value).all():
        raise StageAOutputError(f"model returned a non-finite {name}")
    if width is not None and value.shape[-1] != width:
        raise StageAOutputError(f"{name} has {value.shape[-1]} classes, expected {width}")
    return value


class TorchStageARunner:
    """Canonical Python StageARunner backed by an on-device Torch artifact path."""

    def __init__(
        self,
        artifact_path: Path | str,
        *,
        condition_mode: str = "none",
        device: str | None = None,
    ) -> None:
        if not isinstance(artifact_path, (Path, str)):
            raise TypeError("artifact_path must be Path or str")
        self.artifact_path = Path(artifact_path)
        self.condition_mode = condition_mode
        self.device = torch.device(device or "cpu")
        self._model = None
        self._model_hash = self._hash_artifact(self.artifact_path)
        self._model_version = self.artifact_path.stem

    @staticmethod
    def _hash_artifact(path: Path) -> str:
        if not path.is_file():
            return "missing"
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def _ensure_model(self) -> torch.nn.Module:
        if self._model is not None:
            return self._model
        from ml.models.maxsight_cnn import CapabilityTier, TierConfig, create_model
        from ml.training.checkpoint_io import CheckpointError, load_model_weights

        if self.artifact_path.suffix not in _WEIGHT_SUFFIXES:
            # Hazard output from random weights is worse than no output: callers fall back to REFUSED.
            raise CheckpointError(
                f"unsupported Stage A artifact {self.artifact_path.name}: expected {sorted(_WEIGHT_SUFFIXES)}"
            )
        model = create_model(
            condition_mode=None if self.condition_mode == "none" else self.condition_mode,
            use_audio=False,
            tier_config=TierConfig.for_tier(CapabilityTier.T0_BASELINE_CNN),
        )
        load_model_weights(model, self.artifact_path)
        model.eval()
        model.to(self.device)
        self._model = model
        return model

    def infer(self, frame: CameraFrame) -> HazardResult:
        """Map Stage-A tensors into the frozen HazardResult contract — do not reshape types."""
        t0 = time.perf_counter()
        model = self._ensure_model()
        arr = frame_to_nchw_float(frame)
        images = torch.from_numpy(arr).to(self.device)
        with torch.no_grad():
            # Pass explicit condition one-hot when mode is set (frozen HazardResult mapping).
            from ml.runtime_constants import CONDITION_TENSOR_WIDTH, condition_mode_to_tensor_index

            cond = None
            if self.condition_mode and self.condition_mode != "none":
                cond = torch.zeros(1, CONDITION_TENSOR_WIDTH, device=self.device)
                cond[0, condition_mode_to_tensor_index(self.condition_mode)] = 1.0
            outputs = model(images, condition_tensor=cond)
        urgency_scores = _required_output(outputs, "urgency_scores", _URGENCY_LEVELS)[0]
        distance_zones = _required_output(outputs, "distance_zones", len(_ZONE_NAMES))[0]
        uncertainty = _required_output(outputs, "uncertainty")

        urgency = int(urgency_scores.argmax().item())
        conf = float(torch.softmax(urgency_scores, dim=-1).max().item())
        # Image-level zone: average over locations.
        zone_scores = distance_zones.reshape(-1, len(_ZONE_NAMES)).mean(dim=0)
        distance_zone = _ZONE_NAMES[int(zone_scores.argmax().item())]
        unc = float(uncertainty.reshape(-1)[0].item())
        event_type = "hazard" if urgency >= 2 else "none"
        t1 = time.perf_counter()
        return HazardResult(
            event_type=event_type,
            urgency=urgency,
            direction=_UNKNOWN_DIRECTION,  # T0 has no direction output
            distance_zone=distance_zone,
            confidence=conf,
            uncertainty=unc,
            latency_ms=(t1 - t0) * 1000.0,
            model_version=self._model_version,
            model_hash=self._model_hash,
            condition_mode=self.condition_mode,
            timestamp_source=frame.timestamp,
            timestamp_emit=time.time(),
        )
