"""Per-head loss definitions for MaxSight. Each head supports assistive outputs: what is in the scene, where it is, how urgent, and at what distance—so the system can guide users with low vision or blindness safely."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.training.matching import build_matched_pred_targets, valid_gt_mask


class ObjectnessLoss(nn.Module):
    """Objectness: BCE + focal loss for binary presence at each location. Ensures the model reliably detects that something is there—foundation for scene awareness for users with low vision."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Forward: [B, N] logits vs [B, N] binary labels."""
        bce_loss = self.bce(predictions, targets)
        p_t = torch.sigmoid(predictions)
        p_t = torch.where(targets == 1, p_t, 1 - p_t)
        focal_weight = self.alpha * (1 - p_t) ** self.gamma
        loss = focal_weight * bce_loss
        return loss.mean()


class ClassificationLoss(nn.Module):
    """Classification head loss. Ground Truth: Class indices [0, num_classes-1] per location Loss: Focal loss for class imbalance."""

    def __init__(self, num_classes: int, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Forward: [B, N, C] logits vs [B, N] class indices."""
        ce_loss = F.cross_entropy(
            predictions.reshape(-1, self.num_classes), targets.reshape(-1), reduction="none"
        )

        p = F.softmax(predictions, dim=-1)
        p_t = p.gather(2, targets.unsqueeze(-1)).squeeze(-1)
        focal_weight = self.alpha * (1 - p_t) ** self.gamma
        loss = focal_weight * ce_loss
        return loss.mean()


class BoxRegressionLoss(nn.Module):
    """Box regression: smooth L1 on normalized [cx, cy, w, h] boxes. Accurate location is needed to highlight or announce where hazards and objects are in the user’s field of view."""

    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = beta

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Forward: [B, N, 4] pred vs [B, N, 4] target boxes."""
        diff = predictions - targets
        abs_diff = torch.abs(diff)
        smooth_l1 = torch.where(
            abs_diff < self.beta, 0.5 * diff**2 / self.beta, abs_diff - 0.5 * self.beta
        )
        return smooth_l1.mean()


class DistanceZoneLoss(nn.Module):
    """Distance zone: CE over zone indices (0=near, 1=medium, 2=far)."""

    def __init__(self, num_zones: int = 3, class_weights: torch.Tensor | None = None):
        super().__init__()
        self.num_zones = num_zones
        if class_weights is None:
            class_weights = torch.ones(num_zones)
        self.register_buffer("class_weights", class_weights)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Forward: [B, N, num_zones] logits vs [B, N] zone indices (-1=ignore). Returns 0 if no valid targets."""
        pred_flat = predictions.reshape(-1, self.num_zones)
        tgt_flat = targets.reshape(-1).long()
        valid = (tgt_flat >= 0) & (tgt_flat < self.num_zones)
        if valid.sum() == 0:
            return torch.zeros((), device=predictions.device, dtype=predictions.dtype)

        ce_loss = F.cross_entropy(
            pred_flat[valid],
            tgt_flat[valid],
            weight=self.class_weights if isinstance(self.class_weights, torch.Tensor) else None,
            reduction="mean",
        )
        if torch.isnan(ce_loss).any() or torch.isinf(ce_loss).any():
            return torch.zeros((), device=predictions.device, dtype=predictions.dtype)
        return ce_loss


class UrgencyLoss(nn.Module):
    """Urgency: focal CE with higher weight for danger levels. Prioritizing hazards (e.g. moving vehicles, drop-offs) is critical for user safety."""

    def __init__(self, num_levels: int = 4, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.num_levels = num_levels
        self.alpha = alpha
        self.gamma = gamma
        # Weight danger higher.
        self.register_buffer("class_weights", torch.tensor([1.0, 1.5, 2.0, 3.0]))

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Forward: [B, num_levels] logits vs [B] level indices (-1=ignore). Returns 0 if no valid targets."""
        targets = targets.long()
        valid = (targets >= 0) & (targets < self.num_levels)
        if valid.sum() == 0:
            return torch.zeros((), device=predictions.device, dtype=predictions.dtype)
        pred_valid = predictions[valid]
        tgt_valid = targets[valid]
        ce_loss = F.cross_entropy(
            pred_valid,
            tgt_valid,
            weight=self.class_weights if isinstance(self.class_weights, torch.Tensor) else None,
            reduction="none",
        )
        p = F.softmax(pred_valid, dim=-1)
        p_t = p.gather(1, tgt_valid.unsqueeze(-1)).squeeze(-1)
        focal_weight = self.alpha * (1 - p_t).clamp(min=1e-6) ** self.gamma
        loss = (focal_weight * ce_loss).mean()
        if torch.isnan(loss).any() or torch.isinf(loss).any():
            return torch.zeros((), device=predictions.device, dtype=predictions.dtype)
        return loss


class UncertaintyLoss(nn.Module):
    """Uncertainty: MSE on variance target (self-supervised). Model confidence helps the system know when to trust an alert vs. defer or ask for confirmation."""

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(
        self, predictions: torch.Tensor, targets: torch.Tensor, prediction_variance: torch.Tensor
    ) -> torch.Tensor:
        """Forward: pred variance vs optional target; uses pred variance as target if None."""
        if targets is None:
            targets = prediction_variance

        return self.mse(predictions, targets)


class DepthLoss(nn.Module):
    """Depth: L1 with optional inverse-uncertainty weighting. Depth supports spatial awareness and collision risk for users with reduced depth perception."""

    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss(reduction="none")

    def forward(
        self, predictions: torch.Tensor, targets: torch.Tensor, uncertainty: torch.Tensor
    ) -> torch.Tensor:
        """Args predictions: [B, H, W] predicted depth targets: [B, H, W] ground truth depth uncertainty: [B, H, W] depth uncertainty (for weighting)"""
        l1_loss = self.l1(predictions, targets)
        # Weight by inverse uncertainty (high uncertainty = low weight)
        weights = 1.0 / (uncertainty + 1e-6)
        weighted_loss = weights * l1_loss
        return weighted_loss.mean()


class MotionLoss(nn.Module):
    """Motion: L2 loss on flow vectors."""

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Args predictions: [B, 2, H, W] or [B, H, W] motion predictions targets: [B, 2, H, W] or [B, H, W] ground truth motion."""
        return self.mse(predictions, targets)


class SceneDescriptionLoss(nn.Module):
    """Scene description: CE over token sequence. Verbal scene descriptions support blind and low-vision users who rely on spoken output."""

    def __init__(self, vocab_size: int, ignore_index: int = -100):
        super().__init__()
        self.vocab_size = vocab_size
        self.ignore_index = ignore_index
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Forward: [B, seq_len, vocab] logits vs [B, seq_len] token indices."""
        return self.ce(predictions.reshape(-1, self.vocab_size), targets.reshape(-1))


class OCRLoss(nn.Module):
    """OCR head loss (Tier 3+). Ground Truth: Text detections with bounding boxes and text Loss: Detection loss (boxes) + Recognition loss (text)"""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.box_loss = BoxRegressionLoss()
        self.text_loss = SceneDescriptionLoss(vocab_size)

    def forward(
        self,
        box_predictions: torch.Tensor,
        box_targets: torch.Tensor,
        text_predictions: torch.Tensor,
        text_targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Forward: box pred/target and text logits/targets."""
        box_loss = self.box_loss(box_predictions, box_targets)
        text_loss = self.text_loss(text_predictions, text_targets)
        return {"box_loss": box_loss, "text_loss": text_loss, "total_loss": box_loss + text_loss}


class ScalarMSELoss(nn.Module):
    """MSE on scalar head outputs [B, 1] vs targets [B, 1] (temporal consistency, flicker proxies)."""

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = predictions.reshape(predictions.shape[0], -1).mean(dim=-1)
        t = targets.reshape(targets.shape[0], -1).mean(dim=-1).to(dtype=p.dtype, device=p.device)
        return self.mse(p, t)


class FatigueLoss(nn.Module):
    """Fatigue head loss (Tier 5+). Ground Truth: Binary fatigue labels (0=not fatigued, 1=fatigued) Loss: Binary cross-entropy."""

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Forward: [B, 1] logits vs [B, 1] binary labels."""
        return self.bce(predictions, targets)


# The model output each supported head reads, under MaxSightCNN's name for it.
HEAD_OUTPUT_KEYS: Mapping[str, str] = MappingProxyType(
    {
        "objectness": "objectness_logits",
        "classification": "classifications",
        "box": "boxes",
        "distance": "distance_zones",
        "urgency": "urgency_scores",
        "temporal_consistency": "temporal_consistency",
        "flicker": "flicker",
    }
)
# The batch target each supported head reads, under the dataset's name for it. Matching builds the
# objectness target from the boxes: 1 where an object is assigned, 0 elsewhere.
HEAD_TARGET_KEYS: Mapping[str, str] = MappingProxyType(
    {
        "objectness": "boxes",
        "classification": "labels",
        "box": "boxes",
        "distance": "distance",
        "urgency": "urgency",
        "temporal_consistency": "temporal_consistency",
        "flicker": "flicker",
    }
)
# Outputs are per grid location and targets are per object, so these heads first need each object
# assigned to one location (Hungarian matching).
MATCHED_HEADS = frozenset({"objectness", "classification", "box", "distance"})
# Everything build_matched_pred_targets reads, whichever matched heads are active.
MATCHING_OUTPUT_KEYS = ("boxes", "classifications")
MATCHING_TARGET_KEYS = ("boxes", "labels", "distance")
# Keys of each object-level head in the matched predictions and matched targets.
_MATCHED_PAIR_KEYS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "classification": ("classification", "labels"),
        "box": ("box", "boxes"),
        "distance": ("distance", "distance"),
    }
)
DEFAULT_LOSS_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "objectness": 1.0,
        "classification": 1.0,
        "box": 1.0,
        "distance": 0.5,
        "urgency": 2.0,  # Higher weight for safety.
        "temporal_consistency": 0.2,
        "flicker": 0.15,
    }
)


class LossContractError(ValueError):
    """A loss head, model output, target or loss result that training cannot use.

    Raised rather than skipped: a skipped head trains nothing while the run still reports a loss.
    """


def _check_heads(
    loss_functions: Mapping[str, nn.Module], loss_weights: Mapping[str, float] | None
) -> None:
    """Reject heads the loss cannot compute, and weights that do not match the heads."""
    if not loss_functions:
        raise LossContractError("MultiHeadLoss needs at least one loss head")
    unsupported = sorted(set(loss_functions) - set(HEAD_OUTPUT_KEYS))
    if unsupported:
        raise LossContractError(
            f"unsupported loss heads {unsupported}; supported heads: {sorted(HEAD_OUTPUT_KEYS)}"
        )
    if loss_weights is not None and set(loss_weights) != set(loss_functions):
        raise LossContractError(
            f"loss weights {sorted(loss_weights)} must name exactly the loss heads "
            f"{sorted(loss_functions)}"
        )


class MultiHeadLoss(nn.Module):
    """Weighted sum of per-head losses for MaxSightCNN outputs and dataset targets.

    Each head reads the output and target named in HEAD_OUTPUT_KEYS and HEAD_TARGET_KEYS. An
    unsupported head, a weight without a head, or a missing output or target raises
    LossContractError.
    """

    def __init__(
        self,
        loss_functions: Mapping[str, nn.Module],
        loss_weights: Mapping[str, float] | None = None,
        use_gradnorm: bool = False,
    ):
        super().__init__()
        _check_heads(loss_functions, loss_weights)
        # A ModuleDict, so .to(device) also moves the heads' class-weight buffers.
        self.loss_functions = nn.ModuleDict(loss_functions)
        self.use_gradnorm = use_gradnorm
        self._head_names = list(self.loss_functions.keys())
        weights = DEFAULT_LOSS_WEIGHTS if loss_weights is None else loss_weights
        self.register_buffer(
            "loss_weights", torch.tensor([float(weights[name]) for name in self._head_names])
        )

    def get_loss_weights(self) -> dict[str, float]:
        """Return the current per-head weights for logging/experiments."""
        weights = self.loss_weights
        if not isinstance(weights, torch.Tensor):
            return {name: 1.0 for name in self._head_names}
        return {name: float(weights[i].item()) for i, name in enumerate(self._head_names)}

    def set_loss_weights(self, updates: dict[str, float]) -> None:
        """Update per-head weights safely at runtime."""
        if not isinstance(updates, dict):
            raise ValueError("updates must be a dictionary")
        weights = self.loss_weights
        if not isinstance(weights, torch.Tensor):
            raise ValueError("loss_weights buffer is not a tensor")
        with torch.no_grad():
            for i, name in enumerate(self._head_names):
                if name in updates:
                    v = float(updates[name])
                    if v < 0.0:
                        raise ValueError(f"loss weight for {name} must be >= 0")
                    weights[i] = v

    def forward(
        self, predictions: Mapping[str, torch.Tensor], targets: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Return each head's unweighted loss, and ``total_loss``, their weighted sum."""
        self._check_inputs(predictions, targets)
        matched = self._match(predictions, targets)
        losses = {
            head: self._head_loss(head, predictions, targets, matched) for head in self._head_names
        }
        weighted = [self.loss_weights[i] * losses[head] for i, head in enumerate(self._head_names)]
        return {**losses, "total_loss": torch.stack(weighted).sum()}

    def _check_inputs(self, predictions: Mapping[str, Any], targets: Mapping[str, Any]) -> None:
        """Raise when any configured head lacks its model output or its target."""
        outputs_needed = {HEAD_OUTPUT_KEYS[head] for head in self._head_names}
        targets_needed = {HEAD_TARGET_KEYS[head] for head in self._head_names}
        if MATCHED_HEADS.intersection(self._head_names):
            outputs_needed.update(MATCHING_OUTPUT_KEYS)
            targets_needed.update(MATCHING_TARGET_KEYS)
        missing = [
            *(f"model output '{k}'" for k in sorted(outputs_needed) if predictions.get(k) is None),
            *(f"target '{k}'" for k in sorted(targets_needed) if targets.get(k) is None),
        ]
        if missing:
            raise LossContractError(
                f"loss heads {self._head_names} cannot be computed; missing {', '.join(missing)}"
            )

    def _match(
        self, predictions: Mapping[str, Any], targets: Mapping[str, Any]
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Assign each object to one grid location. Empty when no active head needs it."""
        if not MATCHED_HEADS.intersection(self._head_names):
            return {}, {}
        pairs = build_matched_pred_targets(dict(predictions), dict(targets))
        objects = int(valid_gt_mask(targets["boxes"]).sum())
        assigned = int(pairs[1]["labels"].numel())
        if assigned != objects:
            raise RuntimeError(f"matching assigned {assigned} of {objects} objects to locations")
        return pairs

    def _head_loss(
        self,
        head: str,
        predictions: Mapping[str, torch.Tensor],
        targets: Mapping[str, torch.Tensor],
        matched: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """One head's unweighted loss."""
        loss_fn = self.loss_functions[head]
        matched_predictions, matched_targets = matched
        if head == "objectness":
            logits = predictions[HEAD_OUTPUT_KEYS[head]]
            return loss_fn(logits, matched_targets["objectness"].to(logits.dtype))
        if head not in _MATCHED_PAIR_KEYS:
            return loss_fn(predictions[HEAD_OUTPUT_KEYS[head]], targets[HEAD_TARGET_KEYS[head]])
        prediction_key, target_key = _MATCHED_PAIR_KEYS[head]
        prediction, target = matched_predictions[prediction_key], matched_targets[target_key]
        if target.shape[0] == 0:
            return prediction.new_zeros(())  # No objects in the batch: only objectness can learn.
        if head == "classification":  # ClassificationLoss takes [B, N, C] and [B, N].
            return loss_fn(prediction.unsqueeze(0), target.unsqueeze(0))
        return loss_fn(prediction, target)


GROUND_TRUTH_SOURCES = {
    "objectness": "COCO annotations (binary object presence)",
    "classification": "COCO class labels",
    "box": "COCO bounding boxes (normalized)",
    "distance": "Synthetic/calibrated distance zones",
    "urgency": "Expert-annotated urgency labels",
    "uncertainty": "Derived from prediction variance (self-supervised)",
    "depth": "Depth sensors (RGB-D) or stereo vision",
    "motion": "Optical flow (Lucas-Kanade or deep flow)",
    "scene_description": "Human-annotated scene descriptions",
    "ocr": "Text detection datasets (ICDAR, COCO-Text)",
    "fatigue": "User interaction logs (time-based, interaction patterns)",
}
