"""Optimizer parameter groups and learning-rate schedules for ProductionTrainLoop."""

from __future__ import annotations

from typing import Any

from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    ConstantLR,
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LinearLR,
    LRScheduler,
    OneCycleLR,
    SequentialLR,
)

# Modules that start from pretrained ImageNet weights, by exact module path. The hybrid backbone's ViT, FPN
# and projections start from random weights, so they train at the full rate.
BACKBONE_MODULES = (
    "backbone",
    "resnet",
    "conv1",
    "bn1",
    "layer1",
    "layer2",
    "layer3",
    "layer4",
    "hybrid_backbone.cnn_stem",
    "hybrid_backbone.cnn_layer1",
    "hybrid_backbone.cnn_layer2",
    "hybrid_backbone.cnn_layer3",
    "hybrid_backbone.cnn_layer4",
)
WARMUP_START_FACTOR = 0.1
ONECYCLE_WARMUP_FRACTION = 0.3
ONECYCLE_START_DIVISOR = 25.0
SMALLEST_LR = 1e-12  # avoids dividing by a min_lr of 0


def is_backbone(name: str) -> bool:
    """True when a parameter or module name lies inside a pretrained module."""
    return any(name == module or name.startswith(f"{module}.") for module in BACKBONE_MODULES)


def build_param_groups(
    model: nn.Module, *, lr_backbone: float, lr_head: float, weight_decay: float
) -> list[dict[str, Any]]:
    """Group trainable parameters by learning rate and weight decay.

    Order: backbone, head, then the same two for normalization and bias values, which get no decay. Empty
    groups are left out.
    """
    split: dict[tuple[bool, bool], list[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            decays = param.ndim > 1 and not name.endswith("bias")
            split.setdefault((decays, is_backbone(name)), []).append(param)
    return [
        {
            "params": split[(decays, backbone)],
            "lr": lr_backbone if backbone else lr_head,
            "weight_decay": weight_decay if decays else 0.0,
        }
        for decays in (True, False)
        for backbone in (True, False)
        if (decays, backbone) in split
    ]


def build_scheduler(
    optimizer: Optimizer,
    kind: str,
    *,
    total_steps: int,
    warmup_steps: int,
    min_lr: float,
    restart_steps: int = 1,
) -> LRScheduler:
    """Build a schedule that is stepped once per optimizer step and ends at ``min_lr``."""
    total_steps = max(1, total_steps)
    if kind == "onecycle":
        peaks = [group["lr"] for group in optimizer.param_groups]
        return OneCycleLR(
            optimizer,
            max_lr=peaks,
            total_steps=total_steps + 1,  # it reaches its last value one step early, then climbs again
            pct_start=ONECYCLE_WARMUP_FRACTION,
            anneal_strategy="cos",
            div_factor=ONECYCLE_START_DIVISOR,
            # One divisor serves all groups: the fastest ends at min_lr, the others proportionally lower.
            final_div_factor=max(1.0, max(peaks) / ONECYCLE_START_DIVISOR / max(min_lr, SMALLEST_LR)),
        )
    if kind == "cosine_restarts":
        return CosineAnnealingWarmRestarts(optimizer, T_0=max(1, restart_steps), T_mult=2, eta_min=min_lr)
    if kind != "cosine":
        return ConstantLR(optimizer, factor=1.0)
    if warmup_steps <= 0:
        return CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=min_lr)
    warmup = LinearLR(optimizer, start_factor=WARMUP_START_FACTOR, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=min_lr)
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])
