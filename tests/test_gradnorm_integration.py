"""ProductionTrainLoop with GradNorm on the T0 model (the loss itself: tests/unit/test_task_loss_contract.py)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from ml.models.maxsight_cnn import CapabilityTier, TierConfig, create_model  # noqa: E402
from ml.training.losses import (  # noqa: E402
    BoxRegressionLoss,
    ClassificationLoss,
    DistanceZoneLoss,
    MultiHeadLoss,
    ObjectnessLoss,
    UrgencyLoss,
)
from ml.training.optim import is_backbone  # noqa: E402
from ml.training.train_loop import ProductionTrainLoop  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

NUM_CLASSES = 10


def _sample(index: int) -> dict[str, torch.Tensor]:
    return {
        "images": torch.randn(3, 224, 224, generator=torch.Generator().manual_seed(index)),
        "labels": torch.tensor([index]),
        "boxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]]),
        "distance": torch.tensor([index % 3]),
        "urgency": torch.tensor(index % 4),
        "num_objects": torch.tensor(1),
    }


def _loss() -> MultiHeadLoss:
    return MultiHeadLoss(
        {
            "objectness": ObjectnessLoss(),
            "classification": ClassificationLoss(num_classes=NUM_CLASSES),
            "box": BoxRegressionLoss(),
            "distance": DistanceZoneLoss(),
            "urgency": UrgencyLoss(),
        }
    )


def test_train_epoch_updates_the_model_and_the_task_weights(tmp_path):
    torch.manual_seed(0)
    model = create_model(
        num_classes=NUM_CLASSES, use_audio=False, tier_config=TierConfig.for_tier(CapabilityTier.T0_BASELINE_CNN)
    )
    trainer = ProductionTrainLoop(
        model=model,
        train_loader=DataLoader([_sample(i) for i in range(4)], batch_size=2),
        loss_fn=_loss(),
        device="cpu",
        num_epochs=1,
        warmup_epochs=0,
        ema_decay=0.0,
        use_mixed_precision=False,
        checkpoint_dir=str(tmp_path),
        use_gradnorm=True,
        gradnorm_update_interval=1,
    )
    head_before = model.cls_head[-1].weight.detach().clone()

    metrics = trainer.train_epoch(0)

    assert metrics["skipped_batches"] == 0
    weights = trainer.gradnorm_loss.task_weights
    assert torch.isfinite(weights).all()
    assert not torch.equal(weights, torch.ones_like(weights))
    assert len(trainer.gradnorm_loss.shared_params) == sum(is_backbone(n) for n, _ in model.named_parameters())
    assert not torch.equal(head_before, model.cls_head[-1].weight)
