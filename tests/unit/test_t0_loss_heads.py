"""Regression tests: the T0 baseline loss trains every head it is configured with.

Before this fix ``MultiHeadLoss`` looked each head up under its own name in both the model outputs
and the targets, and skipped any head it could not find. MaxSightCNN names its outputs
``classifications``, ``boxes``, ``objectness_logits``, ``distance_zones`` and ``urgency_scores``; the
dataset names its targets ``labels``, ``boxes``, ``distance`` and ``urgency``. No T0 head matched
in both, so the total loss was the float 0.0 and the train loop added a 1e-8 term so that
``backward()`` would still run. The model then trained on nothing.

The model outputs are per grid location and the targets are per object, so detection heads also
need each object assigned to one location first (Hungarian matching, as the GradNorm loss does).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from ml.models.maxsight_cnn import TierConfig, create_model  # noqa: E402
from ml.training import runner  # noqa: E402
from ml.training.losses import (  # noqa: E402
    BoxRegressionLoss,
    ClassificationLoss,
    DepthLoss,
    MultiHeadLoss,
)
from ml.training.run_config import ResolvedTrainingConfig  # noqa: E402
from ml.training.train_loop import ProductionTrainLoop  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
T0_CONFIG = REPO_ROOT / "ml" / "training" / "configs" / "t0_baseline.yaml"

# What MaxSightCNN returns for each T0 head, and what the dataset provides for it.
T0_HEAD_OUTPUTS = {
    "objectness": "objectness_logits",
    "classification": "classifications",
    "box": "boxes",
    "distance": "distance_zones",
    "urgency": "urgency_scores",
}
T0_TARGET_KEYS = ("labels", "boxes", "distance", "urgency")
# Modules of MaxSightCNN that produce each T0 output.
T0_HEAD_MODULES = ("obj_head", "cls_head", "box_head", "distance_head", "urgency_head")

GRID_LOCATIONS = 196  # 14 x 14 at 224 x 224 input.
IMAGE_SIZE = 224
TRAINING_STEPS = 15  # one batch per epoch


@pytest.fixture(scope="module")
def t0_resolved() -> ResolvedTrainingConfig:
    return ResolvedTrainingConfig.from_sources(
        T0_CONFIG, cli_overrides={"run_id": "test", "experiment": "ci"}
    )


@pytest.fixture(scope="module")
def t0_model(t0_resolved: ResolvedTrainingConfig) -> nn.Module:
    """One real T0 model per module: building it takes seconds. Tests may change its weights."""
    torch.manual_seed(0)
    model = create_model(
        num_classes=t0_resolved.model.num_classes,
        use_audio=False,
        condition_mode=None,
        tier_config=TierConfig.from_dict(t0_resolved.to_canonical_dict()["model"]),
    )
    return model.eval()  # No dropout noise; gradients still flow.


@pytest.fixture
def t0_loss(t0_resolved: ResolvedTrainingConfig) -> nn.Module:
    return runner._build_loss(t0_resolved)


def _targets(objects: list[list[tuple[int, list[float], int]]], max_objects: int = 10) -> dict:
    """Dataset-format targets: one (class, [cx, cy, w, h], distance zone) per object, zero padded."""
    batch = len(objects)
    labels = torch.zeros(batch, max_objects, dtype=torch.long)
    boxes = torch.zeros(batch, max_objects, 4)
    distance = torch.zeros(batch, max_objects, dtype=torch.long)
    for b, image_objects in enumerate(objects):
        for i, (label, box, zone) in enumerate(image_objects):
            labels[b, i] = label
            boxes[b, i] = torch.tensor(box)
            distance[b, i] = zone
    return {
        "labels": labels,
        "boxes": boxes,
        "distance": distance,
        "urgency": torch.tensor([b % 4 for b in range(batch)], dtype=torch.long),
        "num_objects": torch.tensor([len(o) for o in objects], dtype=torch.long),
    }


TWO_IMAGES = [
    [(3, [0.3, 0.3, 0.2, 0.2], 0), (17, [0.7, 0.6, 0.3, 0.4], 2)],
    [(5, [0.5, 0.5, 0.4, 0.4], 1)],
]


def _fake_outputs(batch: int = 2, num_classes: int = 622) -> dict[str, torch.Tensor]:
    """Outputs with MaxSightCNN's names, shapes and activations, as graph leaves."""
    torch.manual_seed(1)
    outputs = {
        "classifications": torch.randn(batch, GRID_LOCATIONS, num_classes),
        "boxes": torch.rand(batch, GRID_LOCATIONS, 4) * 0.5 + 0.25,
        "objectness_logits": torch.randn(batch, GRID_LOCATIONS),
        "distance_zones": torch.randn(batch, GRID_LOCATIONS, 3),
        "urgency_scores": torch.randn(batch, 4),
    }
    return {key: value.requires_grad_(True) for key, value in outputs.items()}


def _weights(loss: nn.Module) -> dict[str, float]:
    return loss.get_loss_weights()


# --- the real T0 model with the loss the runner builds for it -------------------------------


def test_t0_loss_computes_every_configured_head(t0_model, t0_loss) -> None:
    torch.manual_seed(2)
    outputs = t0_model(torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE))

    result = t0_loss(outputs, _targets(TWO_IMAGES))

    heads = set(t0_loss.loss_functions)
    assert heads == set(T0_HEAD_OUTPUTS)
    assert heads <= set(result), f"heads not computed: {sorted(heads - set(result))}"
    for head in heads:
        value = result[head]
        assert torch.isfinite(value) and value.item() > 0.0, (head, value)
    weights = _weights(t0_loss)
    expected_total = sum(weights[head] * result[head] for head in heads)
    assert torch.is_tensor(result["total_loss"]) and result["total_loss"].requires_grad
    assert torch.allclose(result["total_loss"], expected_total)


def test_each_t0_head_sends_gradient_to_its_model_output(t0_model, t0_loss) -> None:
    torch.manual_seed(3)
    outputs = t0_model(torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE))
    result = t0_loss(outputs, _targets(TWO_IMAGES))

    for head, output_key in T0_HEAD_OUTPUTS.items():
        (grad,) = torch.autograd.grad(result[head], outputs[output_key], retain_graph=True)
        assert grad.abs().sum().item() > 0.0, f"{head} loss gives {output_key} no gradient"


def test_t0_loss_reaches_the_weights_of_every_head_and_the_backbone(t0_model, t0_loss) -> None:
    """Weight decay moves parameters without any gradient, so check the gradients themselves."""
    torch.manual_seed(5)
    t0_model.zero_grad(set_to_none=True)
    outputs = t0_model(torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE))

    t0_loss(outputs, _targets(TWO_IMAGES))["total_loss"].backward()

    for name in (*T0_HEAD_MODULES, "conv1", "layer4"):
        gradients = [p.grad for p in getattr(t0_model, name).parameters() if p.grad is not None]
        largest = max((g.abs().max().item() for g in gradients), default=0.0)
        assert largest > 1e-5, f"{name}: largest gradient {largest}"  # the old stand-in gave ~1e-8
    t0_model.zero_grad(set_to_none=True)


def test_t0_training_updates_every_head_and_halves_the_loss(t0_model, t0_loss, tmp_path) -> None:
    """The real T0 path: ProductionTrainLoop, its AdamW optimizer, gradient clipping."""
    torch.manual_seed(4)
    images = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    targets = _targets(TWO_IMAGES)

    def collate(batch: list[Any]) -> Any:
        return torch.stack([item[0] for item in batch]), targets

    loop = ProductionTrainLoop(
        model=t0_model,
        train_loader=DataLoader(TensorDataset(images), batch_size=2, collate_fn=collate),
        loss_fn=t0_loss,
        device="cpu",
        num_epochs=TRAINING_STEPS,
        learning_rate=1.5e-3,  # t0_baseline.yaml
        checkpoint_dir=str(tmp_path / "ckpt"),
        use_mixed_precision=False,
        warmup_epochs=0,
        num_classes=622,
        logger=logging.getLogger("test_t0_loss_heads"),
    )
    before = {
        name: [p.detach().clone() for p in getattr(t0_model, name).parameters()]
        for name in T0_HEAD_MODULES
    }

    epoch_losses = [loop.train_epoch(epoch) for epoch in range(TRAINING_STEPS)]

    for stats in epoch_losses:
        assert stats["processed_batches"] == 1 and stats["skipped_batches"] == 0, stats
    for name, old in before.items():
        new = list(getattr(t0_model, name).parameters())
        changed = sum((a - b).abs().sum().item() for a, b in zip(old, new, strict=True))
        assert changed > 0.0, f"{name} parameters did not change"
    losses = [stats["loss"] for stats in epoch_losses]
    assert all(loss > 1e-3 for loss in losses), losses  # A real loss, not the old 1e-8 term.
    # The loss rises for the first few steps and dropout adds noise, so compare averages. Three
    # seeds measured over 30 steps all fell by more than 75%.
    assert sum(losses[-5:]) / 5 < 0.5 * sum(losses[:3]) / 3, losses


# --- missing or unexpected heads are rejected, never skipped ---------------------------------


@pytest.mark.parametrize("output_key", sorted(set(T0_HEAD_OUTPUTS.values())))
def test_missing_model_output_is_rejected(t0_loss, output_key: str) -> None:
    outputs = _fake_outputs()
    del outputs[output_key]

    with pytest.raises(ValueError, match=output_key):
        t0_loss(outputs, _targets(TWO_IMAGES))


@pytest.mark.parametrize("target_key", T0_TARGET_KEYS)
def test_missing_target_is_rejected(t0_loss, target_key: str) -> None:
    targets = _targets(TWO_IMAGES)
    del targets[target_key]

    with pytest.raises(ValueError, match=target_key):
        t0_loss(_fake_outputs(), targets)


@pytest.mark.parametrize(
    "head, loss_fn",
    [
        ("classifications", ClassificationLoss(num_classes=622)),  # an output name, not a head
        ("depth", DepthLoss()),  # needs an uncertainty input this loss never passes
    ],
)
def test_unsupported_loss_head_is_rejected(head: str, loss_fn: nn.Module) -> None:
    with pytest.raises(ValueError, match=head):
        MultiHeadLoss({head: loss_fn}, loss_weights={head: 1.0})


@pytest.mark.parametrize(
    "weights", [{"box": 1.0, "urgency": 2.0}, {}], ids=["extra weight", "missing weight"]
)
def test_loss_weights_must_name_exactly_the_heads(weights: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="weight"):
        MultiHeadLoss({"box": BoxRegressionLoss()}, loss_weights=weights)


def test_head_buffers_move_with_the_loss(t0_loss) -> None:
    """Urgency and distance class weights are buffers; a plain dict hid them from .to(device)."""
    moved = t0_loss.to(torch.float64)

    assert moved.loss_functions["urgency"].class_weights.dtype == torch.float64
    assert moved.loss_functions["distance"].class_weights.dtype == torch.float64


def test_saturated_objectness_still_learns(t0_loss) -> None:
    """A new T0 model gives logits above 100, where the sigmoid is exactly 1 and has no gradient."""
    outputs = _fake_outputs()
    outputs["objectness_logits"] = torch.full((2, GRID_LOCATIONS), 100.0, requires_grad=True)

    t0_loss(outputs, _targets(TWO_IMAGES))["objectness"].backward()

    gradient = outputs["objectness_logits"].grad
    background = gradient[gradient != 0]
    assert background.numel() == 2 * GRID_LOCATIONS - 3  # all but the three matched locations
    assert (background > 0).all()  # pushes the false objectness down


# --- what is and is not supervised -----------------------------------------------------------


def test_images_without_objects_train_objectness_only(t0_loss) -> None:
    outputs = _fake_outputs()

    result = t0_loss(outputs, _targets([[], []]))

    assert result["objectness"].item() > 0.0  # every location is pushed towards background
    for head in ("classification", "box", "distance"):
        assert result[head].item() == 0.0, head  # nothing to match, so nothing to supervise
    assert result["urgency"].item() > 0.0
    assert result["total_loss"].requires_grad


def test_padded_rows_are_not_supervised(t0_loss) -> None:
    """One real object, nine zero-padded rows. Location 0 predicts the object exactly."""
    outputs = _fake_outputs(batch=1)
    with torch.no_grad():
        outputs["boxes"][0, 0] = torch.tensor([0.4, 0.4, 0.2, 0.2])
        outputs["classifications"][0, 0] = -30.0
        outputs["classifications"][0, 0, 7] = 30.0
        outputs["distance_zones"][0, 0] = torch.tensor([-30.0, 30.0, -30.0])

    result = t0_loss(outputs, _targets([[(7, [0.4, 0.4, 0.2, 0.2], 1)]]))

    # A padded row (class 0, zero box) matched to any location would make these losses large.
    assert result["box"].item() == pytest.approx(0.0, abs=1e-6)
    assert result["classification"].item() == pytest.approx(0.0, abs=1e-6)
    assert result["distance"].item() == pytest.approx(0.0, abs=1e-6)


def test_rows_with_zero_height_are_padding_for_matching_and_supervision(t0_loss) -> None:
    """The matcher and the target builder must agree on which rows are objects."""
    outputs = _fake_outputs(batch=1)
    with torch.no_grad():
        for location, (label, box) in enumerate(
            [(7, [0.3, 0.3, 0.2, 0.2]), (5, [0.7, 0.7, 0.2, 0.2])]
        ):
            outputs["boxes"][0, location] = torch.tensor(box)
            outputs["classifications"][0, location] = -30.0
            outputs["classifications"][0, location, label] = 30.0
            outputs["distance_zones"][0, location] = torch.tensor([-30.0, 30.0, -30.0])
    objects = [
        (7, [0.3, 0.3, 0.2, 0.2], 1),
        (9, [0.5, 0.5, 0.2, 0.0], 1),  # zero height: not an object
        (5, [0.7, 0.7, 0.2, 0.2], 1),
    ]

    result = t0_loss(outputs, _targets([objects]))

    assert result["classification"].item() == pytest.approx(0.0, abs=1e-6)
    assert result["box"].item() == pytest.approx(0.0, abs=1e-6)


# --- the train loop fails loudly instead of inventing a gradient ------------------------------


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(3, 1)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"score": self.head(images.mean(dim=(2, 3)))}


class _ReturnsLoss(nn.Module):
    def __init__(self, result: Any) -> None:
        super().__init__()
        self.result = result

    def forward(self, outputs: Any, targets: Any) -> Any:
        return self.result


def _tiny_loop(
    tmp_path: Path,
    model: nn.Module,
    loss_fn: nn.Module | None,
    with_val: bool = False,
    **kwargs: Any,
) -> ProductionTrainLoop:
    def collate(batch: list[Any]) -> Any:
        images = torch.stack([item[0] for item in batch])
        return images, _targets([[(1, [0.5, 0.5, 0.2, 0.2], 1)]] * images.shape[0])

    data = TensorDataset(torch.rand(4, 3, 8, 8))
    loader = DataLoader(data, batch_size=2, collate_fn=collate)
    return ProductionTrainLoop(
        model=model,
        train_loader=loader,
        val_loader=loader if with_val else None,
        loss_fn=loss_fn,
        device="cpu",
        num_epochs=1,
        checkpoint_dir=str(tmp_path / "ckpt"),
        use_mixed_precision=False,
        warmup_epochs=0,
        **kwargs,
    )


class _OneParameterPerOutput(nn.Module):
    """MaxSightCNN's T0 outputs, each scaled by its own parameter."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.ParameterDict(
            {key: nn.Parameter(torch.ones(1)) for key in T0_HEAD_OUTPUTS.values()}
        )

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = _fake_outputs(batch=images.shape[0])
        return {key: raw[key].detach() * self.scale[key] for key in raw}


def test_gradnorm_tiers_train_on_the_loss_they_report(tmp_path) -> None:
    """T1 to T5 use GradNorm. The loop trained on a float copy of its total, so on nothing."""
    resolved = ResolvedTrainingConfig.from_sources(
        T0_CONFIG.with_name("t1_attention.yaml"),
        cli_overrides={"run_id": "test", "experiment": "ci"},
    )
    model = _OneParameterPerOutput()
    loop = _tiny_loop(tmp_path, model, runner._build_loss(resolved), use_gradnorm=True)
    targets = _targets(TWO_IMAGES)

    total, _ = loop.compute_multihead_loss(model(torch.rand(2, 3, 8, 8)), targets)
    total.backward()

    for key, parameter in model.scale.items():
        assert parameter.grad is not None and parameter.grad.abs().item() > 1e-5, key


def test_train_loop_rejects_a_loss_without_gradient(tmp_path) -> None:
    loop = _tiny_loop(tmp_path, _TinyModel(), _ReturnsLoss({"total_loss": torch.tensor(0.0)}))
    outputs = loop.model(torch.rand(2, 3, 8, 8))

    with pytest.raises(ValueError, match="gradient"):
        loop.compute_multihead_loss(outputs, {}, is_training=True)


def test_train_loop_rejects_an_unknown_loss_result(tmp_path) -> None:
    loop = _tiny_loop(tmp_path, _TinyModel(), _ReturnsLoss(None))
    outputs = loop.model(torch.rand(2, 3, 8, 8))

    with pytest.raises(ValueError, match="NoneType"):
        loop.compute_multihead_loss(outputs, {}, is_training=True)


def test_train_loop_rejects_a_loss_result_without_total(tmp_path) -> None:
    loop = _tiny_loop(tmp_path, _TinyModel(), _ReturnsLoss({"box": torch.tensor(1.0)}))
    outputs = loop.model(torch.rand(2, 3, 8, 8))

    with pytest.raises(ValueError, match="total_loss"):
        loop.compute_multihead_loss(outputs, {}, is_training=True)


def test_validation_without_a_loss_function_is_an_error(tmp_path) -> None:
    """It used to report a validation loss of 0.0, which checkpoint selection then preferred."""
    loop = _tiny_loop(tmp_path, _TinyModel(), None, with_val=True)

    with pytest.raises(ValueError, match="loss function"):
        loop.validate(0)


class _ScoreLoss(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, outputs: Any, targets: Any) -> dict[str, torch.Tensor]:
        return {"total_loss": outputs["score"].sum() * 0.0 + self.value}


def test_non_finite_training_loss_skips_the_batch_and_keeps_the_weights(tmp_path) -> None:
    model = _TinyModel()
    loop = _tiny_loop(tmp_path, model, _ScoreLoss(float("nan")), max_skipped_batch_ratio=1.0)
    before = [p.detach().clone() for p in model.parameters()]

    stats = loop.train_epoch(0)

    assert stats["skipped_batches"] == 2 and stats["processed_batches"] == 0, stats
    for old, new in zip(before, model.parameters(), strict=True):
        assert torch.equal(old, new) and torch.isfinite(new).all()


class _DetectorWithoutDistance(nn.Module):
    """Has every T0 output except distance_zones."""

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(3, 1)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        bias = self.head(images.mean(dim=(2, 3))).view(-1, 1)
        outputs = _fake_outputs(batch=images.shape[0])
        outputs.pop("distance_zones")
        outputs["boxes"] = (outputs["boxes"] + 0.0 * bias.unsqueeze(-1)).clamp(0, 1)
        return outputs


def test_train_epoch_stops_at_a_missing_head_instead_of_skipping_batches(tmp_path, t0_loss) -> None:
    loop = _tiny_loop(tmp_path, _DetectorWithoutDistance(), t0_loss)

    with pytest.raises(ValueError, match="distance_zones"):
        loop.train_epoch(0)


def test_validate_stops_at_a_missing_head_instead_of_skipping_batches(tmp_path, t0_loss) -> None:
    loop = _tiny_loop(tmp_path, _DetectorWithoutDistance(), t0_loss, with_val=True)

    with pytest.raises(ValueError, match="distance_zones"):
        loop.validate(0)
