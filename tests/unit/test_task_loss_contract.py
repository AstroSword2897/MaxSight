"""GradNorm uses the real head losses, and missing labels stay missing."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from ml.training.assistive_metrics import AssistiveEvalAccumulator  # noqa: E402
from ml.training.losses import (  # noqa: E402
    BoxRegressionLoss,
    ClassificationLoss,
    DistanceZoneLoss,
    LossContractError,
    MultiHeadLoss,
    ObjectnessLoss,
    UrgencyLoss,
)
from ml.training.task_balancing import GradNormMultiHeadLoss  # noqa: E402
from torch import nn  # noqa: E402

CLASSES, LOCATIONS = 5, 8


class TinyDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.shared = nn.Linear(6, 16)
        self.out = nn.Linear(16, LOCATIONS * (CLASSES + 4 + 1 + 3) + 4)

    def forward(self, x):
        flat = self.out(torch.tanh(self.shared(x)))
        grid = flat[:, :-4].reshape(len(x), LOCATIONS, -1)
        cls, box, obj, dist = grid.split([CLASSES, 4, 1, 3], dim=-1)
        return {
            "classifications": cls,
            "boxes": box.sigmoid(),
            "objectness_logits": obj[..., 0],
            "distance_zones": dist,
            "urgency_scores": flat[:, -4:],
        }


def _heads() -> dict[str, nn.Module]:
    return {
        "objectness": ObjectnessLoss(),
        "classification": ClassificationLoss(num_classes=CLASSES),
        "box": BoxRegressionLoss(),
        "distance": DistanceZoneLoss(),
        "urgency": UrgencyLoss(),
    }


def _targets(**changes) -> dict[str, torch.Tensor]:
    boxes = [[[0.3, 0.3, 0.2, 0.2], [0.7, 0.6, 0.2, 0.3]], [[0.5, 0.5, 0.4, 0.4], [0, 0, 0, 0]]]
    return {
        "labels": torch.tensor([[1, 2], [3, 0]]),
        "boxes": torch.tensor(boxes),
        "distance": torch.tensor([[0, 2], [1, 0]]),
        "urgency": torch.tensor([3, 1]),
        "num_objects": torch.tensor([2, 1]),
        **changes,
    }


@pytest.fixture
def model():
    return TinyDetector()


@pytest.fixture
def images():
    return torch.randn(2, 6, generator=torch.Generator().manual_seed(1))


def _gradnorm(model, **kwargs) -> GradNormMultiHeadLoss:
    return GradNormMultiHeadLoss(_heads(), shared_params=list(model.shared.parameters()), **kwargs)


def test_gradnorm_reports_the_same_head_losses_as_the_plain_loss(model, images):
    outputs = model(images)
    plain = MultiHeadLoss(_heads())(outputs, _targets())

    _, metrics = _gradnorm(model)(outputs, _targets())

    assert metrics["head_losses"] == pytest.approx({h: plain[h].item() for h in _heads()})


@pytest.mark.parametrize("missing", ["urgency", "labels", "boxes"])
def test_gradnorm_raises_on_a_missing_target(model, images, missing):
    targets = {k: v for k, v in _targets().items() if k != missing}

    with pytest.raises(LossContractError, match=missing):
        _gradnorm(model)(model(images), targets)


def test_gradnorm_raises_when_a_head_fails(model, images):
    class Broken(nn.Module):
        def forward(self, *args):
            raise RuntimeError("head failed")

    loss = GradNormMultiHeadLoss({**_heads(), "urgency": Broken()})

    with pytest.raises(RuntimeError, match="head failed"):
        loss(model(images), _targets())


@pytest.mark.parametrize("use_gradnorm", [True, False])
@pytest.mark.parametrize("output", ["urgency_scores", "distance_zones"])
def test_nan_output_makes_the_total_nan_instead_of_zero(model, images, output, use_gradnorm):
    outputs = {**model(images)}
    outputs[output] = outputs[output] * float("nan")
    loss = _gradnorm(model, update_interval=1) if use_gradnorm else MultiHeadLoss(_heads())

    result = loss(outputs, _targets())
    total = result[0] if use_gradnorm else result["total_loss"]

    assert torch.isnan(total)


def test_nan_does_not_change_the_task_weights(model, images):
    loss = _gradnorm(model, update_interval=1)
    before = loss.task_weights.clone()
    outputs = {**model(images)}
    outputs["urgency_scores"] = outputs["urgency_scores"] * float("nan")

    loss(outputs, _targets(), model=model)

    assert torch.equal(loss.task_weights, before)


def test_total_has_no_gradient_when_the_outputs_have_none(model, images):
    with torch.no_grad():
        outputs = model(images)

    total, _ = _gradnorm(model)(outputs, _targets())

    assert not total.requires_grad


def test_main_optimizer_never_updates_the_task_weights(model, images):
    loss = _gradnorm(model, update_interval=10**6)
    before = loss.task_weights.clone()
    optimizer = torch.optim.SGD([*model.parameters(), *loss.parameters()], lr=1.0)

    total, _ = loss(model(images), _targets(), model=model)
    total.backward()
    optimizer.step()

    assert loss.task_weights.grad is None
    assert torch.equal(loss.task_weights, before)


def test_gradnorm_update_follows_its_own_rule_and_keeps_accumulated_gradients(model, images):
    loss = _gradnorm(model, update_interval=1)
    model.shared.weight.grad = torch.ones_like(model.shared.weight)

    loss(model(images), _targets(), model=model)  # the first step only records the starting losses
    before = loss.task_weights.clone()
    _, metrics = loss(model(images), _targets(), model=model)

    change = (loss.task_weights / before - 1).abs()
    assert 0 < change.max() <= 0.001 + 1e-6, "at most 1% of a clamped 0.1 step"
    assert set(metrics["gradient_norms"]) == set(_heads())
    assert torch.equal(model.shared.weight.grad, torch.ones_like(model.shared.weight))


def test_head_without_labels_keeps_its_task_weight(model, images):
    loss = _gradnorm(model, update_interval=1)
    unlabelled = _targets(urgency=torch.tensor([-1, -1]))
    urgency = loss.head_names.index("urgency")

    for _ in range(3):
        loss(model(images), unlabelled, model=model)
    assert loss.task_weights[urgency] == 1.0
    for _ in range(3):
        total, _ = loss(model(images), _targets(), model=model)
    assert torch.isfinite(total)
    assert loss.task_weights[urgency] != 1.0


def test_missing_distance_is_not_trained_as_near(model, images):
    head = MultiHeadLoss({"distance": DistanceZoneLoss()})
    outputs = model(images)
    partly = _targets(distance=torch.tensor([[0, 0], [-1, -1]]))

    none = head(outputs, _targets(distance=torch.full((2, 2), -1)))["distance"]
    mixed = head(outputs, partly)["distance"]
    first_only = head({k: v[:1] for k, v in outputs.items()}, {k: v[:1] for k, v in partly.items()})["distance"]

    assert none == 0 and not none.requires_grad
    assert mixed.item() == pytest.approx(first_only.item()), "unlabelled objects must not dilute the loss"


def test_missing_urgency_does_not_dilute_the_loss():
    scores = torch.tensor([[0.1, 0.2, 0.3, 0.4], [1.0, 0.0, 0.0, 0.0]])

    both = UrgencyLoss()(scores, torch.tensor([3, -1]))

    assert both.item() == pytest.approx(UrgencyLoss()(scores[:1], torch.tensor([3])).item())


def test_unlabelled_urgency_is_left_out_of_the_validation_proxies():
    metrics = AssistiveEvalAccumulator()
    danger = torch.tensor([[0.0, 0.0, 0.0, 5.0]] * 3)

    metrics.update(danger, torch.tensor([3, -1, -1]))

    assert (metrics.hazard_total, metrics.safe_total, metrics.level_total) == (1, 0, 1)


@pytest.mark.parametrize(
    ("record", "urgency", "distance"),
    [
        ({"objects": [{}]}, -1, -1),
        ({"objects": [{"urgency": 2, "distance": 0}]}, 2, 0),
        ({"objects": [{"urgency": 0}, {}]}, -1, -1),
        ({"objects": [{}], "urgency": 1}, 1, -1),
        ({"objects": []}, -1, None),
        ({"objects": [{"urgency": 3}, {}]}, 3, -1),
    ],
    ids=["none", "complete", "one_missing", "scene_label", "no_objects", "danger_known"],
)
def test_dataset_marks_missing_labels(tmp_path, record, urgency, distance):
    from ml.data.dataset import MaxSightDataset
    from PIL import Image

    Image.new("RGB", (32, 32)).save(tmp_path / "a.jpg")
    objects = [{"category": "person", "box": [0.5, 0.5, 0.2, 0.2], **o} for o in record["objects"]]
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps([{**record, "image_id": "a", "image_path": "a.jpg", "objects": objects}]))

    sample = MaxSightDataset(tmp_path, path, tmp_path)[0]

    assert int(sample["urgency"]) == urgency
    if distance is not None:
        assert int(sample["distance"][0]) == distance
