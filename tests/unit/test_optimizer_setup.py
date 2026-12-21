"""Optimizer groups, schedules and weight averaging do what the configuration says."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ml.training.losses import LossContractError  # noqa: E402
from ml.training.optim import build_param_groups, build_scheduler, is_backbone  # noqa: E402
from ml.training.stability_manager import StabilityManager  # noqa: E402
from ml.training.train_loop import EMA, ProductionTrainLoop  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

LR_BACKBONE, LR_HEAD, DECAY = 1e-4, 1e-3, 0.05


class TinyModel(nn.Module):
    """Pretrained-style `layer1` plus a head whose inner names look like backbone names."""

    def __init__(self) -> None:
        super().__init__()
        self.layer1 = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4))
        self.contrast_head = nn.Module()
        self.contrast_head.conv1 = nn.Linear(4, 4)
        self.norm = nn.LayerNorm(4)
        self.cls = nn.Linear(4, 2)

    def forward(self, x):
        feature = self.layer1(x).mean(dim=(2, 3))
        return {"out": self.cls(self.norm(self.contrast_head.conv1(feature)))}


class TinyData(Dataset):
    def __len__(self):
        return 6

    def __getitem__(self, i):
        generator = torch.Generator().manual_seed(i)
        return {
            "images": torch.randn(3, 8, 8, generator=generator),
            "labels": torch.tensor([i % 2]),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
        }


class TinyLoss(nn.Module):
    def forward(self, outputs, targets):
        loss = nn.functional.cross_entropy(outputs["out"], targets["labels"][:, 0])
        return {"total_loss": loss}


def _trainer(tmp_path: Path, **kwargs) -> ProductionTrainLoop:
    torch.manual_seed(0)
    loader = DataLoader(TinyData(), batch_size=2)
    options = {
        "learning_rate": LR_HEAD,
        "weight_decay": DECAY,
        "num_epochs": 2,
        "use_mixed_precision": False,
        "warmup_epochs": 0,
        "ema_decay": 0.9,
        "freeze_backbone": False,
        "freeze_backbone_epochs": 0,
        **kwargs,
    }
    return ProductionTrainLoop(
        model=TinyModel(),
        train_loader=loader,
        val_loader=loader,
        loss_fn=TinyLoss(),
        device="cpu",
        checkpoint_dir=str(tmp_path),
        **options,
    )


def _settings(optimizer, model) -> dict[str, tuple[float, float]]:
    names = {id(p): n for n, p in model.named_parameters()}
    return {names[id(p)]: (g["lr"], g["weight_decay"]) for g in optimizer.param_groups for p in g["params"]}


# --- parameter groups -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("layer4.2.conv3.weight", True),
        ("conv1.weight", True),
        ("hybrid_backbone.cnn_layer3.0.conv1.weight", True),
        ("hybrid_backbone.vit.blocks.0.attn.qkv.weight", False),
        ("hybrid_backbone.fpn.lateral.0.weight", False),
        ("contrast_head.conv1.weight", False),
        ("therapy_state_head.layer1.weight", False),
        ("fpn.layer1.weight", False),
    ],
)
def test_only_pretrained_modules_count_as_backbone(name, expected):
    assert is_backbone(name) is expected


def test_every_parameter_is_in_one_group_with_the_right_rate_and_decay():
    model = TinyModel()
    groups = build_param_groups(model, lr_backbone=LR_BACKBONE, lr_head=LR_HEAD, weight_decay=DECAY)

    grouped = [id(p) for g in groups for p in g["params"]]
    assert len(grouped) == len(set(grouped)) == len(list(model.parameters()))
    settings = _settings(torch.optim.AdamW(groups), model)
    assert settings["layer1.0.weight"] == (LR_BACKBONE, DECAY)
    assert settings["layer1.1.weight"] == (LR_BACKBONE, 0.0)
    assert settings["layer1.0.bias"] == (LR_BACKBONE, 0.0)
    assert settings["contrast_head.conv1.weight"] == (LR_HEAD, DECAY)
    assert settings["norm.weight"] == (LR_HEAD, 0.0)
    assert settings["cls.bias"] == (LR_HEAD, 0.0)


# --- schedules ------------------------------------------------------------------------------------


def _optimizer() -> torch.optim.Optimizer:
    groups = build_param_groups(TinyModel(), lr_backbone=LR_BACKBONE, lr_head=LR_HEAD, weight_decay=DECAY)
    return torch.optim.AdamW(groups)


@pytest.mark.parametrize("warmup", [0, 5])
def test_cosine_ends_at_min_lr(warmup):
    optimizer = _optimizer()
    scheduler = build_scheduler(optimizer, "cosine", total_steps=50, warmup_steps=warmup, min_lr=1e-6)
    for _ in range(50):
        optimizer.step()
        scheduler.step()

    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([1e-6] * 4, rel=1e-3)


def test_onecycle_keeps_the_backbone_at_its_lower_rate():
    optimizer = _optimizer()
    scheduler = build_scheduler(optimizer, "onecycle", total_steps=50, warmup_steps=0, min_lr=1e-6)
    peaks = [0.0] * 4
    for _ in range(50):
        optimizer.step()
        scheduler.step()
        peaks = [max(p, g["lr"]) for p, g in zip(peaks, optimizer.param_groups)]

    assert optimizer.param_groups[1]["lr"] == pytest.approx(1e-6, rel=1e-3)
    assert peaks == pytest.approx([LR_BACKBONE, LR_HEAD, LR_BACKBONE, LR_HEAD], rel=0.02)


@pytest.mark.parametrize("accumulation", [1, 2])
@pytest.mark.parametrize("scheduler_type", ["cosine", "onecycle"])
def test_training_reaches_the_end_of_the_schedule(tmp_path, scheduler_type, accumulation):
    trainer = _trainer(
        tmp_path, scheduler_type=scheduler_type, min_lr=1e-6, gradient_accumulation_steps=accumulation
    )
    trainer.train()

    assert trainer.optimizer.param_groups[1]["lr"] < LR_HEAD * 0.05


def test_runner_passes_min_lr_from_the_yaml():
    source = (Path(__file__).resolve().parents[2] / "ml" / "training" / "runner.py").read_text()

    assert "min_lr=cfg_train.min_lr" in source


def test_unfreezing_keeps_rates_and_optimizer_history(tmp_path):
    trainer = _trainer(
        tmp_path,
        num_epochs=3,
        freeze_backbone=True,
        freeze_backbone_epochs=1,
        learning_rate_backbone=3e-5,
        learning_rate_head=2e-3,
        scheduler_type="constant",
    )
    trainer.train()

    settings = _settings(trainer.optimizer, trainer.model)
    assert settings["layer1.0.weight"] == (pytest.approx(3e-5), DECAY)
    assert settings["cls.weight"] == (pytest.approx(2e-3), DECAY)
    steps = {n: int(trainer.optimizer.state[p]["step"]) for n, p in trainer.model.named_parameters()}
    assert steps["cls.weight"] == 9, "the head keeps its history from the frozen epoch"
    assert steps["layer1.0.weight"] == 6, "the backbone starts fresh when it is unfrozen"


def test_stability_adjustments_keep_the_groups_apart():
    optimizer = _optimizer()
    manager = StabilityManager(optimizer=optimizer, scheduler=None)

    manager._set_lr(LR_BACKBONE / 2)
    manager._set_weight_decay(0.1)

    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx(
        [LR_BACKBONE / 2, LR_HEAD / 2, LR_BACKBONE / 2, LR_HEAD / 2]
    )
    assert [g["weight_decay"] for g in optimizer.param_groups] == [0.1, 0.1, 0.0, 0.0]


# --- weight averaging -----------------------------------------------------------------------------


def _weights(model) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _same(a, b) -> bool:
    return all(torch.equal(a[n], b[n]) for n in a)


def test_average_survives_apply_and_restore():
    model = TinyModel()
    ema = EMA(model, decay=0.5)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    average, raw = copy.deepcopy(ema.shadow), _weights(model)

    ema.apply_shadow(model)
    assert _same(average, _weights(model))
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()  # nothing done to the model may reach the average
    ema.restore(model)

    assert _same(raw, _weights(model))
    assert _same(average, ema.shadow)


def test_average_covers_layers_that_start_frozen():
    model = TinyModel()
    model.layer1.requires_grad_(False)

    assert "layer1.0.weight" in EMA(model).shadow


@pytest.mark.parametrize("failure", ["no_loader", "error"])
def test_validation_always_restores_the_raw_weights(tmp_path, monkeypatch, failure):
    trainer = _trainer(tmp_path)
    trainer.train_epoch(0)
    raw = _weights(trainer.model)
    assert not _same(raw, trainer.ema.shadow)

    if failure == "no_loader":
        trainer.val_loader = None
        trainer.validate(0)
    else:

        def broken(*args, **kwargs):
            raise LossContractError("broken")

        monkeypatch.setattr(trainer, "compute_multihead_loss", broken)
        with pytest.raises(LossContractError):
            trainer.validate(0)

    assert _same(raw, _weights(trainer.model))


def test_best_checkpoint_holds_the_weights_that_were_validated(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.train_epoch(0)
    trainer._save_checkpoint(0, is_best=True)

    best = torch.load(tmp_path / "best_model.pt", weights_only=False)
    last = torch.load(tmp_path / "last_checkpoint.pt", weights_only=False)
    raw, average = _weights(trainer.model), trainer.ema.shadow
    assert all(torch.equal(best["model_state_dict"][n], average[n]) for n in average)
    assert all(torch.equal(last["model_state_dict"][n], raw[n]) for n in raw)


def test_resuming_from_the_best_checkpoint_continues_from_the_raw_weights(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.train_epoch(0)
    trainer._save_checkpoint(0, is_best=True)

    resumed = _trainer(tmp_path / "resumed", resume_from=str(tmp_path / "best_model.pt"))

    assert _same(_weights(trainer.model), _weights(resumed.model))
    assert _same(trainer.ema.shadow, resumed.ema.shadow)
