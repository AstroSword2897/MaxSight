"""Run tracking: per-epoch metrics reach RunTracker, and MLflow when ``logging.mlflow`` is true."""

from __future__ import annotations

import builtins
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from ml.infra.experiment_tracker import RunTracker
from ml.infra.mlflow_sink import (
    MAX_UPLOAD_BYTES,
    MlflowSink,
    flatten_params,
    sink_from_config,
)
from ml.training.run_config import ConfigValidationError, ResolvedTrainingConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "ml/training/configs"


def _resolved(**overrides: Any) -> ResolvedTrainingConfig:
    cli = {"run_id": "run-1", "experiment": "exp-1", **overrides}
    return ResolvedTrainingConfig.from_sources(CONFIG_DIR / "t0_baseline.yaml", cli_overrides=cli)


def _client_and_run(tracking_uri: str, experiment: str = "exp-1") -> tuple[Any, Any]:
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(experiment)
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    return client, runs[0]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("RANK", raising=False)


@pytest.fixture()
def sink(tmp_path: Path) -> MlflowSink:
    pytest.importorskip("mlflow")
    built = sink_from_config(_resolved(), default_dir=tmp_path / "store")
    assert built is not None
    return built


# ── Config ────────────────────────────────────────────────────────────────────


def test_every_tier_config_enables_mlflow() -> None:
    import yaml

    configs = [p for p in CONFIG_DIR.glob("t*.yaml") if "logging" in yaml.safe_load(p.read_text())]
    assert configs
    for path in configs:
        assert yaml.safe_load(path.read_text())["logging"]["mlflow"] is True, path.name


def test_removed_tensorboard_key_is_rejected() -> None:
    with pytest.raises(ConfigValidationError, match="tensorboard"):
        _resolved(**{"logging.tensorboard": True})


# ── Sink selection ────────────────────────────────────────────────────────────


def test_sink_is_none_when_disabled(tmp_path: Path) -> None:
    assert sink_from_config(_resolved(**{"logging.mlflow": False}), default_dir=tmp_path) is None


def test_sink_is_none_on_non_zero_rank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RANK", "1")
    assert sink_from_config(_resolved(), default_dir=tmp_path) is None


def test_env_tracking_uri_wins_over_local_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking.invalid")
    built = sink_from_config(_resolved(), default_dir=tmp_path)
    assert built is not None
    assert built.tracking_uri == "http://tracking.invalid"
    assert built.artifact_location is None


def test_building_a_sink_creates_no_files(tmp_path: Path) -> None:
    assert sink_from_config(_resolved(), default_dir=tmp_path / "store") is not None
    assert not (tmp_path / "store").exists()


def test_flatten_params_uses_dotted_keys() -> None:
    assert flatten_params({"a": {"b": 1, "c": {"d": None}}, "e": [1, 2]}) == {
        "a.b": 1,
        "a.c.d": None,
        "e": [1, 2],
    }


# ── RunTracker + MLflow ───────────────────────────────────────────────────────


def test_run_is_recorded_in_mlflow(tmp_path: Path, sink: MlflowSink) -> None:
    report = tmp_path / "resolved_config.json"
    report.write_text("{}")
    with RunTracker(run_id="run-1", experiment="exp-1", runs_dir=tmp_path, mlflow=sink) as run:
        run.log_params({"training.learning_rate": 0.001})
        run.set_tag("config_hash", "abc")
        run.log_metric("val_map", 0.2, step=1)
        run.log_metric("val_map", 0.4, step=2)
        run.log_artefact(report, tag="resolved_config")

    client, recorded = _client_and_run(sink.tracking_uri)
    assert recorded.info.status == "FINISHED"
    assert recorded.info.run_name == "run-1"
    assert recorded.data.params["training.learning_rate"] == "0.001"
    assert recorded.data.tags["config_hash"] == "abc"
    history = client.get_metric_history(recorded.info.run_id, "val_map")
    assert [(m.step, m.value) for m in history] == [(1, 0.2), (2, 0.4)]
    assert [a.path for a in client.list_artifacts(recorded.info.run_id)] == [report.name]


def test_more_params_than_one_mlflow_batch(tmp_path: Path, sink: MlflowSink) -> None:
    params = {f"p{i}": i for i in range(250)}
    with RunTracker(run_id="run-1", experiment="exp-1", runs_dir=tmp_path, mlflow=sink) as run:
        run.log_params(params)
    _, recorded = _client_and_run(sink.tracking_uri)
    assert len(recorded.data.params) == len(params)


def test_failed_run_is_marked_failed(tmp_path: Path, sink: MlflowSink) -> None:
    with (
        pytest.raises(ValueError),
        RunTracker(run_id="run-1", experiment="exp-1", runs_dir=tmp_path, mlflow=sink),
    ):
        raise ValueError("training exploded")
    _, recorded = _client_and_run(sink.tracking_uri)
    assert recorded.info.status == "FAILED"


def test_failed_local_save_still_closes_the_mlflow_run(tmp_path: Path, sink: MlflowSink) -> None:
    def disk_full() -> None:
        raise OSError("No space left on device")

    with (
        pytest.raises(OSError, match="No space left"),
        RunTracker(run_id="run-1", experiment="exp-1", runs_dir=tmp_path, mlflow=sink) as run,
    ):
        run._save = disk_full  # type: ignore[method-assign]
    _, recorded = _client_and_run(sink.tracking_uri)
    assert recorded.info.status == "FINISHED"


def test_other_ranks_do_not_overwrite_the_run_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with RunTracker(run_id="run-1", experiment="exp-1", runs_dir=tmp_path) as run:
        run.log_metric("val_map", 0.4, step=1)
    monkeypatch.setenv("RANK", "1")
    with RunTracker(run_id="run-1", experiment="exp-1", runs_dir=tmp_path):
        pass
    record = json.loads((tmp_path / "exp-1" / "run-1" / "run.json").read_text())
    assert len(record["metrics"]) == 1


def test_large_checkpoint_is_referenced_not_copied(
    tmp_path: Path, sink: MlflowSink, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ml.infra.mlflow_sink.MAX_UPLOAD_BYTES", 8)
    assert MAX_UPLOAD_BYTES > 8
    ckpt = tmp_path / "best_model.pt"
    ckpt.write_bytes(b"more than eight bytes")
    with RunTracker(run_id="run-1", experiment="exp-1", runs_dir=tmp_path, mlflow=sink) as run:
        run.log_artefact(ckpt, tag="best_checkpoint")
    client, recorded = _client_and_run(sink.tracking_uri)
    assert client.list_artifacts(recorded.info.run_id) == []
    assert recorded.data.tags["artefact.best_checkpoint"] == str(ckpt)


def test_missing_mlflow_fails_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_import = builtins.__import__

    def no_mlflow(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] == "mlflow":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    unavailable = MlflowSink(experiment="e", run_name="r", tracking_uri="sqlite:///unused.db")
    monkeypatch.setattr(builtins, "__import__", no_mlflow)
    with (
        pytest.raises(RuntimeError, match="logging.mlflow"),
        RunTracker(run_id="run-1", experiment="exp-1", runs_dir=tmp_path, mlflow=unavailable),
    ):
        pytest.fail("body must not run")


def test_tracking_outage_mid_run_does_not_stop_training(
    tmp_path: Path, sink: MlflowSink, caplog: pytest.LogCaptureFixture
) -> None:
    class _DownClient:
        def __getattr__(self, name: str) -> Any:
            def fail(*args: Any, **kwargs: Any) -> None:
                raise ConnectionError("tracking server down")

            return fail

    with RunTracker(run_id="run-1", experiment="exp-1", runs_dir=tmp_path, mlflow=sink) as run:
        sink._client = _DownClient()
        run.log_metric("train_loss", 0.5, step=1)
        run.log_metric("train_loss", 0.4, step=2)

    record = json.loads((tmp_path / "exp-1" / "run-1" / "run.json").read_text())
    assert record["status"] == "completed"
    assert [m["value"] for m in record["metrics"]] == [0.5, 0.4]
    assert "tracking server down" in caplog.text


# ── Training loop and runner ──────────────────────────────────────────────────


def test_train_loop_reports_every_epoch(tiny_train_loop: Callable[..., Any]) -> None:
    seen: list[tuple[int, dict[str, float]]] = []
    tiny_train_loop(on_epoch_end=lambda epoch, metrics: seen.append((epoch, metrics))).train()
    assert [epoch for epoch, _ in seen] == [1, 2]
    assert {"train_loss", "learning_rate", "skipped_batches"} <= set(seen[0][1])


def test_validation_metrics_reported_even_when_early_stopping(
    tiny_train_loop: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, float]] = []
    loop = tiny_train_loop(on_epoch_end=lambda _epoch, metrics: seen.append(metrics))
    loop.val_loader = loop.train_loader
    monkeypatch.setattr(loop, "validate", lambda *a, **k: {"loss": 0.7, "map": 0.3, "map_50": 0.5})
    monkeypatch.setattr(loop, "_check_early_stopping", lambda *a, **k: True)
    loop.train()
    assert len(seen) == 1
    assert seen[0]["val_loss"] == 0.7
    assert seen[0]["val_map"] == 0.3
    assert seen[0]["val_map_50"] == 0.5


def test_run_training_records_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sink: MlflowSink
) -> None:
    """Shared runner path: epoch metrics reach the tracker, so best_metric is a number, not None."""
    torch = pytest.importorskip("torch")
    from ml.training import runner

    ckpt_dir = tmp_path / "ckpt"

    class _Trainer:
        def __init__(self, **kwargs: Any) -> None:
            self.on_epoch_end = kwargs["on_epoch_end"]

        def train(self) -> dict[str, Any]:
            self.on_epoch_end(1, {"train_loss": 0.9, "val_loss": 0.8, "val_map": 0.1})
            self.on_epoch_end(2, {"train_loss": 0.6, "val_loss": 0.5, "val_map": 0.4})
            best = ckpt_dir / "best_model.pt"
            torch.save({"epoch": 2}, best)
            return {"best_model_path": str(best), "best_val_loss": 0.5}

    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.zeros(2, 1)))
    monkeypatch.setattr(runner, "ProductionTrainLoop", _Trainer)
    monkeypatch.setattr(
        runner, "create_data_loaders_for_resolved", lambda *a, **k: (loader, loader, None)
    )
    monkeypatch.setattr(runner, "create_model", lambda **k: torch.nn.Linear(1, 1))
    resolved = _resolved(**{"checkpoint.save_dir": str(ckpt_dir), "device": "cpu"})

    with RunTracker(run_id="run-1", experiment="exp-1", runs_dir=tmp_path, mlflow=sink) as run:
        runner.run_training(resolved, tracker=run)

    assert run.best_metric("val_map", mode="max") == 0.4
    assert run.best_metric("val_loss", mode="min") == 0.5
    client, recorded = _client_and_run(sink.tracking_uri)
    assert recorded.data.metrics["val_map"] == 0.4
    assert recorded.data.params["seed"] == str(resolved.seed)
    assert recorded.data.tags["config_hash"] == resolved.provenance.config_hash
    assert recorded.data.tags["dataset_version"] == str(resolved.dataset.dataset_version)
    assert recorded.data.tags["git_commit"] == str(resolved.provenance.git_commit)
    assert not any(key.startswith("provenance.") for key in recorded.data.params)
    assert "resolved_config.json" in [a.path for a in client.list_artifacts(recorded.info.run_id)]
