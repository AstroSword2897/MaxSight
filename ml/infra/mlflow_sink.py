"""MLflow destination for RunTracker.

``RunTracker`` always writes ``runs/<experiment>/<run_id>/run.json``. When ``logging.mlflow`` is true
it also forwards the run here, so runs can be compared in the MLflow UI.

Failure policy: a run that cannot be opened stops training before it starts. Once the run is open, a
tracking failure is logged and training continues, because run.json still holds the full record.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TRACKING_URI_ENV = "MLFLOW_TRACKING_URI"
TELEMETRY_OPT_OUT_ENV = "MLFLOW_DISABLE_TELEMETRY"
# MLflow rejects a log_batch call with more than 100 params.
MAX_PARAMS_PER_BATCH = 100
# Larger files (checkpoints) are recorded by path instead of being copied into the artifact store.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def flatten_params(nested: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested mappings to dotted keys: ``{"a": {"b": 1}}`` becomes ``{"a.b": 1}``."""
    flat: dict[str, Any] = {}
    for key, value in nested.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten_params(value, f"{dotted}."))
        else:
            flat[dotted] = value
    return flat


@dataclass
class MlflowSink:
    """One MLflow run, written through a private client (no global MLflow state)."""

    experiment: str
    run_name: str
    tracking_uri: str
    artifact_location: str | None = None
    _client: Any = field(default=None, init=False, repr=False)
    _run_id: str = field(default="", init=False, repr=False)

    def start(self) -> None:
        """Open the run. Raises RuntimeError when MLflow is missing or the store is unreachable."""
        # MLflow sends usage telemetry unless told not to; an explicit user setting is kept.
        os.environ.setdefault(TELEMETRY_OPT_OUT_ENV, "true")
        try:
            from mlflow.tracking import MlflowClient
        except ImportError as exc:
            raise RuntimeError(
                "logging.mlflow is true but MLflow is not installed in this Python environment. "
                "Run `pip install -r requirements.txt`, or set logging.mlflow: false in the config."
            ) from exc
        try:
            self._client = MlflowClient(tracking_uri=self.tracking_uri)
            run = self._client.create_run(self._experiment_id(), run_name=self.run_name)
        except Exception as exc:
            raise RuntimeError(
                f"logging.mlflow is true but no MLflow run could be opened: {exc}"
            ) from exc
        self._run_id = run.info.run_id
        logger.info("mlflow_run_started experiment=%s run_id=%s", self.experiment, self._run_id)

    def log_params(self, params: Mapping[str, Any]) -> None:
        from mlflow.entities import Param

        entries = [Param(key, str(value)) for key, value in params.items()]
        for start in range(0, len(entries), MAX_PARAMS_PER_BATCH):
            batch = entries[start : start + MAX_PARAMS_PER_BATCH]
            self._attempt(
                "log_params", lambda batch=batch: self._client.log_batch(self._run_id, params=batch)
            )

    def log_metric(self, name: str, value: float, step: int | None) -> None:
        self._attempt(
            "log_metric",
            lambda: self._client.log_metric(self._run_id, name, float(value), step=step or 0),
        )

    def set_tag(self, key: str, value: str) -> None:
        self._attempt("set_tag", lambda: self._client.set_tag(self._run_id, key, value))

    def log_artefact(self, path: Path, tag: str = "") -> None:
        """Record where the file is, and copy it into the store when it is small."""
        self.set_tag(f"artefact.{tag or path.name}", str(path))
        if path.is_file() and path.stat().st_size <= MAX_UPLOAD_BYTES:
            self._attempt(
                "log_artefact", lambda: self._client.log_artifact(self._run_id, str(path))
            )

    def end(self, *, failed: bool) -> None:
        status = "FAILED" if failed else "FINISHED"
        self._attempt("end", lambda: self._client.set_terminated(self._run_id, status=status))

    def _experiment_id(self) -> str:
        existing = self._client.get_experiment_by_name(self.experiment)
        if existing is not None:
            return existing.experiment_id
        return self._client.create_experiment(
            self.experiment, artifact_location=self.artifact_location
        )

    def _attempt(self, operation: str, call: Callable[[], Any]) -> None:
        try:
            call()
        except Exception as exc:
            logger.warning("mlflow_write_failed operation=%s error=%s", operation, exc)


def sink_from_config(resolved: Any, *, default_dir: Path) -> MlflowSink | None:
    """Build the sink for a ``ResolvedTrainingConfig``, or None when MLflow is off.

    ``MLFLOW_TRACKING_URI`` selects the store. Without it, runs go to a SQLite file and artifact
    folder under ``default_dir``. The URI is not part of the config because it can hold credentials
    and the config is copied into checkpoints. Only rank 0 reports in distributed training.
    """
    if not resolved.logging_.mlflow or int(os.environ.get("RANK", "0")) != 0:
        return None
    remote_uri = os.environ.get(TRACKING_URI_ENV)
    if remote_uri:
        return MlflowSink(resolved.experiment, resolved.run_id, remote_uri)
    store = default_dir.resolve()
    return MlflowSink(
        resolved.experiment,
        resolved.run_id,
        f"sqlite:///{store / 'mlflow.db'}",
        artifact_location=(store / "mlartifacts").as_uri(),
    )
