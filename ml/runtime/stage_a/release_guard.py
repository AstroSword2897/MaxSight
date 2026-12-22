"""Blocks silent downgrades: a validly signed but older model may not replace a newer one.

The device remembers the highest release that loaded successfully. An older model loads only with a signed
``<artifact>.rollback.json`` that names its exact digest and the release it replaces, so it stops working
once a later release is accepted. ``device.minimum_release_number`` in the signing policy ships with the app
and still applies when the saved number is lost, for example after a reinstall. The bundled last-known-good
model is part of the app itself and is not checked here.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from ml.runtime.stage_a.signature_contract import (
    ROLLBACK_SUFFIX,
    SignatureError,
    SigningPolicy,
    check_artifact_signature,
    is_release_number,
    load_policy,
    read_signed_json,
    validate_rollback,
    verify_signature_bytes,
)

STATE_ENV = "MAXSIGHT_RELEASE_STATE"
DEFAULT_STATE_PATH = Path.home() / ".maxsight" / "release_state.json"


class ReleaseGuard:
    """Remembers the highest accepted release in a small state file."""

    def __init__(self, state_path: Path | str | None = None, *, policy: SigningPolicy | None = None) -> None:
        self._state_path = Path(state_path or os.environ.get(STATE_ENV) or DEFAULT_STATE_PATH)
        self._policy = policy or load_policy()

    def highest_accepted(self) -> int:
        """The highest release accepted so far; 0 when nothing is saved. Raises when the state is damaged."""
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return 0
        except (OSError, ValueError) as exc:
            raise SignatureError(f"release state is unreadable: {exc}") from exc
        highest = raw.get("highest_release") if isinstance(raw, dict) else None
        if not is_release_number(highest):
            raise SignatureError("release state is damaged: only the bundled model may load")
        return highest

    def check(self, artifact: Path) -> int | None:
        """Return the model's release number, or raise SignatureError when it may not load.

        None means an unsigned development exception, which has no release.
        """
        instance = check_artifact_signature(artifact, policy=self._policy)
        if instance is None:
            return None
        release: int = instance["release_number"]
        minimum = self._policy.minimum_release_number
        if release < minimum:
            raise SignatureError(f"release {release} is below this app's minimum {minimum}")
        highest = self.highest_accepted()
        if release < highest:
            self._check_rollback(artifact, instance, highest)
        return release

    def record(self, release: int | None) -> None:
        """Save a release that has loaded successfully. The saved number never goes down."""
        if release is None or release <= self.highest_accepted():
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self._state_path.parent, prefix=".release.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"highest_release": release}, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self._state_path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def _check_rollback(self, artifact: Path, instance: dict[str, Any], highest: int) -> None:
        path = Path(str(artifact) + ROLLBACK_SUFFIX)
        if not path.is_file():
            raise SignatureError(
                f"release {instance['release_number']} is older than accepted release {highest}"
            )
        rollback = read_signed_json(path, validate_rollback)
        verify_signature_bytes(rollback, self._policy)
        if rollback["artifact_sha256"] != instance["artifact_sha256"]:
            raise SignatureError("rollback authorization names another model")
        if rollback["replaces_release"] != highest:
            raise SignatureError(
                f"rollback authorization replaces release {rollback['replaces_release']}, not {highest}"
            )
