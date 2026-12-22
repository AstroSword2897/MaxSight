"""Release rules on top of the signature: certified digest, revoked keys, no silent downgrade, signed rollback."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

jsonschema = pytest.importorskip("jsonschema")
serialization = pytest.importorskip("cryptography.hazmat.primitives.serialization")
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402
from ml.infra.artifact_signing import (  # noqa: E402
    ManifestNotAllPassedError,
    sign_artifact,
    sign_rollback,
)
from ml.runtime.stage_a.model_handle import ResolutionState, resolve_model_handle  # noqa: E402
from ml.runtime.stage_a.release_guard import ReleaseGuard  # noqa: E402
from ml.runtime.stage_a.signature_contract import (  # noqa: E402
    SignatureError,
    check_artifact_signature,
    key_id,
    load_policy,
    validate_instance,
    verify_artifact_signature,
)
from ml.runtime.stage_a.types import HazardResult  # noqa: E402

SCHEMAS = Path(__file__).resolve().parents[1] / "docs" / "contracts" / "schemas"


def _certification(digest: str) -> dict:
    cell = {"condition_mode": "none", "platform": "torch_ref", "status": "passed", "metrics": {}, "gates_failed": []}
    return {"schema_version": "1.0.0", "artifact_hash": digest, "all_passed": True, "cells": [cell]}


def _probe(frame, artifact_path) -> HazardResult:
    return HazardResult(
        event_type="none", urgency=0, direction="unknown", distance_zone="far", confidence=0.5, uncertainty=0.5,
        latency_ms=1.0, model_version="probe", model_hash="", condition_mode="none", timestamp_source=0.0,
        timestamp_emit=0.0,
    )


class Bench:
    """One signing key trusted by one device."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.private = Ed25519PrivateKey.generate()
        self.key_file = root / "signing.pem"
        self.key_file.write_bytes(self.private.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        keys_dir = root / "keys"
        keys_dir.mkdir()
        (keys_dir / "current.ed25519.pub").write_bytes(self.private.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo))
        self.policy = replace(load_policy(), public_keys_dir=keys_dir, unsigned_allowed=())
        self.state_path = root / "state" / "release.json"

    def model(self, release: int, name: str | None = None) -> Path:
        path = self.root / (name or f"model-{release}.pt")
        path.write_bytes(f"weights-{release}".encode())
        sign_artifact(path, _certification(self.digest(path)), release_number=release,
                      private_key_path=self.key_file, policy=self.policy)
        return path

    def rollback(self, model: Path, replaces: int, digest: str | None = None) -> Path:
        return sign_rollback(model, artifact_sha256=digest or self.digest(model), replaces_release=replaces,
                             reason="regression in release", private_key_path=self.key_file, policy=self.policy)

    @staticmethod
    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def guard(self, **policy_changes) -> ReleaseGuard:
        """A new guard each time, as after an app restart."""
        return ReleaseGuard(self.state_path, policy=replace(self.policy, **policy_changes))

    def resolve(self, active: Path, lkg: Path | None = None, probe=_probe, **policy_changes) -> ResolutionState:
        policy = replace(self.policy, **policy_changes)
        return resolve_model_handle(
            active_path=active, lkg_path=lkg or self.root / "none", smoke_probe=probe,
            verify_signature=lambda p: verify_artifact_signature(p, policy=policy),
            release_guard=self.guard(**policy_changes),
        ).state


@pytest.fixture
def bench(tmp_path: Path) -> Bench:
    return Bench(tmp_path)


# --- the certification belongs to this model ------------------------------------------------------

def test_signing_refuses_results_from_another_model(bench):
    path = bench.root / "m.pt"
    path.write_bytes(b"weights")
    with pytest.raises(ManifestNotAllPassedError, match="another artifact"):
        sign_artifact(path, _certification("0" * 64), release_number=1, private_key_path=bench.key_file,
                      policy=bench.policy)


def test_signing_refuses_a_certification_without_results(bench):
    path = bench.root / "m.pt"
    path.write_bytes(b"weights")
    empty = {**_certification(bench.digest(path)), "cells": []}
    with pytest.raises(ManifestNotAllPassedError, match="no results"):
        sign_artifact(path, empty, release_number=1, private_key_path=bench.key_file, policy=bench.policy)


@pytest.mark.parametrize("release", [0, -1, 1.5, True, "2", None])
def test_signing_refuses_an_invalid_release_number(bench, release):
    path = bench.root / "m.pt"
    path.write_bytes(b"weights")
    with pytest.raises(ValueError, match="release_number"):
        sign_artifact(path, _certification(bench.digest(path)), release_number=release,
                      private_key_path=bench.key_file, policy=bench.policy)


@pytest.mark.parametrize("change", [
    lambda d: d["certification"].update(artifact_hash="0" * 64),
    lambda d: d["certification"].update(cells=[]),
    lambda d: d["certification"].pop("cells"),
    lambda d: d["certification"]["cells"][0].update(status="failed"),
    lambda d: d.update(release_number=0),
    lambda d: d.update(release_number=True),
    lambda d: d.pop("release_number"),
    lambda d: d.update(schema_version="1.0.0"),
], ids=["other_model", "empty", "no_cells", "failed_cell", "zero", "bool", "no_release", "old_schema"])
def test_device_refuses_a_broken_manifest_even_with_a_valid_signature(bench, change):
    """The key holder signed it, so only the contract can refuse it."""
    import base64

    from ml.runtime.stage_a.signature_contract import canonical_payload

    model = bench.model(1)
    sig = Path(f"{model}.sig.json")
    instance = json.loads(sig.read_text())
    change(instance)
    instance["signature"] = base64.b64encode(bench.private.sign(canonical_payload(instance))).decode()
    sig.write_text(json.dumps(instance))

    assert validate_instance(instance) != []
    with pytest.raises(SignatureError):
        check_artifact_signature(model, policy=bench.policy)


# --- revoked keys ---------------------------------------------------------------------------------

def test_revoked_key_is_refused_while_its_public_key_is_still_shipped(bench):
    model = bench.model(1)
    revoked = replace(bench.policy, revoked_key_ids=(key_id(bench.private.public_key()),))

    check_artifact_signature(model, policy=bench.policy)
    with pytest.raises(SignatureError, match="revoked"):
        check_artifact_signature(model, policy=revoked)


# --- no silent downgrade --------------------------------------------------------------------------

def test_newer_release_loads_and_older_one_is_then_refused_after_restart(bench):
    old, new = bench.model(1), bench.model(2)

    assert bench.resolve(old) is ResolutionState.ACTIVE
    assert bench.resolve(new) is ResolutionState.ACTIVE
    assert bench.resolve(new) is ResolutionState.ACTIVE
    assert bench.resolve(old) is ResolutionState.REFUSED


def test_model_that_fails_its_self_check_does_not_raise_the_release(bench):
    def broken(frame, path):
        raise RuntimeError("does not run")

    old, new = bench.model(1), bench.model(2)

    assert bench.resolve(new, probe=broken) is ResolutionState.REFUSED
    assert bench.resolve(old) is ResolutionState.ACTIVE


def test_after_reinstall_the_app_minimum_still_blocks_old_models(bench):
    old = bench.model(3)

    assert not bench.state_path.exists()
    assert bench.resolve(old, minimum_release_number=4) is ResolutionState.REFUSED
    assert bench.resolve(old, minimum_release_number=3) is ResolutionState.ACTIVE


@pytest.mark.parametrize("content", ["{not json", "[]", "{}", '{"highest_release": "9"}', '{"highest_release": -1}'])
def test_damaged_state_allows_only_the_bundled_model(bench, content):
    active, lkg = bench.model(9), bench.model(1, "lkg.pt")
    bench.state_path.parent.mkdir()
    bench.state_path.write_text(content)

    assert bench.resolve(active) is ResolutionState.REFUSED
    assert bench.resolve(active, lkg=lkg) is ResolutionState.LAST_KNOWN_GOOD
    assert bench.state_path.read_text() == content, "the damaged file is evidence; it is not overwritten"


def test_bundled_model_may_be_older_and_does_not_lower_the_release(bench):
    new, old, lkg = bench.model(5), bench.model(4), bench.model(1, "lkg.pt")
    bench.resolve(new)

    assert bench.resolve(old, lkg=lkg) is ResolutionState.LAST_KNOWN_GOOD
    assert bench.resolve(old) is ResolutionState.REFUSED


def test_default_resolution_uses_a_release_guard(bench, monkeypatch):
    """Without injected hooks the device must still block a downgrade."""
    monkeypatch.setenv("MAXSIGHT_RELEASE_STATE", str(bench.state_path))
    monkeypatch.setattr("ml.runtime.stage_a.signature_contract.load_policy", lambda path=None: bench.policy)
    monkeypatch.setattr("ml.runtime.stage_a.release_guard.load_policy", lambda path=None: bench.policy)
    old, new = bench.model(1), bench.model(2)

    states = [resolve_model_handle(active_path=m, lkg_path=bench.root / "none", smoke_probe=_probe).state
              for m in (new, old)]

    assert states == [ResolutionState.ACTIVE, ResolutionState.REFUSED]


# --- signed rollback ------------------------------------------------------------------------------

def test_signed_rollback_loads_the_named_model_and_survives_restart(bench):
    old, new = bench.model(1), bench.model(2)
    bench.resolve(new)
    bench.rollback(old, replaces=2)

    assert bench.resolve(old) is ResolutionState.ACTIVE
    assert bench.resolve(old) is ResolutionState.ACTIVE


def test_rollback_cannot_be_reused_after_a_later_release(bench):
    old, bad, fixed = bench.model(1), bench.model(2), bench.model(3)
    bench.resolve(bad)
    bench.rollback(old, replaces=2)
    bench.resolve(old)

    assert bench.resolve(fixed) is ResolutionState.ACTIVE
    assert bench.resolve(old) is ResolutionState.REFUSED


def test_rollback_naming_another_model_is_refused(bench):
    old, new = bench.model(1), bench.model(2)
    bench.resolve(new)
    bench.rollback(old, replaces=2, digest="0" * 64)

    assert bench.resolve(old) is ResolutionState.REFUSED


def test_edited_rollback_is_refused(bench):
    old, new = bench.model(1), bench.model(3)
    bench.resolve(new)
    path = bench.rollback(old, replaces=2)
    path.write_text(json.dumps({**json.loads(path.read_text()), "replaces_release": 3}))

    assert bench.resolve(old) is ResolutionState.REFUSED


def test_rollback_from_an_unknown_or_revoked_key_is_refused(bench, tmp_path):
    old, new = bench.model(1), bench.model(2)
    bench.resolve(new)
    other = tmp_path / "other"
    other.mkdir()
    sign_rollback(old, artifact_sha256=bench.digest(old), replaces_release=2, reason="x",
                  private_key_path=Bench(other).key_file, policy=bench.policy)
    assert bench.resolve(old) is ResolutionState.REFUSED

    bench.rollback(old, replaces=2)
    revoked = (key_id(bench.private.public_key()),)
    with pytest.raises(SignatureError):
        bench.guard(revoked_key_ids=revoked).check(old)


def test_rollback_below_the_app_minimum_is_refused(bench):
    old, new = bench.model(1), bench.model(5)
    bench.resolve(new)
    bench.rollback(old, replaces=5)

    assert bench.resolve(old, minimum_release_number=2) is ResolutionState.REFUSED


def test_rollback_file_matches_its_schema(bench):
    schema = json.loads((SCHEMAS / "artifact_rollback.json").read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    instance = json.loads(bench.rollback(bench.model(1), replaces=2).read_text())

    jsonschema.Draft202012Validator(schema).validate(instance)
