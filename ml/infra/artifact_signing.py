"""Artifact signing: fail-closed unless the certification manifest is all-pass.

Writes ``<artifact>.sig.json``, an instance of docs/contracts/schemas/artifact_signature.json, signed with
the Ed25519 private key named by configs/security/artifact_signing.yaml (build.private_key_env). Devices
verify it with public keys only (ml/runtime/stage_a/signature_contract.py).

Removed on purpose: the HMAC mode (a verifying device could also sign, and the committed keys were public),
the random-key fallback (it signed with a key nobody had), and KMS ECDSA (devices cannot verify it).
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from ml.runtime.stage_a.signature_contract import (
    ALGORITHM,
    INSTANCE_SUFFIX,
    ROLLBACK_SCHEMA_VERSION,
    ROLLBACK_SUFFIX,
    SCHEMA_VERSION,
    SigningPolicy,
    canonical_payload,
    certification_errors,
    file_sha256,
    is_release_number,
    key_id,
    load_policy,
    validate_instance,
    validate_rollback,
)


class ManifestNotAllPassedError(RuntimeError):
    """Raised when signing is attempted without an all-pass certification manifest."""


class SigningKeyError(RuntimeError):
    """The build private key is missing or is not an Ed25519 key."""


def _require_all_passed(manifest: dict[str, Any], artifact_sha256: str) -> None:
    if not isinstance(manifest, dict):
        raise ManifestNotAllPassedError("manifest must be a dict")
    if manifest.get("all_passed") is not True:
        raise ManifestNotAllPassedError(
            "refuse to sign: certification manifest all_passed is not True "
            f"(got {manifest.get('all_passed')!r})"
        )
    errors = certification_errors(manifest, artifact_sha256)
    if errors:
        raise ManifestNotAllPassedError(f"refuse to sign: {errors}")


def _load_private_key(private_key_path: Path | str | None, policy: SigningPolicy) -> Ed25519PrivateKey:
    location = private_key_path or os.environ.get(policy.private_key_env, "")
    if not location or not Path(location).is_file():
        raise SigningKeyError(
            f"no signing key: pass private_key_path or set {policy.private_key_env} to a PKCS#8 PEM file"
        )
    key = serialization.load_pem_private_key(Path(location).read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise SigningKeyError(f"signing key at {location} is not an Ed25519 private key")
    return key


def _write_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _signed(body: dict[str, Any], private_key: Ed25519PrivateKey) -> dict[str, Any]:
    """Add the key id, time and signature to a manifest body."""
    unsigned = {
        **body,
        "algorithm": ALGORITHM,
        "key_id": key_id(private_key.public_key()),
        "signed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    signature = base64.b64encode(private_key.sign(canonical_payload(unsigned))).decode("ascii")
    return {**unsigned, "signature": signature}


def sign_rollback(
    artifact_path: Path | str,
    *,
    artifact_sha256: str,
    replaces_release: int,
    reason: str,
    private_key_path: Path | str | None = None,
    policy: SigningPolicy | None = None,
) -> Path:
    """Authorize one exact older model to replace ``replaces_release``; write ``<artifact>.rollback.json``.

    The digest is passed in rather than read from the file, so the operator states which model they mean.
    """
    policy = policy or load_policy()
    body = {
        "schema_version": ROLLBACK_SCHEMA_VERSION,
        "artifact_sha256": artifact_sha256,
        "replaces_release": replaces_release,
        "reason": reason,
    }
    instance = _signed(body, _load_private_key(private_key_path, policy))
    errors = validate_rollback(instance)
    if errors:
        raise ValueError(f"refuse to write a rollback that breaks the contract: {errors}")
    path = Path(str(artifact_path) + ROLLBACK_SUFFIX)
    _write_atomic(path, json.dumps(instance, indent=2, sort_keys=True) + "\n")
    return path


def sign_artifact(
    artifact_path: Path | str,
    manifest: dict[str, Any],
    *,
    release_number: int,
    output_dir: Path | str | None = None,
    private_key_path: Path | str | None = None,
    policy: SigningPolicy | None = None,
) -> Path:
    """Sign an all-pass artifact; return the path of ``<artifact>.sig.json``.

    The instance belongs next to the artifact (devices look there); ``output_dir`` is for staging only.
    ``release_number`` must be higher than every release before it: devices refuse an older one.
    """
    if not is_release_number(release_number):
        raise ValueError(f"release_number must be a whole number of at least 1, got {release_number!r}")
    if os.environ.get("MAXSIGHT_SIGNING_MODE", "local").strip().lower() == "kms":
        raise RuntimeError("kms signing mode is not supported: devices verify Ed25519 instances only")
    policy = policy or load_policy()
    artifact = Path(artifact_path)
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    digest = file_sha256(artifact)
    _require_all_passed(manifest, digest)
    body = {
        "schema_version": SCHEMA_VERSION,
        "artifact_name": artifact.name,
        "artifact_sha256": digest,
        "release_number": release_number,
        "certification": manifest,
    }
    instance = _signed(body, _load_private_key(private_key_path, policy))
    errors = validate_instance(instance)
    if errors:
        raise ValueError(f"refuse to write a signature instance that breaks the contract: {errors}")

    out = Path(output_dir) if output_dir else artifact.parent
    out.mkdir(parents=True, exist_ok=True)
    instance_path = out / f"{artifact.name}{INSTANCE_SUFFIX}"
    _write_atomic(instance_path, json.dumps(instance, indent=2, sort_keys=True) + "\n")
    return instance_path
