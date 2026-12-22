"""Security policy validation for data pipeline and IAM stubs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml.infra.iam_validator import IAM_DIR, REQUIRED_STUBS, policy_files, validate_all


@dataclass
class SecurityPolicyReport:
    """Outcome of security policy checks."""

    valid: bool
    errors: list[str]
    checked_files: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": self.errors,
            "checked_files": self.checked_files,
        }


REQUIRED_IAM_FILES = REQUIRED_STUBS


def validate_iam_stubs(infra_dir: Path | None = None) -> SecurityPolicyReport:
    """Check every IAM policy with the rules in ``ml.infra.iam_validator``."""
    root = infra_dir or IAM_DIR
    errors = [f"{v.rule}:{v.file}" for v in validate_all(root)]
    return SecurityPolicyReport(
        valid=not errors, errors=errors, checked_files=len(policy_files(root))
    )


def validate_s3_path_safe(uri: str) -> None:
    """Reject path traversal or non-s3 schemes for pipeline inputs."""
    if ".." in uri:
        raise ValueError("path traversal not allowed")
    if uri.startswith("s3://"):
        return
    if Path(uri).is_absolute() or uri.startswith("./") or "/" in uri:
        return
    raise ValueError(f"unsupported uri scheme: {uri}")
