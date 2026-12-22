"""Validate IAM policies satisfy least-privilege production requirements.

Every JSON file in ``infra/iam`` is checked, including policies nested under keys
such as ``trust_policy`` and ``inline_permissions``. An Allow statement may not use
a wildcard action (``*`` or ``service:*``, alone or in a list) or ``NotAction``,
and may not name a public principal without a Condition. Deny statements may use
wildcards. The SageMaker execution role must also grant what a job on our own
image needs: pulling the image from ECR and writing its logs.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IAM_DIR = Path(__file__).resolve().parents[2] / "infra" / "iam"

REQUIRED_STUBS = (
    "sagemaker_execution_role.json",
    "s3_bucket_policy.json",
    "kms_training_volume_policy.json",
)

# Actions a SageMaker job on a custom ECR image cannot start or log without.
REQUIRED_ACTIONS = {
    "sagemaker_execution_role.json": frozenset(
        {
            "ecr:GetAuthorizationToken",
            "ecr:BatchCheckLayerAvailability",
            "ecr:GetDownloadUrlForLayer",
            "ecr:BatchGetImage",
            "logs:CreateLogGroup",
            "logs:CreateLogStream",
            "logs:DescribeLogStreams",
            "logs:PutLogEvents",
        }
    ),
}


@dataclass
class PolicyViolation:
    file: str
    rule: str
    detail: str


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _statements(node: Any) -> Iterator[dict[str, Any]]:
    """Yield every statement in ``node``, however deeply its policies are nested."""
    if isinstance(node, list):
        for item in node:
            yield from _statements(item)
    elif isinstance(node, dict):
        for key, value in node.items():
            if key == "Statement":
                yield from (s for s in _as_list(value) if isinstance(s, dict))
            else:
                yield from _statements(value)


def _is_wildcard(action: Any) -> bool:
    return isinstance(action, str) and (action == "*" or action.endswith(":*"))


def _is_public(principal: Any) -> bool:
    if principal == "*":
        return True
    if isinstance(principal, dict):
        return any("*" in _as_list(value) for value in principal.values())
    return False


def _check_statement(name: str, stmt: dict[str, Any]) -> list[PolicyViolation]:
    if stmt.get("Effect") != "Allow":
        return []
    violations: list[PolicyViolation] = []
    wildcards = [a for a in _as_list(stmt.get("Action", [])) if _is_wildcard(a)]
    if wildcards:
        violations.append(
            PolicyViolation(name, "wildcard_action", f"Allow with {wildcards} is not allowed")
        )
    if "NotAction" in stmt:
        violations.append(PolicyViolation(name, "not_action_allow", "Allow with NotAction"))
    if _is_public(stmt.get("Principal")) and not stmt.get("Condition"):
        violations.append(
            PolicyViolation(
                name, "public_principal", "Allow to a public principal needs a Condition"
            )
        )
    return violations


def _check_policy(name: str, payload: Any) -> list[PolicyViolation]:
    statements = list(_statements(payload))
    violations = [v for stmt in statements for v in _check_statement(name, stmt)]
    granted = {
        a for s in statements if s.get("Effect") == "Allow" for a in _as_list(s.get("Action", []))
    }
    missing = sorted(REQUIRED_ACTIONS.get(name, frozenset()) - granted)
    if missing:
        violations.append(PolicyViolation(name, "missing_action", f"must allow {missing}"))
    return violations


def policy_files(iam_dir: Path | None = None) -> list[str]:
    """The required stubs, then every other JSON policy in ``iam_dir``."""
    root = iam_dir or IAM_DIR
    extra = sorted(p.name for p in root.glob("*.json") if p.name not in REQUIRED_STUBS)
    return [*REQUIRED_STUBS, *extra]


def validate_all(iam_dir: Path | None = None) -> list[PolicyViolation]:
    """Return all policy violations found under iam_dir."""
    root = iam_dir or IAM_DIR
    violations: list[PolicyViolation] = []
    for name in policy_files(root):
        path = root / name
        if not path.exists():
            violations.append(PolicyViolation(name, "missing_file", f"{path} not found"))
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            violations.append(PolicyViolation(name, "invalid_json", str(exc)))
            continue
        violations.extend(_check_policy(name, payload))
    return violations
