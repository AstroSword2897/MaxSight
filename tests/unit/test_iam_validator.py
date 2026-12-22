"""The IAM policy check the pre-SageMaker gate runs before any job."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ml.infra import iam_validator
from ml.infra.iam_validator import REQUIRED_STUBS, validate_all

ROLE = "sagemaker_execution_role.json"


def _write_stubs(root: Path, overrides: dict[str, dict] | None = None) -> Path:
    """Copy the committed stubs into ``root``, replacing any named in ``overrides``."""
    for path in iam_validator.IAM_DIR.glob("*.json"):
        (root / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    for name, payload in (overrides or {}).items():
        (root / name).write_text(json.dumps(payload), encoding="utf-8")
    return root


def _role(extra_statement: dict) -> dict:
    payload = json.loads((iam_validator.IAM_DIR / ROLE).read_text(encoding="utf-8"))
    payload["inline_permissions"]["Statement"].append(extra_statement)
    return payload


def _rules(violations) -> set[tuple[str, str]]:
    return {(v.file, v.rule) for v in violations}


def test_committed_stubs_pass():
    assert validate_all() == []


def test_every_required_stub_is_committed():
    for name in REQUIRED_STUBS:
        assert (iam_validator.IAM_DIR / name).is_file(), name


@pytest.mark.parametrize("action", ["*", ["*"], "s3:*", ["s3:GetObject", "s3:*"], "S3:*"])
def test_wildcard_actions_inside_a_nested_policy_are_refused(tmp_path, action):
    stub = _role({"Effect": "Allow", "Action": action, "Resource": "*"})
    found = validate_all(_write_stubs(tmp_path, {ROLE: stub}))
    assert (ROLE, "wildcard_action") in _rules(found)


def test_a_wildcard_in_a_deny_statement_is_allowed(tmp_path):
    stub = _role({"Effect": "Deny", "Action": "s3:*", "Resource": "arn:aws:s3:::other/*"})
    assert validate_all(_write_stubs(tmp_path, {ROLE: stub})) == []


def test_allow_with_not_action_is_refused(tmp_path):
    stub = _role({"Effect": "Allow", "NotAction": "iam:*", "Resource": "*"})
    assert (ROLE, "not_action_allow") in _rules(validate_all(_write_stubs(tmp_path, {ROLE: stub})))


@pytest.mark.parametrize("principal", ["*", {"AWS": "*"}, {"AWS": ["arn:aws:iam::1:root", "*"]}])
def test_public_principal_without_condition_is_refused(tmp_path, principal):
    policy = {"Statement": [{"Effect": "Allow", "Principal": principal, "Action": "s3:GetObject"}]}
    found = validate_all(_write_stubs(tmp_path, {"s3_bucket_policy.json": policy}))
    assert ("s3_bucket_policy.json", "public_principal") in _rules(found)


def test_files_beyond_the_required_ones_are_checked_too(tmp_path):
    extra = {"Statement": [{"Effect": "Allow", "Action": "*", "Resource": "*"}]}
    found = validate_all(_write_stubs(tmp_path, {"new_role.json": extra}))
    assert ("new_role.json", "wildcard_action") in _rules(found)


def test_the_training_role_must_be_able_to_pull_our_image_and_write_logs(tmp_path):
    payload = json.loads((iam_validator.IAM_DIR / ROLE).read_text(encoding="utf-8"))
    payload["inline_permissions"]["Statement"] = [
        s for s in payload["inline_permissions"]["Statement"] if not s["Sid"].startswith("Pull")
    ]
    found = validate_all(_write_stubs(tmp_path, {ROLE: payload}))
    missing = [v for v in found if v.rule == "missing_action"]
    assert missing and "ecr:BatchGetImage" in missing[0].detail


def test_missing_and_unreadable_stubs_are_reported(tmp_path):
    _write_stubs(tmp_path)
    (tmp_path / ROLE).unlink()
    (tmp_path / "s3_bucket_policy.json").write_text("{not json", encoding="utf-8")
    assert {(ROLE, "missing_file"), ("s3_bucket_policy.json", "invalid_json")} <= _rules(
        validate_all(tmp_path)
    )


def test_security_policy_reports_the_same_findings(tmp_path):
    from ml.infra.security_policy import validate_iam_stubs

    stub = _role({"Effect": "Allow", "Action": "s3:*", "Resource": "*"})
    report = validate_iam_stubs(_write_stubs(tmp_path, {ROLE: stub}))
    assert not report.valid
    assert f"wildcard_action:{ROLE}" in report.errors
