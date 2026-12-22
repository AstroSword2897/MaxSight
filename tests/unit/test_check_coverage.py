"""The coverage rules CI enforces: the floor never falls, changed lines and safety-critical files are covered."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from scripts.infra import check_coverage as cc


def _report(
    tmp_path: Path, files: dict[str, tuple[list[int], list[int]]], total: float = 60.0
) -> Path:
    body = {
        "totals": {"percent_covered": total},
        "files": {
            name: {
                "executed_lines": executed,
                "missing_lines": missing,
                "summary": {
                    "percent_covered": 100.0 * len(executed) / max(1, len(executed) + len(missing))
                },
            }
            for name, (executed, missing) in files.items()
        },
    }
    path = tmp_path / "coverage.json"
    path.write_text(json.dumps(body))
    return path


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "ml").mkdir(parents=True)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "test")
    (root / "pyproject.toml").write_text("[tool.coverage.report]\nfail_under = 50\n")
    (root / "ml" / "a.py").write_text("x = 1\n")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "base")
    return root


def test_total_below_the_floor_fails(tmp_path: Path) -> None:
    report = _report(tmp_path, {}, total=49.9)

    problems = cc.check_total(cc.load(report), floor=50)

    assert problems == ["total coverage 49.9% is below the floor of 50%"]


def test_a_lower_floor_than_the_base_branch_fails() -> None:
    assert cc.check_floor_not_lowered(base_floor=51, floor=50) == [
        "the coverage floor was lowered from 51% to 50%; it may only rise"
    ]
    assert cc.check_floor_not_lowered(base_floor=51, floor=52) == []


def test_each_safety_critical_file_is_checked_on_its_own(tmp_path: Path) -> None:
    report = cc.load(
        _report(
            tmp_path,
            {
                "ml/safe.py": (list(range(1, 10)), [10]),  # 90%
                "ml/weak.py": (list(range(1, 9)), [9, 10]),  # 80%
            },
        )
    )

    problems = cc.check_safety_critical(report, ["ml/safe.py", "ml/weak.py"], minimum=90)

    assert problems == ["ml/weak.py: 80.0% covered, safety-critical files need 90%"]


def test_a_safety_critical_file_missing_from_the_report_fails(tmp_path: Path) -> None:
    report = cc.load(_report(tmp_path, {}))

    problems = cc.check_safety_critical(report, ["ml/gone.py"], minimum=90)

    assert problems == [
        "ml/gone.py: not measured; a safety-critical file must be in the coverage report"
    ]


def test_changed_lines_need_80_percent(repo: Path, tmp_path: Path) -> None:
    (repo / "ml" / "a.py").write_text("x = 1\ny = 2\nz = 3\nw = 4\nv = 5\n")
    _git(repo, "commit", "-qam", "change")
    report = cc.load(_report(tmp_path, {"ml/a.py": ([1, 2, 3], [4, 5])}))

    changed = cc.changed_lines(repo, "HEAD~1")
    problems = cc.check_changed_lines(report, changed, minimum=80)

    assert changed == {"ml/a.py": {2, 3, 4, 5}}
    assert problems == [
        "changed lines: 2 of 4 covered (50.0%), new or changed code needs 80%. Not covered: ml/a.py:4,5"
    ]


def test_changed_lines_that_are_not_code_are_ignored(repo: Path, tmp_path: Path) -> None:
    (repo / "ml" / "a.py").write_text("x = 1\n# a comment\n")
    (repo / "README.md").write_text("docs\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "comment")
    report = cc.load(_report(tmp_path, {"ml/a.py": ([1], [])}))

    assert cc.check_changed_lines(report, cc.changed_lines(repo, "HEAD~1"), minimum=80) == []


def test_floor_is_read_from_pyproject_at_a_revision(repo: Path) -> None:
    (repo / "pyproject.toml").write_text("[tool.coverage.report]\nfail_under = 53\n")
    _git(repo, "commit", "-qam", "raise")

    assert cc.floor_at(repo, "HEAD~1") == 50
    assert cc.floor_at(repo, None) == 53


def test_safety_critical_globs_expand_to_tracked_files(repo: Path) -> None:
    (repo / "ml" / "stage").mkdir()
    (repo / "ml" / "stage" / "b.py").write_text("y = 2\n")
    (repo / "ml" / "stage" / "__init__.py").write_text("")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "stage")

    assert cc.expand(repo, ["ml/a.py", "ml/stage/*.py"]) == [
        "ml/a.py",
        "ml/stage/__init__.py",
        "ml/stage/b.py",
    ]
