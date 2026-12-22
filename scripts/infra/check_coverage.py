#!/usr/bin/env python3
"""Enforce the coverage rules on a coverage.py JSON report.

1. Total coverage is at least the floor (`[tool.coverage.report] fail_under` in pyproject.toml),
   and a pull request may not lower that floor.
2. New or changed lines are at least 80% covered (needs --base, the commit the change is compared with).
3. Every safety-critical file (`[tool.maxsight.coverage] safety_critical`) is at least 90% covered,
   each file on its own, so a high average can't hide one weak file.

usage: check_coverage.py COVERAGE_JSON [--base REV]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any

HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


def _pyproject(repo: Path, rev: str | None) -> dict[str, Any]:
    text = (
        (repo / "pyproject.toml").read_text()
        if rev is None
        else _git(repo, "show", f"{rev}:pyproject.toml")
    )
    return tomllib.loads(text)


def floor_at(repo: Path, rev: str | None) -> float:
    return (
        _pyproject(repo, rev)
        .get("tool", {})
        .get("coverage", {})
        .get("report", {})
        .get("fail_under", 0)
    )


def check_total(report: dict[str, Any], floor: float) -> list[str]:
    total = report["totals"]["percent_covered"]
    if total < floor:
        return [f"total coverage {total:.1f}% is below the floor of {floor:g}%"]
    return []


def check_floor_not_lowered(base_floor: float, floor: float) -> list[str]:
    if floor < base_floor:
        return [
            f"the coverage floor was lowered from {base_floor:g}% to {floor:g}%; it may only rise"
        ]
    return []


def expand(repo: Path, patterns: list[str]) -> list[str]:
    tracked = [f for f in _git(repo, "ls-files").splitlines() if f.endswith(".py")]
    return sorted({f for f in tracked if any(PurePosixPath(f).full_match(p) for p in patterns)})


def _line_percent(entry: dict[str, Any]) -> float:
    executed, missing = len(entry["executed_lines"]), len(entry["missing_lines"])
    return 100.0 if executed + missing == 0 else 100.0 * executed / (executed + missing)


def check_safety_critical(report: dict[str, Any], files: list[str], minimum: float) -> list[str]:
    problems = []
    for name in files:
        entry = report["files"].get(name)
        if entry is None:
            problems.append(
                f"{name}: not measured; a safety-critical file must be in the coverage report"
            )
        elif (percent := _line_percent(entry)) < minimum:
            problems.append(
                f"{name}: {percent:.1f}% covered, safety-critical files need {minimum:g}%"
            )
    return problems


def changed_lines(repo: Path, base: str) -> dict[str, set[int]]:
    """Lines added or changed in Python files between `base` and HEAD."""
    changed: dict[str, set[int]] = {}
    current = None
    for line in _git(
        repo, "diff", "--unified=0", "--no-color", base, "HEAD", "--", "*.py"
    ).splitlines():
        if line.startswith("+++ "):
            current = line[6:] if line.startswith("+++ b/") else None
        elif current and (hunk := HUNK.match(line)):
            start, count = int(hunk[1]), int(hunk[2] or 1)
            changed.setdefault(current, set()).update(range(start, start + count))
    return {name: lines for name, lines in changed.items() if lines}


def check_changed_lines(
    report: dict[str, Any], changed: dict[str, set[int]], minimum: float
) -> list[str]:
    covered, uncovered = 0, {}
    for name, lines in changed.items():
        entry = report["files"].get(name)
        if entry is None:  # not a measured source file (tests, scripts)
            continue
        covered += len(lines & set(entry["executed_lines"]))
        if missed := lines & set(entry["missing_lines"]):
            uncovered[name] = missed
    total = covered + sum(len(v) for v in uncovered.values())
    if total == 0 or 100.0 * covered / total >= minimum:
        return []
    where = "; ".join(f"{n}:{','.join(map(str, sorted(v)))}" for n, v in sorted(uncovered.items()))
    return [
        f"changed lines: {covered} of {total} covered ({100.0 * covered / total:.1f}%), "
        f"new or changed code needs {minimum:g}%. Not covered: {where}"
    ]


def run(report_path: Path, repo: Path, base: str | None) -> list[str]:
    report = load(report_path)
    settings = _pyproject(repo, None).get("tool", {}).get("maxsight", {}).get("coverage", {})
    floor = floor_at(repo, None)
    problems = check_total(report, floor)
    problems += check_safety_critical(
        report,
        expand(repo, settings.get("safety_critical", [])),
        settings.get("safety_critical_minimum", 90),
    )
    if base:
        problems += check_floor_not_lowered(floor_at(repo, base), floor)
        problems += check_changed_lines(
            report, changed_lines(repo, base), settings.get("changed_minimum", 80)
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", type=Path, help="coverage.py JSON report")
    parser.add_argument(
        "--base", help="commit to compare with; enables the floor and changed-line rules"
    )
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    problems = run(args.report, args.repo, args.base)
    for problem in problems:
        print(f"::error title=Coverage rule::{problem}")
    print("coverage rules: " + ("FAILED" if problems else "passed"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
