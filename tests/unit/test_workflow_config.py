"""Lint the GitHub Actions workflows so CI wiring mistakes fail fast (torch-free)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((REPO / ".github" / "workflows").glob("*.yml"))
ACTION_FILES = WORKFLOWS + sorted((REPO / ".github" / "actions").rglob("action.yml"))
SHA = re.compile(r"^[0-9a-f]{40}$")
USES = re.compile(r"^\s*(?:-\s+)?uses:\s*(\S+)")
VERSION_COMMENT = re.compile(r"^\s*#\s*(\S+)@(v\d+\.\d+\.\d+)\s*$")

# Releases that run on Node.js 20, which GitHub has deprecated on its runners.
NODE20_PINS = {
    "11bd71901bbe5b1630ceea73d27597364c9af683": "actions/checkout v4.2.2",
    "a26af69be951a213d495a4c3e4e4022e16d87065": "actions/setup-python v5.6.0",
    "ea165f8d65b6e75b540449e92b4886f43607fa02": "actions/upload-artifact v4.6.2",
    "de90cc6fb38fc0963ad72b210f1f284cd68cea36": "dorny/paths-filter v3.0.2",
}


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_workflow_parses_and_has_jobs(path):
    data = _load(path)
    assert isinstance(data.get("jobs"), dict) and data["jobs"], path.name


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_needs_reference_existing_jobs(path):
    jobs = _load(path)["jobs"]
    for job_id, job in jobs.items():
        needs = job.get("needs", [])
        for dep in [needs] if isinstance(needs, str) else needs:
            assert dep in jobs, f"{path.name}: {job_id} needs unknown job {dep!r}"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_third_party_actions_are_sha_pinned(path):
    for job_id, job in _load(path)["jobs"].items():
        refs = [job.get("uses", "")] + [s.get("uses", "") for s in job.get("steps", [])]
        for ref in filter(None, refs):
            if ref.startswith("./"):
                continue
            name, _, version = ref.partition("@")
            assert SHA.match(version), f"{path.name}:{job_id}: {name} is not pinned to a commit SHA ({version!r})"


def _remote_pins(path: Path) -> list[tuple[str, str, str]]:
    """(action repo, ref, version comment on the line above) for each remote `uses:`."""
    pins = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for previous, line in zip(["", *lines], lines, strict=False):
        match = USES.match(line)
        if not match or match.group(1).startswith("./"):
            continue
        name, _, ref = match.group(1).partition("@")
        repo = "/".join(name.split("/")[:2])  # github/codeql-action/init -> github/codeql-action
        comment = VERSION_COMMENT.match(previous)
        version = comment.group(2) if comment and comment.group(1) == repo else ""
        pins.append((repo, ref, version))
    return pins


def test_every_action_file_pins_commits_and_names_the_release():
    """Covers composite actions too: they are not workflows, so the check above never sees them."""
    pins = [(path.name, *pin) for path in ACTION_FILES for pin in _remote_pins(path)]
    assert pins, "no remote actions found; the parser is broken"
    bad = [pin for pin in pins if not SHA.match(pin[2]) or not pin[3]]
    assert not bad, f"needs a commit SHA and an `# owner/repo@vX.Y.Z` line above: {bad}"


def test_each_action_uses_one_release_everywhere():
    refs: dict[str, set[tuple[str, str]]] = {}
    for path in ACTION_FILES:
        for repo, ref, version in _remote_pins(path):
            refs.setdefault(repo, set()).add((ref, version))
    split = {repo: sorted(found) for repo, found in refs.items() if len(found) > 1}
    assert not split, f"mixed releases: {split}"


def test_no_action_is_pinned_to_a_node20_release():
    stale = {
        f"{path.relative_to(REPO)}: {NODE20_PINS[ref]}"
        for path in ACTION_FILES
        for _, ref, _ in _remote_pins(path)
        if ref in NODE20_PINS
    }
    assert not stale, f"Node.js 20 actions: {sorted(stale)}"


def _run_ci_summary(tmp_path: Path, **results: str) -> subprocess.CompletedProcess[str]:
    """Run the real ci-summary script with the given job results; every other job succeeded."""
    step = _load(REPO / ".github/workflows/ci.yml")["jobs"]["ci-summary"]["steps"][0]
    rendered = re.sub(
        r"\$\{\{\s*needs\.([\w-]+)\.result\s*\}\}",
        lambda m: results.get(m.group(1).replace("-", "_"), "success"),
        step["env"]["RESULTS"],
    )
    env = {**os.environ, "RESULTS": rendered, "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md")}
    return subprocess.run(["bash", "-c", step["run"]], env=env, capture_output=True, text=True)


@pytest.mark.parametrize(
    ("results", "passes"),
    [
        ({}, True),
        ({"rag_reliability": "skipped"}, True),
        ({"lint": "failure"}, False),
        ({"lint": "cancelled"}, False),
        # Every other job is skipped when change detection fails, so nothing was checked.
        ({"detect_changes": "failure", "lint": "skipped"}, False),
        ({"detect_changes": "skipped"}, False),
    ],
)
def test_ci_summary_verdict(tmp_path, results, passes):
    done = _run_ci_summary(tmp_path, **results)
    assert (done.returncode == 0) is passes, done.stdout + done.stderr


def test_changes_to_ci_itself_run_every_job():
    """A new action pin or CI requirement affects all jobs, not only those whose paths changed."""
    steps = {s.get("id"): s for s in _load(REPO / ".github/workflows/ci.yml")["jobs"]["detect-changes"]["steps"]}
    filters = yaml.safe_load(steps["filter"]["with"]["filters"])
    assert {".github/**", "requirements-ci/**"} <= set(filters["ci"])
    assert "steps.filter.outputs.ci" in str(steps["flags"])


def test_ci_summary_aggregates_every_other_job():
    jobs = _load(REPO / ".github/workflows/ci.yml")["jobs"]
    summary = jobs["ci-summary"]
    missing = set(jobs) - {"ci-summary"} - set(summary["needs"])
    assert not missing, f"ci-summary does not wait for: {sorted(missing)}"
    results = summary["steps"][0]["env"]["RESULTS"]
    unreported = [j for j in jobs if j != "ci-summary" and f"{j}=" not in results]
    assert not unreported, f"ci-summary RESULTS omits: {unreported}"


def test_unit_tests_cpu_deselects_benchmarks():
    cmds = _load(REPO / ".github/workflows/ci.yml")["jobs"]["unit-tests-cpu"]["with"]["commands"]
    assert 'not benchmark' in cmds


def test_regression_guard_job_is_wired_and_torch_free():
    job = _load(REPO / ".github/workflows/ci.yml")["jobs"]["regression-guards"]
    assert job["with"]["profile"] == "contracts"
    assert "tests/unit" in job["with"]["commands"]


def test_pre_sagemaker_gate_job_asserts_torch_is_absent():
    steps = _load(REPO / ".github/workflows/quality.yml")["jobs"]["pre-sagemaker-gate"]["steps"]
    runs = " ".join(s.get("run", "") for s in steps)
    assert "find_spec('torch')" in runs and "pre_sagemaker_gate.py" in runs


def _script_invocations(script: str) -> list[list[str]]:
    """Every `python <script> ...` call in ci.yml, as argv after the script path."""
    import shlex

    calls = []
    for job_id, job in _load(REPO / ".github/workflows/ci.yml")["jobs"].items():
        commands = (job.get("with") or {}).get("commands", "")
        for line in commands.replace("\\\n", " ").splitlines():
            tokens = shlex.split(line)
            if script in tokens:
                calls.append((job_id, tokens[tokens.index(script) + 1 :]))
    return calls


def test_ci_sagemaker_deploy_calls_parse(monkeypatch):
    """Top-level options (--bucket, --role) must precede the subcommand, or argparse exits 2."""
    import importlib.util
    import sys

    script = "scripts/ops/sagemaker_deploy.py"
    calls = _script_invocations(script)
    assert calls, f"ci.yml no longer invokes {script}; update this test"
    spec = importlib.util.spec_from_file_location("sagemaker_deploy_cli", REPO / script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for job_id, argv in calls:
        monkeypatch.setattr(sys, "argv", [script, *argv])
        try:
            module.parse_args()
        except SystemExit as exc:
            pytest.fail(f"ci.yml:{job_id}: {script} rejects its arguments {argv} (exit {exc.code})")
