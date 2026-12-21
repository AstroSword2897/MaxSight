"""A safety gate passes only on a real number inside its range, judged by the YAML thresholds."""

from __future__ import annotations

import pytest
import yaml
from ml.evaluation import safety_gates
from ml.evaluation.safety_gates import (
    STATUS_FAILED,
    STATUS_PASSED,
    evaluate_condition_platform_cell,
    load_gate_thresholds,
)
from ml.runtime_constants import check_safety_gate_report

GOOD = {
    "hazard_recall": 0.99,
    "false_safe_rate": 0.001,
    "direction_correctness": 0.99,
    "distance_zone_accuracy": 0.99,
}
GATE_OF = {
    "hazard_recall": "SG-01",
    "false_safe_rate": "SG-02",
    "direction_correctness": "SG-05",
    "distance_zone_accuracy": "SG-06",
}


def test_good_metrics_pass():
    assert check_safety_gate_report(GOOD) == (True, [])


@pytest.mark.parametrize("metric", GOOD)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), -0.1, 1.1, None, "0.99", True])
def test_unusable_value_fails_its_gate(metric, bad):
    assert check_safety_gate_report({**GOOD, metric: bad}) == (False, [GATE_OF[metric]])


@pytest.mark.parametrize("metric", GOOD)
def test_missing_metric_fails_its_gate(metric):
    report = {k: v for k, v in GOOD.items() if k != metric}

    assert check_safety_gate_report(report) == (False, [GATE_OF[metric]])


def test_no_metrics_fail_every_gate():
    assert check_safety_gate_report({}) == (False, list(GATE_OF.values()))


def _write_yaml(tmp_path, monkeypatch, **changes):
    data = yaml.safe_load(safety_gates.DEFAULT_GATES_YAML.read_text(encoding="utf-8"))
    path = tmp_path / "safety_gates.yaml"
    path.write_text(yaml.safe_dump({**data, "thresholds": {**data["thresholds"], **changes}}))
    monkeypatch.setattr(safety_gates, "DEFAULT_GATES_YAML", path)


def _cell_status() -> str:
    return evaluate_condition_platform_cell(
        condition_mode="none", platform="torch_ref", metrics=GOOD, hazard_ground_truth_available=True
    )["status"]


def test_cell_is_judged_by_the_yaml_thresholds(tmp_path, monkeypatch):
    assert _cell_status() == STATUS_PASSED

    _write_yaml(tmp_path, monkeypatch, hazard_recall_min=0.995)

    assert _cell_status() == STATUS_FAILED


@pytest.mark.parametrize("bad", [float("nan"), 1.5, -0.1, "high", None])
def test_invalid_threshold_is_an_error(tmp_path, monkeypatch, bad):
    _write_yaml(tmp_path, monkeypatch, hazard_recall_min=bad)

    with pytest.raises(ValueError, match="hazard_recall_min"):
        load_gate_thresholds()


def test_missing_threshold_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_gate_thresholds(tmp_path / "absent.yaml")
