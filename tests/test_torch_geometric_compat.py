"""The torch_geometric workaround for Python 3.15 stays narrow and announces when it is obsolete."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
torch_geometric = pytest.importorskip("torch_geometric")

import torch_geometric.inspector as inspector  # noqa: E402

from ml.models.scene_graph import pyg_compat  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ON_315 = sys.version_info[:2] == (3, 15)
only_on_315 = pytest.mark.skipif(not ON_315, reason="the workaround targets Python 3.15 only")


def _unpatched_inspector():
    """A second copy of the installed module, untouched by the workaround."""
    spec = importlib.util.spec_from_file_location("pyg_inspector_original", inspector.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_graph_encoder_builds_and_runs():
    from ml.models.scene_graph import GNNEncoder

    encoder = GNNEncoder(node_dim=8, edge_dim=4, hidden_dim=8, num_layers=1, output_dim=6)

    out = encoder(torch.rand(3, 8), torch.tensor([[0, 1], [1, 2]]), torch.rand(2, 4))

    assert out.shape == (6,)


@only_on_315
def test_installed_torch_geometric_still_has_the_bug():
    # When this fails, upstream has fixed it: delete pyg_compat.py, its call, and this file.
    with pytest.raises(TypeError, match="type_params"):
        _unpatched_inspector().eval_type("int", {})


@only_on_315
def test_workaround_evaluates_type_strings():
    assert inspector.eval_type is pyg_compat.eval_type
    assert inspector.eval_type("list[int]", {}) == list[int]


@only_on_315
def test_untested_version_is_refused(monkeypatch):
    monkeypatch.setattr(torch_geometric, "__version__", "2.8.2")

    with pytest.raises(RuntimeError, match="2.8.2"):
        pyg_compat.apply()


@pytest.mark.parametrize("version", [(3, 13), (3, 14), (3, 16)])
def test_other_python_versions_are_left_alone(monkeypatch, version):
    marker = object()
    monkeypatch.setattr(inspector, "eval_type", marker)
    monkeypatch.setattr(pyg_compat.sys, "version_info", version)

    pyg_compat.apply()

    assert inspector.eval_type is marker


def test_requirements_pin_the_tested_version():
    pins = re.findall(r"^torch-geometric(.*)$", (REPO / "requirements.txt").read_text(), re.M)

    assert pins == [f"=={pyg_compat.TESTED_VERSION}"]
