"""Workaround: torch_geometric 2.8.1 cannot build a graph layer on Python 3.15.

It calls ``typing._eval_type`` without ``type_params``, which Python 3.15 made required.
Upstream issue: https://github.com/pyg-team/pytorch_geometric/issues/10880
Upstream fix (open): https://github.com/pyg-team/pytorch_geometric/pull/10877

Only that one function is replaced, only on Python 3.15, and only for the version tested here.
When a release contains the fix, delete this file, its call in ``scene_graph_encoder.py`` and
``tests/test_torch_geometric_compat.py``, and move the pin in ``requirements.txt``.
"""

from __future__ import annotations

import sys
import typing
from typing import Any

AFFECTED_PYTHON = (3, 15)
TESTED_VERSION = "2.8.1"


def eval_type(value: Any, _globals: dict[str, Any]) -> Any:
    """Same as ``torch_geometric.inspector.eval_type``, plus the argument Python 3.15 needs."""
    if isinstance(value, str):
        value = typing.ForwardRef(value)
    return typing._eval_type(value, _globals, None, type_params=())  # type: ignore[attr-defined]


def apply() -> None:
    """Patch torch_geometric where needed; refuse a version this was not tested with."""
    if tuple(sys.version_info[:2]) != AFFECTED_PYTHON:
        return
    import torch_geometric
    import torch_geometric.inspector as inspector

    if torch_geometric.__version__ != TESTED_VERSION:
        raise RuntimeError(
            f"torch_geometric {torch_geometric.__version__} was not tested with the Python 3.15 "
            f"workaround, which covers {TESTED_VERSION} only. Check whether the release fixes "
            "issue 10880; if so remove ml/models/scene_graph/pyg_compat.py."
        )
    inspector.eval_type = eval_type
