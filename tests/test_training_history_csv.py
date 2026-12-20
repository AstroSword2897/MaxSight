"""``train()`` writes training_history.csv whether or not there is a validation set."""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path
from typing import Any


def test_history_csv_is_written_without_validation_data(
    tiny_train_loop: Callable[..., Any], tmp_path: Path
) -> None:
    tiny_train_loop().train()

    with (tmp_path / "ckpt" / "training_history.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert all(row["train_loss"] for row in rows)
    assert all(row["val_loss"] == "" for row in rows)
