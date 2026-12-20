"""Session-wide test setup.

On macOS, torch and faiss-cpu each bundle their own OpenMP runtime. With more than one OpenMP thread the two
runtimes crash the process (segmentation fault in faiss index building, reproduced with torch 2.14.1 and
faiss-cpu 1.15.1). Limiting OpenMP to one thread avoids it. Linux CI images share one runtime and are unaffected.
The variable must be set before torch or faiss is imported, which is why it lives here.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")


@pytest.fixture()
def tiny_train_loop(tmp_path: Path) -> Callable[..., Any]:
    """Factory for a two-epoch ``ProductionTrainLoop`` with a one-layer model and no validation data."""
    torch = pytest.importorskip("torch")
    from ml.training.train_loop import ProductionTrainLoop
    from torch.utils.data import DataLoader, TensorDataset

    class _Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = torch.nn.Linear(3, 1)

        def forward(self, images: Any) -> dict[str, Any]:
            return {"score": self.head(images.mean(dim=(2, 3)))}

    class _Loss(torch.nn.Module):
        def forward(self, outputs: Any, targets: Any) -> Any:
            return {"total_loss": outputs["score"].pow(2).mean()}

    def collate(batch: list[Any]) -> Any:
        images = torch.stack([item[0] for item in batch])
        n = images.shape[0]
        return images, {
            "boxes": torch.zeros(n, 2, 4),
            "labels": torch.zeros(n, 2, dtype=torch.long),
            "num_objects": torch.zeros(n, dtype=torch.long),
        }

    def build(**kwargs: Any) -> Any:
        data = TensorDataset(torch.rand(4, 3, 8, 8))
        return ProductionTrainLoop(
            model=_Model(),
            train_loader=DataLoader(data, batch_size=2, collate_fn=collate),
            loss_fn=_Loss(),
            device="cpu",
            num_epochs=2,
            checkpoint_dir=str(tmp_path / "ckpt"),
            use_mixed_precision=False,
            warmup_epochs=0,
            **kwargs,
        )

    return build
