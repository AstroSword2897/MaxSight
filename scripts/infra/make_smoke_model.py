#!/usr/bin/env python3
"""Write an untrained T0 model package (best.pt + model_meta.json) for container smoke tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from ml.infra.inference_handler import PACKAGED_CHECKPOINT_NAME
from ml.models.maxsight_cnn import CapabilityTier, TierConfig, create_model

TIER = CapabilityTier.T0_BASELINE_CNN


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: make_smoke_model.py OUTPUT_DIR", file=sys.stderr)
        return 2
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    model = create_model(tier_config=TierConfig.for_tier(TIER))
    torch.save({"model_state_dict": model.state_dict()}, out / PACKAGED_CHECKPOINT_NAME)
    meta = {"tier": TIER.name, "run_id": "smoke-untrained"}
    (out / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
