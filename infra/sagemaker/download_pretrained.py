"""Build every model tier once, so the image holds all pretrained weights and jobs need no internet.

Without them the model swaps CLIP for a smaller encoder and only warns, and a checkpoint trained
with one does not load into the other. The image build turns that warning into an error.
"""

import gc
import warnings

from ml.models.maxsight_cnn import CapabilityTier, TierConfig, create_model

warnings.filterwarnings("error", message="CLIP unavailable")
for tier in CapabilityTier:
    create_model(tier_config=TierConfig.for_tier(tier))
    gc.collect()
    print("ready:", tier.name)
