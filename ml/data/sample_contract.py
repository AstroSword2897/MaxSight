"""Canonical keys for image-detection training samples.

``MaxSightDataset`` and ``collate_fn`` use these field names so list-format and
COCO-dict adapters converge on one tensor layout before the train loop.
"""

from collections.abc import Sequence

# Primary tensors (single-frame detection).
KEY_IMAGES = "images"
KEY_LABELS = "labels"
KEY_BOXES = "boxes"
KEY_DISTANCE = "distance"
KEY_NUM_OBJECTS = "num_objects"
KEY_URGENCY = "urgency"
KEY_LIGHTING = "lighting"
# Lineage for multi-source runs (registry key ``id@version`` per sample).
KEY_DATASET_SOURCE = "dataset_source"

# Value of a distance or urgency label that the source does not provide. The losses leave it out.
UNLABELLED = -1
MAX_URGENCY = 3


def scene_urgency(scene_label: int | None, object_labels: Sequence[int | None]) -> int:
    """Urgency of the whole scene, or UNLABELLED when a missing label could hide a higher one.

    The result is the highest known label. Without a scene label, one unlabelled object makes a lower
    result unreliable, so only danger (which nothing can exceed) is returned in that case.
    """
    known = [u for u in (scene_label, *object_labels) if u is not None and u >= 0]
    highest = max(known, default=UNLABELLED)
    objects_complete = bool(object_labels) and all(u is not None and u >= 0 for u in object_labels)
    scene_labelled = scene_label is not None and scene_label >= 0
    return highest if scene_labelled or objects_complete or highest >= MAX_URGENCY else UNLABELLED


__all__ = [
    "KEY_IMAGES",
    "KEY_LABELS",
    "KEY_BOXES",
    "KEY_DISTANCE",
    "KEY_NUM_OBJECTS",
    "KEY_URGENCY",
    "KEY_LIGHTING",
    "KEY_DATASET_SOURCE",
    "MAX_URGENCY",
    "UNLABELLED",
    "scene_urgency",
]
