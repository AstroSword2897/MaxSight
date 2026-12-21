"""Finding no hazard is not evidence that the path is clear (SG-02). The wording must not say so."""

from __future__ import annotations

import itertools
import re

import pytest
from ml.utils.description_generator import DescriptionGenerator
from ml.utils.output_scheduler import CrossModalScheduler, OutputConfig
from ml.utils.path_planning import PathPlanner

SAFETY_CLAIM = re.compile(r"clear path|path clear|path is clear|\bsafer?\b|\d+(\.\d+)?\s?m\b", re.IGNORECASE)


def _hazard(x: float) -> dict:
    return {"class_name": "vehicle", "urgency": 2, "distance": 0, "box": [x, 0.5, 0.1, 0.1]}


FAR_CHAIR = {"class_name": "chair", "urgency": 0, "distance": 2, "box": [0.5, 0.5, 0.1, 0.1]}
NO_BOX = {"class_name": "vehicle", "urgency": 2, "distance": 0}
SCENES = {
    "nothing detected": [],
    "nothing urgent": [FAR_CHAIR],
    "hazard without a position": [NO_BOX],
    "left": [_hazard(0.1)],
    "right": [_hazard(0.9)],
    "ahead": [_hazard(0.5)],
    "ahead and left": [_hazard(0.5), _hazard(0.1)],
    "both sides": [_hazard(0.1), _hazard(0.9)],
}


@pytest.mark.parametrize("scene", SCENES)
def test_description_generator_makes_no_safety_claim(scene):
    text = DescriptionGenerator().generate_navigation_guidance(SCENES[scene])

    assert text
    assert not SAFETY_CLAIM.search(text), text


@pytest.mark.parametrize(
    ("scene", "verbosity"), list(itertools.product(SCENES, ["brief", "normal", "detailed"]))
)
def test_path_planner_makes_no_safety_claim(scene, verbosity):
    text = PathPlanner().suggest_navigation_guidance(SCENES[scene], verbosity=verbosity)

    assert text
    assert not SAFETY_CLAIM.search(text), text


def test_planner_suggests_no_direction_without_any_detection():
    assert PathPlanner().plan_path([]) is None


@pytest.mark.parametrize(("verbosity", "spoken"), [("normal", False), ("detailed", True)])
def test_scheduler_only_mentions_no_hazard_in_detailed_mode(verbosity, spoken):
    scheduler = CrossModalScheduler(OutputConfig(verbosity=verbosity))

    outputs = scheduler.schedule_outputs([FAR_CHAIR], {}, timestamp=100.0)

    assert bool(outputs) is spoken
    assert not any(SAFETY_CLAIM.search(o.content) for o in outputs)
