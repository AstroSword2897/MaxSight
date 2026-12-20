"""Mean average precision (mAP) must match the standard definition.

Regression tests for the defects found in the 2026-12-20 review:

- Perfect predictions scored 0.0 with one object per class, 0.5 with two and 0.9 with ten, because the
  precision-recall curve was integrated from the first recall point instead of from recall 0.
- Classes with no ground truth counted as AP 0, so perfect results on 2 of 17 classes scored about 0.12.
- Matching was done once at IoU 0.5 and reused at 0.75.
- ``validate()`` skipped images where the model detected nothing (misses were never counted), skipped
  images without objects (their false positives were never counted), and never computed mAP@0.75.

AP here is the all-point interpolated average precision (PASCAL VOC 2010 onwards): the area under the
precision envelope, integrated from recall 0. Expected values are worked out by hand in each test.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from ml.training.metrics import DetectionMetrics  # noqa: E402

BOX = [0.5, 0.5, 0.2, 0.2]  # cx, cy, w, h (normalised)


def _boxes(*boxes: list[float]) -> Any:
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)


def _ints(*values: int) -> Any:
    return torch.tensor(values, dtype=torch.long)


def _floats(*values: float) -> Any:
    return torch.tensor(values, dtype=torch.float32)


def _spread_boxes(count: int) -> list[list[float]]:
    """``count`` non-overlapping boxes laid out on a grid."""
    side = math.ceil(math.sqrt(count))
    size = 0.5 / side
    return [[(i % side + 0.5) / side, (i // side + 0.5) / side, size, size] for i in range(count)]


def _shifted(box: list[float], target_iou: float) -> list[float]:
    """A box of the same size shifted along x so that its IoU with ``box`` is ``target_iou``."""
    cx, cy, w, h = box
    # IoU of two equal boxes offset by d along x: (w - d) / (w + d).
    offset = w * (1 - target_iou) / (1 + target_iou)
    return [cx + offset, cy, w, h]


@pytest.mark.parametrize("objects", [1, 2, 10, 100])
def test_perfect_predictions_score_one_for_any_object_count(objects: int) -> None:
    metrics = DetectionMetrics(num_classes=1)
    boxes = _spread_boxes(objects)
    metrics.update(
        pred_boxes=_boxes(*boxes),
        pred_labels=_ints(*[0] * objects),
        pred_scores=_floats(*[0.9] * objects),
        gt_boxes=_boxes(*boxes),
        gt_labels=_ints(*[0] * objects),
    )

    assert metrics.compute_ap(0) == pytest.approx(1.0)
    assert metrics.compute_map()["mAP"] == pytest.approx(1.0)


def test_classes_without_ground_truth_are_left_out_of_the_mean() -> None:
    metrics = DetectionMetrics(num_classes=17)
    metrics.update(
        pred_boxes=_boxes(BOX, [0.2, 0.2, 0.1, 0.1]),
        pred_labels=_ints(3, 9),
        pred_scores=_floats(0.8, 0.7),
        gt_boxes=_boxes(BOX, [0.2, 0.2, 0.1, 0.1]),
        gt_labels=_ints(3, 9),
    )

    result = metrics.compute_map()

    assert result["mAP"] == pytest.approx(1.0)
    assert result["num_classes_evaluated"] == 2
    assert result["per_class"][3] == pytest.approx(1.0)
    assert math.isnan(result["per_class"][0])


def test_map_is_unknown_when_there_is_no_ground_truth_at_all() -> None:
    """With nothing to find, mAP is undefined. It must not be reported as a measured 0."""
    metrics = DetectionMetrics(num_classes=3)
    metrics.update(
        pred_boxes=_boxes(BOX),
        pred_labels=_ints(1),
        pred_scores=_floats(0.9),
        gt_boxes=_boxes(),
        gt_labels=_ints(),
    )

    result = metrics.compute_map()

    assert math.isnan(result["mAP"])
    assert result["num_classes_evaluated"] == 0


def test_hand_computed_precision_recall_curve() -> None:
    """3 objects; ranked predictions TP, FP, TP, FP; one object never found.

    Recall 1/3, 1/3, 2/3, 2/3 and precision 1, 1/2, 2/3, 1/2. The precision envelope is 1 up to recall 1/3
    and 2/3 up to recall 2/3, so AP = 1/3 * 1 + 1/3 * 2/3 = 5/9.
    """
    gts = _spread_boxes(3)
    far = [0.95, 0.95, 0.02, 0.02]
    metrics = DetectionMetrics(num_classes=1)
    metrics.update(
        pred_boxes=_boxes(gts[0], far, gts[1], far),
        pred_labels=_ints(0, 0, 0, 0),
        pred_scores=_floats(0.9, 0.8, 0.7, 0.6),
        gt_boxes=_boxes(*gts),
        gt_labels=_ints(0, 0, 0),
    )

    assert metrics.compute_ap(0) == pytest.approx(5 / 9)
    assert metrics.compute_recall() == pytest.approx(2 / 3)
    assert metrics.compute_precision() == pytest.approx(2 / 4)


def test_confidence_ranking_decides_the_score() -> None:
    """The same hits and misses score lower when the wrong prediction is ranked first."""
    far = [0.95, 0.95, 0.02, 0.02]

    def ap_with_scores(true_score: float, false_score: float) -> float:
        metrics = DetectionMetrics(num_classes=1)
        metrics.update(
            pred_boxes=_boxes(BOX, far),
            pred_labels=_ints(0, 0),
            pred_scores=_floats(true_score, false_score),
            gt_boxes=_boxes(BOX),
            gt_labels=_ints(0),
        )
        return metrics.compute_ap(0)

    assert ap_with_scores(0.9, 0.4) == pytest.approx(1.0)
    assert ap_with_scores(0.4, 0.9) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("confidence_threshold", "expected_ap"),
    [
        # All three kept: recall 1/2, 1/2, 1; precision 1, 1/2, 2/3 -> 1/2 * 1 + 1/2 * 2/3.
        (0.0, 1 / 2 + 1 / 3),
        # The low-scored hit is dropped, so recall stops at 1/2.
        (0.5, 0.5),
        # Nothing passes: two objects, no predictions.
        (0.95, 0.0),
    ],
)
def test_confidence_threshold_caps_recall(confidence_threshold: float, expected_ap: float) -> None:
    gts = _spread_boxes(2)
    far = [0.95, 0.95, 0.02, 0.02]
    boxes, scores = [gts[0], far, gts[1]], [0.9, 0.6, 0.4]
    kept = [i for i, score in enumerate(scores) if score >= confidence_threshold]
    metrics = DetectionMetrics(num_classes=1)
    metrics.update(
        pred_boxes=_boxes(*[boxes[i] for i in kept]),
        pred_labels=_ints(*[0] * len(kept)),
        pred_scores=_floats(*[scores[i] for i in kept]),
        gt_boxes=_boxes(*gts),
        gt_labels=_ints(0, 0),
    )

    assert metrics.compute_ap(0) == pytest.approx(expected_ap)
    assert metrics.compute_map()["mAP"] == pytest.approx(expected_ap)


def test_image_without_predictions_counts_its_objects_as_missed() -> None:
    metrics = DetectionMetrics(num_classes=1)
    metrics.update(
        pred_boxes=_boxes(BOX),
        pred_labels=_ints(0),
        pred_scores=_floats(0.9),
        gt_boxes=_boxes(BOX),
        gt_labels=_ints(0),
    )
    metrics.update(
        pred_boxes=_boxes(),
        pred_labels=_ints(),
        pred_scores=_floats(),
        gt_boxes=_boxes(BOX),
        gt_labels=_ints(0),
    )

    assert metrics.compute_ap(0) == pytest.approx(0.5)
    assert metrics.compute_recall() == pytest.approx(0.5)


def test_false_positive_on_an_image_without_objects_lowers_ap() -> None:
    metrics = DetectionMetrics(num_classes=1)
    metrics.update(
        pred_boxes=_boxes(BOX),
        pred_labels=_ints(0),
        pred_scores=_floats(0.5),
        gt_boxes=_boxes(BOX),
        gt_labels=_ints(0),
    )
    metrics.update(
        pred_boxes=_boxes(BOX),
        pred_labels=_ints(0),
        pred_scores=_floats(0.9),
        gt_boxes=_boxes(),
        gt_labels=_ints(),
    )

    # Ranked: the stray detection (FP) first, then the hit: recall 0, 1; precision 0, 1/2.
    assert metrics.compute_ap(0) == pytest.approx(0.5)


def test_mean_over_classes_and_images() -> None:
    """Class 0 found in both images; class 1 found in one of two: mAP = (1 + 0.5) / 2."""
    a, b = _spread_boxes(2)
    metrics = DetectionMetrics(num_classes=2)
    metrics.update(
        pred_boxes=_boxes(a, b),
        pred_labels=_ints(0, 1),
        pred_scores=_floats(0.9, 0.8),
        gt_boxes=_boxes(a, b),
        gt_labels=_ints(0, 1),
    )
    metrics.update(
        pred_boxes=_boxes(a),
        pred_labels=_ints(0),
        pred_scores=_floats(0.7),
        gt_boxes=_boxes(a, b),
        gt_labels=_ints(0, 1),
    )

    result = metrics.compute_map()

    assert result["per_class"][0] == pytest.approx(1.0)
    assert result["per_class"][1] == pytest.approx(0.5)
    assert result["mAP"] == pytest.approx(0.75)


def test_each_iou_threshold_does_its_own_matching() -> None:
    """Two predictions for one object: the first ranked overlaps 0.6, the second 0.9.

    At IoU 0.5 the first is the hit and the second a duplicate: AP 1. At IoU 0.75 the first misses, so the
    second must be matched instead: recall 0, 1 and precision 0, 1/2, AP 0.5. Reusing the 0.5 matching gave 0.
    """
    loose, tight = _shifted(BOX, 0.6), _shifted(BOX, 0.9)
    metrics = DetectionMetrics(num_classes=1, iou_thresholds=[0.5, 0.75])
    metrics.update(
        pred_boxes=_boxes(loose, tight),
        pred_labels=_ints(0, 0),
        pred_scores=_floats(0.9, 0.8),
        gt_boxes=_boxes(BOX),
        gt_labels=_ints(0),
    )

    result = metrics.compute_map()

    assert metrics.compute_ap(0, iou_threshold=0.5) == pytest.approx(1.0)
    assert metrics.compute_ap(0, iou_threshold=0.75) == pytest.approx(0.5)
    assert result["mAP@0.5"] == pytest.approx(1.0)
    assert result["mAP@0.75"] == pytest.approx(0.5)


def test_coco_map_is_one_for_perfect_predictions() -> None:
    boxes = _spread_boxes(4)
    metrics = DetectionMetrics(num_classes=2)
    metrics.update(
        pred_boxes=_boxes(*boxes),
        pred_labels=_ints(0, 0, 1, 1),
        pred_scores=_floats(0.9, 0.8, 0.7, 0.6),
        gt_boxes=_boxes(*boxes),
        gt_labels=_ints(0, 0, 1, 1),
    )

    result = metrics.compute_coco_map()

    assert result["mAP@0.5"] == pytest.approx(1.0)
    assert result["mAP@0.75"] == pytest.approx(1.0)
    assert result["mAP@[0.5:0.95]"] == pytest.approx(1.0)


def test_summary_reports_map_at_050_and_075() -> None:
    """The shared summary used by validation and the benchmark script always carries both thresholds."""
    loose = _shifted(BOX, 0.6)
    metrics = DetectionMetrics(num_classes=1, iou_thresholds=[0.5])
    metrics.update(
        pred_boxes=_boxes(loose),
        pred_labels=_ints(0),
        pred_scores=_floats(0.9),
        gt_boxes=_boxes(BOX),
        gt_labels=_ints(0),
    )

    summary = metrics.summary()

    assert summary["map"] == pytest.approx(1.0)
    assert summary["map_50"] == pytest.approx(1.0)
    assert summary["map_75"] == pytest.approx(0.0)
    assert summary["precision"] == pytest.approx(1.0)
    assert summary["recall"] == pytest.approx(1.0)
    assert summary["num_classes_evaluated"] == 1


def test_ap_refuses_to_guess_without_stored_predictions() -> None:
    metrics = DetectionMetrics(num_classes=1, store_predictions=False)
    metrics.update(
        pred_boxes=_boxes(BOX),
        pred_labels=_ints(0),
        pred_scores=_floats(0.9),
        gt_boxes=_boxes(BOX),
        gt_labels=_ints(0),
    )

    with pytest.raises(RuntimeError, match="store_predictions"):
        metrics.compute_map()


def test_malformed_detection_is_rejected_not_defaulted() -> None:
    """A detection without a class must not silently become class 0 at confidence 0.5."""
    metrics = DetectionMetrics(num_classes=2)

    with pytest.raises(KeyError):
        metrics.record_image(
            detections=[{"box": BOX, "confidence": 0.9}],
            gt_boxes=_boxes(BOX),
            gt_labels=_ints(1),
        )


# ---------------------------------------------------------------------------------------------------------
# validate() and checkpoint selection
# ---------------------------------------------------------------------------------------------------------


class _ScriptedDetector(torch.nn.Module):
    """Returns fixed detections per image. Each image carries its index in pixel [0, 0, 0]."""

    def __init__(self, detections: dict[int, list[dict[str, Any]]]) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self._detections = detections

    def forward(self, images: Any) -> dict[str, Any]:
        batch = images.shape[0]
        return {
            "boxes": torch.zeros(batch, 1, 4) + self.weight,
            "classifications": torch.zeros(batch, 1, 2) + self.weight,
            "image_index": images[:, 0, 0, 0].round().long(),
        }

    def get_detections(self, outputs: dict[str, Any], confidence_threshold: float = 0.5) -> list:
        return [list(self._detections.get(int(i), [])) for i in outputs["image_index"]]


class _Loss(torch.nn.Module):
    def forward(self, outputs: Any, targets: Any) -> dict[str, Any]:
        return {"total_loss": outputs["boxes"].pow(2).sum() + 1.0}


def _loader(ground_truth: list[list[tuple[int, list[float]]]]) -> Any:
    from torch.utils.data import DataLoader, TensorDataset

    images = [torch.full((3, 8, 8), float(i)) for i in range(len(ground_truth))]

    def collate(items: list[Any]) -> Any:
        batch = [int(item[0]) for item in items]
        most = max(1, max(len(ground_truth[i]) for i in batch))
        boxes = torch.zeros(len(batch), most, 4)
        labels = torch.zeros(len(batch), most, dtype=torch.long)
        counts = torch.zeros(len(batch), dtype=torch.long)
        for row, i in enumerate(batch):
            for col, (label, box) in enumerate(ground_truth[i]):
                boxes[row, col] = torch.tensor(box)
                labels[row, col] = label
            counts[row] = len(ground_truth[i])
        return torch.stack([images[i] for i in batch]), {
            "boxes": boxes,
            "labels": labels,
            "num_objects": counts,
        }

    indices = TensorDataset(torch.arange(len(ground_truth)))
    return DataLoader(indices, batch_size=2, collate_fn=collate)


def _loop(tmp_path: Path, detections: dict, ground_truth: list, **kwargs: Any) -> Any:
    from ml.training.train_loop import ProductionTrainLoop

    loader = _loader(ground_truth)
    return ProductionTrainLoop(
        model=_ScriptedDetector(detections),
        train_loader=loader,
        val_loader=loader,
        loss_fn=_Loss(),
        device="cpu",
        num_epochs=1,
        num_classes=2,
        checkpoint_dir=str(tmp_path / "ckpt"),
        use_mixed_precision=False,
        warmup_epochs=0,
        ema_decay=0.0,
        **kwargs,
    )


def _hit(label: int, box: list[float], score: float = 0.9) -> dict[str, Any]:
    return {"class": label, "confidence": score, "box": box}


def test_validate_scores_perfect_detections_as_one(tmp_path: Path) -> None:
    a, b = _spread_boxes(2)
    loop = _loop(
        tmp_path,
        detections={0: [_hit(0, a)], 1: [_hit(1, b)]},
        ground_truth=[[(0, a)], [(1, b)]],
    )

    metrics = loop.validate(0, use_ema=False)

    assert metrics["map"] == pytest.approx(1.0)
    assert metrics["map_50"] == pytest.approx(1.0)
    assert metrics["map_75"] == pytest.approx(1.0)


def test_validate_counts_objects_in_images_where_nothing_was_detected(tmp_path: Path) -> None:
    loop = _loop(
        tmp_path,
        detections={0: [_hit(0, BOX)]},
        ground_truth=[[(0, BOX)], [(0, BOX)]],
    )

    metrics = loop.validate(0, use_ema=False)

    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["map"] == pytest.approx(0.5)


def test_validate_counts_false_positives_in_images_without_objects(tmp_path: Path) -> None:
    loop = _loop(
        tmp_path,
        detections={0: [_hit(0, BOX, score=0.5)], 1: [_hit(0, BOX, score=0.9)]},
        ground_truth=[[(0, BOX)], []],
    )

    metrics = loop.validate(0, use_ema=False)

    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["map"] == pytest.approx(0.5)


def test_validate_reports_a_metric_failure_instead_of_scoring_it(tmp_path: Path) -> None:
    """A detection without a class fails the batch's metrics visibly; mAP is unknown, not 0."""
    loop = _loop(
        tmp_path,
        detections={0: [{"box": BOX, "confidence": 0.9}]},
        ground_truth=[[(0, BOX)]],
    )

    metrics = loop.validate(0, use_ema=False)

    assert metrics["metric_failures"] == 1.0
    assert math.isnan(metrics["map"])


def test_best_checkpoint_is_chosen_with_the_corrected_map(tmp_path: Path) -> None:
    """One image, one object, found exactly: the old code reported mAP 0, the new code reports 1."""
    loop = _loop(tmp_path, detections={0: [_hit(0, BOX)]}, ground_truth=[[(0, BOX)]])

    loop.train()

    assert loop.history["val_map"] == [pytest.approx(1.0)]
    assert loop.best_val_map == pytest.approx(1.0)
    assert (tmp_path / "ckpt" / "best_model.pt").is_file()


def test_run_tracker_best_metric_ignores_unknown_values(tmp_path: Path) -> None:
    """An epoch whose mAP is unknown (NaN) must not win or hide the best epoch, whatever the order."""
    from ml.infra.experiment_tracker import RunTracker

    with RunTracker(experiment="map", run_id="nan-order", runs_dir=tmp_path) as run:
        run.log_metric("val_map", float("nan"), step=0)
        run.log_metric("val_map", 0.4, step=1)
        run.log_metric("val_map", 0.2, step=2)

        assert run.best_metric("val_map", mode="max") == pytest.approx(0.4)
        assert run.best_metric("val_map", mode="min") == pytest.approx(0.2)
