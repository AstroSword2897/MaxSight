"""Detection metrics: precision, recall and mean average precision (mAP).

AP is the all-point interpolated average precision (PASCAL VOC 2010 onwards): predictions of one class are
ranked by score, and AP is the area under the precision envelope from recall 0 to the highest recall
reached. mAP is the mean AP over the classes that have at least one ground-truth object; a class with no
ground truth has no defined AP and is left out. With no ground truth at all, mAP is NaN (unknown), never 0.

Matching is greedy per class in descending score order: each prediction takes the unmatched ground-truth
box of its class with the highest IoU, and is a true positive when that IoU reaches the threshold. Matching
is repeated for every IoU threshold, so AP at 0.75 is not derived from the 0.5 matches.

Boxes are normalised ``[cx, cy, w, h]``, as produced by the dataset and by ``MaxSightCNN.get_detections``.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

PRIMARY_IOU = 0.5
STRICT_IOU = 0.75
COCO_IOU_THRESHOLDS = tuple(round(float(t), 2) for t in np.arange(0.5, 1.0, 0.05))
SIZE_NAMES = ("small", "medium", "large")
SMALL_MAX_PIXELS = 32 * 32
MEDIUM_MAX_PIXELS = 96 * 96


@dataclass(frozen=True)
class _ImageRecord:
    """One image's predictions and ground truth, kept so matching can be redone at any IoU threshold."""

    pred_boxes: torch.Tensor
    pred_labels: torch.Tensor
    pred_scores: torch.Tensor
    gt_boxes: torch.Tensor
    gt_labels: torch.Tensor


def compute_iou_matrix(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
    """Compute IoU matrix [P, G] for predicted vs ground-truth boxes (cx, cy, w, h)."""
    if pred_boxes.shape[0] == 0 or gt_boxes.shape[0] == 0:
        return torch.zeros(pred_boxes.shape[0], gt_boxes.shape[0], device=pred_boxes.device)

    pred_boxes = pred_boxes.unsqueeze(1)
    gt_boxes = gt_boxes.unsqueeze(0)

    pred_x1 = pred_boxes[..., 0] - pred_boxes[..., 2] / 2
    pred_y1 = pred_boxes[..., 1] - pred_boxes[..., 3] / 2
    pred_x2 = pred_boxes[..., 0] + pred_boxes[..., 2] / 2
    pred_y2 = pred_boxes[..., 1] + pred_boxes[..., 3] / 2

    gt_x1 = gt_boxes[..., 0] - gt_boxes[..., 2] / 2
    gt_y1 = gt_boxes[..., 1] - gt_boxes[..., 3] / 2
    gt_x2 = gt_boxes[..., 0] + gt_boxes[..., 2] / 2
    gt_y2 = gt_boxes[..., 1] + gt_boxes[..., 3] / 2

    inter_x1 = torch.max(pred_x1, gt_x1)
    inter_y1 = torch.max(pred_y1, gt_y1)
    inter_x2 = torch.min(pred_x2, gt_x2)
    inter_y2 = torch.min(pred_y2, gt_y2)

    inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)
    gt_area = (gt_x2 - gt_x1) * (gt_y2 - gt_y1)
    union_area = pred_area + gt_area - inter_area

    return inter_area / (union_area + 1e-8)


def match_predictions(
    pred_boxes: torch.Tensor,
    pred_labels: torch.Tensor,
    pred_scores: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    iou_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy per-class matching for one image.

    Returns ``(pred_is_tp [P], gt_matched [G])``. Predictions are visited in descending score order (ties
    keep their input order); each takes the unmatched same-class ground truth with the highest IoU.
    """
    pred_is_tp = torch.zeros(pred_boxes.shape[0], dtype=torch.bool)
    gt_matched = torch.zeros(gt_boxes.shape[0], dtype=torch.bool)
    if pred_boxes.shape[0] == 0 or gt_boxes.shape[0] == 0:
        return pred_is_tp, gt_matched

    iou = compute_iou_matrix(pred_boxes.cpu(), gt_boxes.cpu())
    gt_classes = gt_labels.cpu().long()
    pred_classes = pred_labels.cpu().long()
    order = torch.sort(pred_scores.cpu(), descending=True, stable=True).indices
    for pred_idx in order.tolist():
        candidates = (gt_classes == pred_classes[pred_idx]) & ~gt_matched
        if not candidates.any():
            continue
        candidate_ious = torch.where(
            candidates, iou[pred_idx], torch.full_like(iou[pred_idx], -1.0)
        )
        best_gt = int(torch.argmax(candidate_ious).item())
        if float(candidate_ious[best_gt].item()) >= iou_threshold:
            pred_is_tp[pred_idx] = True
            gt_matched[best_gt] = True
    return pred_is_tp, gt_matched


def interpolated_average_precision(is_tp: np.ndarray, total_gt: int) -> float:
    """All-point interpolated AP for predictions already sorted by descending score."""
    if total_gt <= 0:
        return float("nan")
    if is_tp.size == 0:
        return 0.0
    tp_cumsum = np.cumsum(is_tp, dtype=np.float64)
    fp_cumsum = np.cumsum(~is_tp, dtype=np.float64)
    recall = np.concatenate(([0.0], tp_cumsum / total_gt, [1.0]))
    precision = np.concatenate(([0.0], tp_cumsum / (tp_cumsum + fp_cumsum), [0.0]))
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    steps = np.where(recall[1:] != recall[:-1])[0]
    return float(np.sum((recall[steps + 1] - recall[steps]) * envelope[steps + 1]))


def detections_to_tensors(
    detections: Sequence[Mapping[str, Any]],
    device: torch.device,
    pred_label_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert ``get_detections`` dicts to ``(boxes [N, 4], labels [N], scores [N])``.

    Every detection must carry ``box`` (4 numbers), ``class`` and ``confidence``. A missing key raises
    ``KeyError`` instead of defaulting to class 0 or confidence 0.5.
    """
    boxes, labels, scores = [], [], []
    for detection in detections:
        box = detection["box"]
        if len(box) != 4:
            raise ValueError(f"Detection box must have 4 values (cx, cy, w, h), got {box!r}")
        boxes.append([float(v) for v in box])
        labels.append(
            int(detection["class"]) if pred_label_override is None else pred_label_override
        )
        scores.append(float(detection["confidence"]))
    return (
        torch.tensor(boxes, dtype=torch.float32, device=device).reshape(-1, 4),
        torch.tensor(labels, dtype=torch.long, device=device),
        torch.tensor(scores, dtype=torch.float32, device=device),
    )


def _mean_defined(values: Iterable[float]) -> float:
    defined = [v for v in values if not np.isnan(v)]
    return float(np.mean(defined)) if defined else float("nan")


class DetectionMetrics:
    """Accumulates per-class and per-condition detection TP/FP/FN for mAP and precision/recall."""

    def __init__(
        self,
        num_classes: int,
        iou_thresholds: list[float] | None = None,
        device: torch.device | None = None,
        image_size: tuple[int, int] = (640, 640),
        store_predictions: bool = True,
    ):
        """Initialize counters and optional prediction storage.

        ``store_predictions`` keeps every image's predictions and ground truth; AP and mAP need them.
        """
        self.num_classes = num_classes
        self.iou_thresholds = list(iou_thresholds or [PRIMARY_IOU])
        self.device = device or torch.device("cpu")
        self.image_size = image_size
        self.store_predictions = store_predictions
        self.reset()

    def reset(self, device: torch.device | None = None) -> None:
        """Reset all TP/FP/FN counters and stored images."""
        if device:
            self.device = device
        self.class_tp = torch.zeros(self.num_classes, dtype=torch.long, device=self.device)
        self.class_fp = torch.zeros(self.num_classes, dtype=torch.long, device=self.device)
        self.class_fn = torch.zeros(self.num_classes, dtype=torch.long, device=self.device)
        self.class_gt_counts = torch.zeros(self.num_classes, dtype=torch.long, device=self.device)

        self._images: list[_ImageRecord] = []
        self._matches: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.condition_metrics = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
        self.size_metrics = {name: {"tp": 0, "fp": 0, "fn": 0} for name in SIZE_NAMES}
        self.inference_times: list[float] = []

    def _size_names(self, boxes: torch.Tensor) -> list[str]:
        """'small', 'medium' or 'large' per box, from its normalised area in pixels."""
        areas = boxes[:, 2] * boxes[:, 3] * (self.image_size[0] * self.image_size[1])
        return [
            "small" if a < SMALL_MAX_PIXELS else "medium" if a < MEDIUM_MAX_PIXELS else "large"
            for a in areas.tolist()
        ]

    def _valid(self, labels: torch.Tensor) -> torch.Tensor:
        return (labels >= 0) & (labels < self.num_classes)

    def update(
        self,
        pred_boxes: torch.Tensor,
        pred_labels: torch.Tensor,
        pred_scores: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
        condition: str | None = None,
        iou_threshold: float = PRIMARY_IOU,
        lighting: str | None = None,
    ) -> None:
        """Add one image. An image with no predictions or no ground truth still counts.

        Precision, recall and the per-condition and per-size counts use ``iou_threshold``; AP is matched
        again at each threshold it is asked for.
        """
        if condition is None and lighting is not None:
            condition = lighting
        pred_boxes = pred_boxes.to(self.device).reshape(-1, 4)
        gt_boxes = gt_boxes.to(self.device).reshape(-1, 4)
        pred_labels = pred_labels.to(self.device).long().reshape(-1)
        pred_scores = pred_scores.to(self.device).float().reshape(-1)
        gt_labels = gt_labels.to(self.device).long().reshape(-1)
        if not (pred_boxes.shape[0] == pred_labels.shape[0] == pred_scores.shape[0]):
            raise ValueError("pred_boxes, pred_labels and pred_scores must have the same length")
        if gt_boxes.shape[0] != gt_labels.shape[0]:
            raise ValueError("gt_boxes and gt_labels must have the same length")

        valid_gt = self._valid(gt_labels)
        self.class_gt_counts += torch.bincount(gt_labels[valid_gt], minlength=self.num_classes)
        if self.store_predictions:
            self._images.append(
                _ImageRecord(
                    pred_boxes.cpu(),
                    pred_labels.cpu(),
                    pred_scores.cpu(),
                    gt_boxes.cpu(),
                    gt_labels.cpu(),
                )
            )
            self._matches.clear()

        pred_is_tp, gt_matched = match_predictions(
            pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels, iou_threshold
        )
        self._count_predictions(pred_boxes, pred_labels, pred_is_tp, condition)
        self._count_misses(gt_boxes, gt_labels, gt_matched, condition)

    def _count_predictions(self, boxes, labels, is_tp, condition) -> None:
        valid = self._valid(labels).cpu()
        rows = zip(
            labels.cpu()[valid].tolist(),
            is_tp[valid].tolist(),
            self._size_names(boxes.cpu()[valid]),
            strict=True,
        )
        for label, hit, size in rows:
            outcome = "tp" if hit else "fp"
            (self.class_tp if hit else self.class_fp)[label] += 1
            self.size_metrics[size][outcome] += 1
            if condition:
                self.condition_metrics[condition][outcome] += 1

    def _count_misses(self, boxes, labels, matched, condition) -> None:
        missed = self._valid(labels).cpu() & ~matched
        rows = zip(
            labels.cpu()[missed].tolist(), self._size_names(boxes.cpu()[missed]), strict=True
        )
        for label, size in rows:
            self.class_fn[label] += 1
            self.size_metrics[size]["fn"] += 1
            if condition:
                self.condition_metrics[condition]["fn"] += 1

    def record_image(
        self,
        detections: Sequence[Mapping[str, Any]],
        gt_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
        *,
        pred_label_override: int | None = None,
        condition: str | None = None,
        iou_threshold: float = PRIMARY_IOU,
    ) -> None:
        """Add one image from ``get_detections`` output (see ``detections_to_tensors``)."""
        pred_boxes, pred_labels, pred_scores = detections_to_tensors(
            detections, self.device, pred_label_override
        )
        self.update(
            pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels, condition, iou_threshold
        )

    def compute_precision(self, class_idx: int | None = None) -> float:
        """Precision TP/(TP+FP) for one class or overall."""
        if class_idx is None:
            tp, fp = self.class_tp.sum().item(), self.class_fp.sum().item()
        else:
            if not (0 <= class_idx < self.num_classes):
                return 0.0
            tp, fp = self.class_tp[class_idx].item(), self.class_fp[class_idx].item()
        return tp / (tp + fp) if (tp + fp) > 0 else 0.0

    def compute_recall(self, class_idx: int | None = None) -> float:
        """Recall TP/(TP+FN) for one class or overall."""
        if class_idx is None:
            tp, fn = self.class_tp.sum().item(), self.class_fn.sum().item()
        else:
            if not (0 <= class_idx < self.num_classes):
                return 0.0
            tp, fn = self.class_tp[class_idx].item(), self.class_fn[class_idx].item()
        return tp / (tp + fn) if (tp + fn) > 0 else 0.0

    def compute_f1(self, class_idx: int | None = None) -> float:
        """F1 score (harmonic mean of precision and recall) for one class or overall."""
        precision, recall = self.compute_precision(class_idx), self.compute_recall(class_idx)
        return 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    def _matched_at(self, iou_threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(labels, scores, is_tp)`` for every stored prediction, matched at ``iou_threshold``."""
        if not self.store_predictions:
            raise RuntimeError(
                "AP and mAP need the stored predictions: create DetectionMetrics with store_predictions=True"
            )
        key = round(float(iou_threshold), 6)
        if key not in self._matches:
            labels, scores, hits = [], [], []
            for image in self._images:
                is_tp, _ = match_predictions(
                    image.pred_boxes,
                    image.pred_labels,
                    image.pred_scores,
                    image.gt_boxes,
                    image.gt_labels,
                    key,
                )
                labels.append(image.pred_labels.numpy())
                scores.append(image.pred_scores.numpy())
                hits.append(is_tp.numpy())
            self._matches[key] = (
                np.concatenate(labels) if labels else np.zeros(0, dtype=np.int64),
                np.concatenate(scores) if scores else np.zeros(0, dtype=np.float32),
                np.concatenate(hits) if hits else np.zeros(0, dtype=bool),
            )
        return self._matches[key]

    def compute_ap_vectorized(self, class_idx: int, iou_threshold: float = PRIMARY_IOU) -> float:
        """AP for one class at one IoU threshold; NaN when the class has no ground truth."""
        labels, scores, hits = self._matched_at(iou_threshold)
        mine = labels == class_idx
        order = np.argsort(-scores[mine], kind="stable")
        return interpolated_average_precision(
            hits[mine][order], int(self.class_gt_counts[class_idx].item())
        )

    def _map_over(self, thresholds: Sequence[float]) -> dict[str, Any]:
        per_threshold = {
            round(float(t), 2): [
                self.compute_ap_vectorized(c, float(t)) for c in range(self.num_classes)
            ]
            for t in thresholds
        }
        means = {t: _mean_defined(aps) for t, aps in per_threshold.items()}
        first = per_threshold[round(float(thresholds[0]), 2)]
        result: dict[str, Any] = {
            # Every threshold sees the same ground truth, so either all means are defined or none are.
            "mAP": float(np.mean(list(means.values()))),
            "per_threshold": means,
            "per_class": first,
            "num_classes_evaluated": int((self.class_gt_counts > 0).sum().item()),
        }
        for t, mean in means.items():
            result[f"mAP@{t:g}"] = mean
        return result

    def compute_map_vectorized(self, iou_threshold: float | None = None) -> dict[str, Any]:
        """mAP over classes with ground truth, at ``iou_threshold`` or each configured threshold.

        ``mAP`` is the mean over the thresholds; ``per_class`` holds AP at the first threshold (NaN for a
        class with no ground truth); ``mAP@0.5`` and ``mAP@0.75`` appear when those thresholds are used.
        """
        thresholds = [iou_threshold] if iou_threshold is not None else self.iou_thresholds
        return self._map_over(thresholds)

    def compute_coco_map(self) -> dict[str, Any]:
        """COCO-style mAP at 0.5, 0.75, and [0.5:0.95] with per-threshold and per-class AP."""
        result = self._map_over(COCO_IOU_THRESHOLDS)
        return {
            "mAP@0.5": result["mAP@0.5"],
            "mAP@0.75": result["mAP@0.75"],
            "mAP@[0.5:0.95]": result["mAP"],
            "per_threshold": result["per_threshold"],
            "per_class": result["per_class"],
            "num_classes_evaluated": result["num_classes_evaluated"],
        }

    def summary(self) -> dict[str, float]:
        """Metrics reported by validation and the benchmark script.

        ``map`` is mAP@0.5, the value used to choose the best checkpoint. mAP values are NaN when no image
        had ground truth.
        """
        at_primary = self.compute_map_vectorized(PRIMARY_IOU)
        at_strict = self.compute_map_vectorized(STRICT_IOU)
        return {
            "map": at_primary["mAP"],
            "map_50": at_primary["mAP"],
            "map_75": at_strict["mAP"],
            "precision": self.compute_precision(),
            "recall": self.compute_recall(),
            "f1": self.compute_f1(),
            "num_classes_evaluated": float(at_primary["num_classes_evaluated"]),
        }

    def get_metrics_by_condition(self) -> dict[str, dict[str, float]]:
        """Precision, recall, F1 per condition (e.g. lighting or impairment)."""
        return {condition: _prf(counts) for condition, counts in self.condition_metrics.items()}

    def get_metrics_by_size(self) -> dict[str, dict[str, float]]:
        """Precision, recall, F1 for small/medium/large object sizes."""
        return {size: _prf(counts) for size, counts in self.size_metrics.items()}

    def record_inference_time(self, time_ms: float) -> None:
        """Append one inference latency sample (ms) for later stats."""
        self.inference_times.append(time_ms)

    def get_latency_stats(self) -> dict[str, float]:
        """Return mean, median, min, max, std, p95, p99 of recorded inference times (ms)."""
        if not self.inference_times:
            return {
                k: 0.0
                for k in ["mean_ms", "median_ms", "min_ms", "max_ms", "std_ms", "p95_ms", "p99_ms"]
            }
        times = np.array(self.inference_times)
        return {
            "mean_ms": float(np.mean(times)),
            "median_ms": float(np.median(times)),
            "min_ms": float(np.min(times)),
            "max_ms": float(np.max(times)),
            "std_ms": float(np.std(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)),
        }

    def reset_latency(self) -> None:
        """Clear recorded inference times."""
        self.inference_times = []

    def compute_ap(self, class_idx: int, iou_threshold: float = PRIMARY_IOU) -> float:
        """Average precision for one class; delegates to compute_ap_vectorized."""
        return self.compute_ap_vectorized(class_idx, iou_threshold)

    def compute_map(self, iou_threshold: float | None = None) -> dict[str, Any]:
        """Mean average precision; delegates to compute_map_vectorized."""
        return self.compute_map_vectorized(iou_threshold)

    def get_per_class_metrics(self) -> dict[int, dict[str, float]]:
        """Precision, recall, F1, and AP per class index."""
        results = {}
        for class_idx in range(self.num_classes):
            results[class_idx] = {
                "precision": self.compute_precision(class_idx),
                "recall": self.compute_recall(class_idx),
                "f1": self.compute_f1(class_idx),
                "ap": self.compute_ap(class_idx),
            }
        return results

    def get_lighting_metrics(self) -> dict[str, dict[str, float]]:
        """Alias for get_metrics_by_condition (lighting/condition stratification)."""
        return self.get_metrics_by_condition()

    def compute_map_coco(self) -> dict[str, Any]:
        """COCO-style mAP dict; delegates to compute_coco_map."""
        return self.compute_coco_map()


def _prf(counts: Mapping[str, int]) -> dict[str, float]:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}
