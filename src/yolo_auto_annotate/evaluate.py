"""Evaluate exported LabelMe JSON predictions against ground-truth LabelMe JSON.

Metrics (computed on rasterized masks, one-to-one greedy matching per image and
class, matched when mask IoU >= ``iou_threshold``):

* precision = TP / (TP + FP)
* recall    = TP / (TP + FN)
* F1        = harmonic mean of precision and recall
* mask IoU  = mean IoU over matched pairs (``mask_iou_over_gt`` divides the
  same IoU sum by all ground-truth objects, so misses count as zero)
* failed cases: false positives, false negatives, missing prediction files,
  corrupt/failed images from the run, size mismatches and unreadable GT/pred
  files.

Ground truth layout: one LabelMe JSON per image, mirroring the image folder
(``<gt_dir>/<rel image path without extension>.json``). Shapes may be
``rectangle`` or ``polygon``; the compare is always mask-to-mask.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from .report import STATUS_FAILED, STATUS_SKIPPED_CORRUPT, ImageResult

EVALUATION_DIRNAME = "evaluation"
METRICS_FILENAME = "metrics.json"
PER_IMAGE_FILENAME = "per_image.csv"
PER_CLASS_FILENAME = "per_class.csv"
FAILED_CASES_FILENAME = "failed_cases.csv"

FAILED_CASES_COLUMNS = [
    "image",
    "kind",
    "label",
    "best_iou",
    "related_label",
    "detail",
    "json_path",
]
PER_IMAGE_COLUMNS = [
    "image",
    "status",
    "gt_objects",
    "pred_objects",
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "mask_iou",
    "note",
]
PER_CLASS_COLUMNS = [
    "label",
    "gt_objects",
    "pred_objects",
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "f1",
    "mask_iou",
    "mask_iou_over_gt",
]

_KIND_RUN_FAILED = "run_failed"
_KIND_CORRUPT = "corrupt_image"
_KIND_MISSING_PREDICTION = "missing_prediction"
_KIND_FALSE_POSITIVE = "false_positive"
_KIND_FALSE_NEGATIVE = "false_negative"
_KIND_SIZE_MISMATCH = "size_mismatch"
_KIND_GT_ERROR = "gt_error"
_KIND_PRED_ERROR = "pred_error"
_KIND_UNSUPPORTED_SHAPE = "unsupported_shape"


@dataclass(frozen=True)
class EvalShape:
    """One rectangle/polygon in pixel coordinates."""

    label: str
    shape_type: str
    points: tuple[tuple[float, float], ...]
    mask: Any = field(default=None, compare=False, repr=False)


@dataclass
class FailedCase:
    """One row of ``failed_cases.csv``."""

    image: str
    kind: str
    label: str = ""
    best_iou: float | None = None
    related_label: str = ""
    detail: str = ""
    json_path: str = ""


@dataclass
class EvaluationResult:
    metrics: dict[str, Any]
    metrics_path: Path
    per_image_path: Path
    per_class_path: Path
    failed_cases_path: Path
    failed_cases: list[FailedCase] = field(default_factory=list)
    per_image: list[dict[str, Any]] = field(default_factory=list)
    per_class: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _Counts:
    gt: int = 0
    pred: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    iou_sum: float = 0.0


@dataclass
class MatchOutcome:
    matches: list[tuple[int, int, float]]  # (pred index, gt index, iou)
    unmatched_preds: list[int]
    unmatched_gts: list[int]
    iou_matrix: list[list[float]]


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def rasterize_shape(shape: EvalShape, width: int, height: int) -> np.ndarray:
    """Rasterize a rectangle/polygon to a boolean mask at image resolution."""
    canvas = Image.new("1", (width, height), 0)
    if width <= 0 or height <= 0:
        return np.zeros((max(height, 0), max(width, 0)), dtype=bool)
    points = list(shape.points)
    polygon: list[tuple[float, float]] = []
    if shape.shape_type == "rectangle":
        if len(points) >= 2:
            (x1, y1), (x2, y2) = points[0], points[1]
            left, right = sorted((float(x1), float(x2)))
            top, bottom = sorted((float(y1), float(y2)))
            # A zero-width/height rectangle has zero area -> empty mask.
            if right > left and bottom > top:
                polygon = [(left, top), (right, top), (right, bottom), (left, bottom)]
    elif shape.shape_type == "polygon":
        if len(points) >= 3:
            polygon = [(float(x), float(y)) for x, y in points]
    if polygon:
        ImageDraw.Draw(canvas).polygon(polygon, fill=1)
    return np.asarray(canvas, dtype=bool)


def iou_from_masks(first: np.ndarray, second: np.ndarray) -> float:
    """Intersection over union of two boolean masks (0 for two empty masks)."""
    union = int(np.count_nonzero(first | second))
    if union == 0:
        return 0.0
    intersection = int(np.count_nonzero(first & second))
    return intersection / union


def _attach_masks(shapes: Sequence[EvalShape], width: int, height: int) -> list[EvalShape]:
    return [replace(shape, mask=rasterize_shape(shape, width, height)) for shape in shapes]


# ---------------------------------------------------------------------------
# LabelMe loading
# ---------------------------------------------------------------------------


def _load_annotation(
    path: Path,
) -> tuple[list[EvalShape], int, int, list[str]]:
    """Read a LabelMe JSON file and return ``(shapes, width, height, skipped)``.

    Raises ``ValueError`` for unreadable / non-LabelMe / malformed files.
    Shapes with an unsupported ``shape_type`` are listed in ``skipped``.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read LabelMe JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("not a LabelMe JSON object")
    raw_shapes = data.get("shapes")
    if not isinstance(raw_shapes, list):
        raise ValueError("missing 'shapes' list")
    width = data.get("imageWidth")
    height = data.get("imageHeight")
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError(f"invalid or missing imageWidth: {width!r}")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError(f"invalid or missing imageHeight: {height!r}")

    shapes: list[EvalShape] = []
    skipped: list[str] = []
    for raw in raw_shapes:
        if not isinstance(raw, Mapping):
            skipped.append("invalid shape entry")
            continue
        label = raw.get("label")
        shape_type = raw.get("shape_type")
        if not isinstance(label, str) or not label.strip():
            skipped.append("missing label")
            continue
        if shape_type not in ("rectangle", "polygon"):
            skipped.append(str(shape_type))
            continue
        raw_points = raw.get("points")
        if not isinstance(raw_points, list):
            skipped.append(f"{shape_type} without points")
            continue
        points: list[tuple[float, float]] = []
        bad_points = False
        for point in raw_points:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                skipped.append(f"{shape_type} with invalid point")
                bad_points = True
                break
            try:
                x, y = float(point[0]), float(point[1])
            except (TypeError, ValueError):
                skipped.append(f"{shape_type} with non-numeric point")
                bad_points = True
                break
            if not (np.isfinite(x) and np.isfinite(y)):
                skipped.append(f"{shape_type} with non-finite point")
                bad_points = True
                break
            points.append((x, y))
        if bad_points:
            continue
        if shape_type == "rectangle":
            if len(points) < 2:
                skipped.append("rectangle with fewer than 2 points")
                continue
            points = points[:2]
        elif len(points) < 3:
            skipped.append("polygon with fewer than 3 points")
            continue
        shapes.append(EvalShape(label=label, shape_type=shape_type, points=tuple(points)))
    return shapes, width, height, skipped


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def match_objects(
    preds: Sequence[EvalShape], gts: Sequence[EvalShape], iou_threshold: float
) -> MatchOutcome:
    """Greedy one-to-one matching of predictions to GT of the same class.

    Candidate pairs with mask IoU >= ``iou_threshold`` are accepted from the
    highest IoU down; each prediction and each GT can be matched only once.
    """
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold}")
    matrix = [
        [iou_from_masks(pred.mask, gt.mask) for gt in gts]
        for pred in preds
    ]
    candidates: list[tuple[float, int, int]] = []
    for pi, pred in enumerate(preds):
        for gi, gt in enumerate(gts):
            if pred.label != gt.label:
                continue
            iou = matrix[pi][gi]
            if iou >= iou_threshold and iou > 0.0:
                candidates.append((iou, pi, gi))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    matched_preds: set[int] = set()
    matched_gts: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for iou, pi, gi in candidates:
        if pi in matched_preds or gi in matched_gts:
            continue
        matched_preds.add(pi)
        matched_gts.add(gi)
        matches.append((pi, gi, iou))

    return MatchOutcome(
        matches=matches,
        unmatched_preds=[i for i in range(len(preds)) if i not in matched_preds],
        unmatched_gts=[i for i in range(len(gts)) if i not in matched_gts],
        iou_matrix=matrix,
    )


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def _summary_dict(counts: _Counts) -> dict[str, Any]:
    tp, fp, fn = counts.tp, counts.fp, counts.fn
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    mask_iou = counts.iou_sum / tp if tp > 0 else None
    mask_iou_over_gt = counts.iou_sum / (tp + fn) if (tp + fn) > 0 else None
    return {
        "gt_objects": counts.gt,
        "pred_objects": counts.pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mask_iou": mask_iou,
        "mask_iou_over_gt": mask_iou_over_gt,
    }


def _fmt(value: float | None, digits: int = 4) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _fmt_iou(value: float | None, digits: int = 3) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_csv_atomic(path: Path, columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _failed_case_row(case: FailedCase) -> list[Any]:
    return [
        case.image,
        case.kind,
        case.label,
        _fmt_iou(case.best_iou),
        case.related_label,
        case.detail,
        case.json_path,
    ]


def _per_image_row(row: Mapping[str, Any]) -> list[Any]:
    return [
        row["image"],
        row["status"],
        "" if row["gt_objects"] is None else row["gt_objects"],
        "" if row["pred_objects"] is None else row["pred_objects"],
        "" if row["tp"] is None else row["tp"],
        "" if row["fp"] is None else row["fp"],
        "" if row["fn"] is None else row["fn"],
        _fmt(row["precision"]),
        _fmt(row["recall"]),
        _fmt(row["mask_iou"]),
        row["note"],
    ]


def _per_class_row(row: Mapping[str, Any]) -> list[Any]:
    return [
        row["label"],
        row["gt_objects"],
        row["pred_objects"],
        row["tp"],
        row["fp"],
        row["fn"],
        _fmt(row["precision"]),
        _fmt(row["recall"]),
        _fmt(row["f1"]),
        _fmt(row["mask_iou"]),
        _fmt(row["mask_iou_over_gt"]),
    ]


# ---------------------------------------------------------------------------
# Main evaluation entry point
# ---------------------------------------------------------------------------


def evaluate_predictions(
    *,
    image_dir: str | Path,
    gt_dir: str | Path,
    predictions: Mapping[str, str | os.PathLike[str]],
    results: Sequence[ImageResult],
    output_dir: str | Path,
    iou_threshold: float = 0.5,
    echo: Callable[[str], None] | None = None,
) -> EvaluationResult:
    """Compare ``predictions`` (relative image path -> LabelMe JSON) to GT.

    Writes ``<output_dir>/evaluation/{metrics.json,per_image.csv,per_class.csv,
    failed_cases.csv}`` atomically. Never raises for bad individual JSON files,
    missing predictions or corrupt images; those become failed-case rows.
    """
    if not 0.0 < float(iou_threshold) <= 1.0:
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold}")
    gt_root = Path(gt_dir)
    if not gt_root.exists():
        raise FileNotFoundError(f"ground-truth folder does not exist: {gt_root}")
    if not gt_root.is_dir():
        raise NotADirectoryError(f"ground-truth path is not a folder: {gt_root}")

    eval_dir = Path(output_dir) / EVALUATION_DIRNAME
    eval_dir.mkdir(parents=True, exist_ok=True)
    threshold = float(iou_threshold)

    failed: list[FailedCase] = []
    run_failures: dict[str, FailedCase] = {}
    per_image: list[dict[str, Any]] = []
    per_class_counts: dict[str, _Counts] = {}
    overall = _Counts()
    evaluated = no_gt = missing_predictions = errors = 0

    def class_counts(label: str) -> _Counts:
        return per_class_counts.setdefault(label, _Counts())

    # Run-level failures are always listed (even if the image has no GT file).
    # They are already failed cases, so they are not also counted as missing
    # predictions / false negatives in the metrics below.
    for result in results:
        case: FailedCase | None = None
        if result.status == STATUS_FAILED:
            case = FailedCase(
                image=result.image,
                kind=_KIND_RUN_FAILED,
                detail=result.error or "image processing failed",
                json_path=result.json_path,
            )
        elif result.status == STATUS_SKIPPED_CORRUPT:
            case = FailedCase(
                image=result.image,
                kind=_KIND_CORRUPT,
                detail=result.error or "could not decode image",
            )
        if case is not None:
            failed.append(case)
            run_failures[result.image] = case

    for rel, pred_path_raw in predictions.items():
        pred_path = Path(pred_path_raw)
        gt_path = gt_root / Path(rel).with_suffix(".json")

        if rel in run_failures:
            case = run_failures[rel]
            per_image.append(
                {
                    "image": rel,
                    "status": case.kind,
                    "gt_objects": None,
                    "pred_objects": None,
                    "tp": None,
                    "fp": None,
                    "fn": None,
                    "precision": None,
                    "recall": None,
                    "mask_iou": None,
                    "note": f"not evaluated: {case.detail}",
                }
            )
            continue

        if not gt_path.is_file():
            no_gt += 1
            per_image.append(
                {
                    "image": rel,
                    "status": "no_gt",
                    "gt_objects": None,
                    "pred_objects": None,
                    "tp": None,
                    "fp": None,
                    "fn": None,
                    "precision": None,
                    "recall": None,
                    "mask_iou": None,
                    "note": "no ground-truth JSON",
                }
            )
            continue

        # --- ground truth -------------------------------------------------
        try:
            gts_raw, gt_w, gt_h, gt_skipped = _load_annotation(gt_path)
        except ValueError as exc:
            errors += 1
            failed.append(
                FailedCase(
                    image=rel,
                    kind=_KIND_GT_ERROR,
                    detail=str(exc),
                    json_path=str(gt_path),
                )
            )
            per_image.append(
                {
                    "image": rel,
                    "status": "gt_error",
                    "gt_objects": None,
                    "pred_objects": None,
                    "tp": None,
                    "fp": None,
                    "fn": None,
                    "precision": None,
                    "recall": None,
                    "mask_iou": None,
                    "note": str(exc),
                }
            )
            continue
        if gt_skipped:
            failed.append(
                FailedCase(
                    image=rel,
                    kind=_KIND_UNSUPPORTED_SHAPE,
                    detail=(
                        f"ignored {len(gt_skipped)} unsupported ground-truth shape(s): "
                        + ", ".join(sorted(set(gt_skipped)))
                    ),
                    json_path=str(gt_path),
                )
            )

        # --- prediction file missing: every GT object is a false negative ---
        if not pred_path.is_file():
            missing_predictions += 1
            overall.gt += len(gts_raw)
            overall.fn += len(gts_raw)
            for gt in gts_raw:
                class_counts(gt.label).gt += 1
                class_counts(gt.label).fn += 1
            detail = (
                f"{len(gts_raw)} ground-truth object(s); prediction JSON not found: {pred_path}"
            )
            failed.append(
                FailedCase(
                    image=rel,
                    kind=_KIND_MISSING_PREDICTION,
                    detail=detail,
                    json_path=str(pred_path),
                )
            )
            per_image.append(
                {
                    "image": rel,
                    "status": "missing_prediction",
                    "gt_objects": len(gts_raw),
                    "pred_objects": 0,
                    "tp": 0,
                    "fp": 0,
                    "fn": len(gts_raw),
                    "precision": None,
                    "recall": 0.0 if gts_raw else None,
                    "mask_iou": None,
                    "note": detail,
                }
            )
            continue

        # --- prediction JSON ----------------------------------------------
        try:
            preds_raw, pred_w, pred_h, pred_skipped = _load_annotation(pred_path)
        except ValueError as exc:
            errors += 1
            failed.append(
                FailedCase(
                    image=rel,
                    kind=_KIND_PRED_ERROR,
                    detail=str(exc),
                    json_path=str(pred_path),
                )
            )
            per_image.append(
                {
                    "image": rel,
                    "status": "pred_error",
                    "gt_objects": None,
                    "pred_objects": None,
                    "tp": None,
                    "fp": None,
                    "fn": None,
                    "precision": None,
                    "recall": None,
                    "mask_iou": None,
                    "note": str(exc),
                }
            )
            continue
        if pred_skipped:
            failed.append(
                FailedCase(
                    image=rel,
                    kind=_KIND_UNSUPPORTED_SHAPE,
                    detail=(
                        f"ignored {len(pred_skipped)} unsupported prediction shape(s): "
                        + ", ".join(sorted(set(pred_skipped)))
                    ),
                    json_path=str(pred_path),
                )
            )
        if (pred_w, pred_h) != (gt_w, gt_h):
            errors += 1
            detail = (
                f"prediction is {pred_w}x{pred_h} but ground truth is {gt_w}x{gt_h}; "
                "image not evaluated"
            )
            failed.append(
                FailedCase(
                    image=rel,
                    kind=_KIND_SIZE_MISMATCH,
                    detail=detail,
                    json_path=str(pred_path),
                    related_label="",
                )
            )
            per_image.append(
                {
                    "image": rel,
                    "status": "size_mismatch",
                    "gt_objects": None,
                    "pred_objects": None,
                    "tp": None,
                    "fp": None,
                    "fn": None,
                    "precision": None,
                    "recall": None,
                    "mask_iou": None,
                    "note": detail,
                }
            )
            continue

        # --- mask matching -------------------------------------------------
        preds = _attach_masks(preds_raw, pred_w, pred_h)
        gts = _attach_masks(gts_raw, gt_w, gt_h)
        outcome = match_objects(preds, gts, threshold)
        matrix = outcome.iou_matrix
        evaluated += 1

        tp = len(outcome.matches)
        fp = len(outcome.unmatched_preds)
        fn = len(outcome.unmatched_gts)
        iou_sum = sum(iou for _, _, iou in outcome.matches)

        overall.pred += len(preds)
        overall.gt += len(gts)
        overall.tp += tp
        overall.fp += fp
        overall.fn += fn
        overall.iou_sum += iou_sum
        for pred in preds:
            class_counts(pred.label).pred += 1
        for gt in gts:
            class_counts(gt.label).gt += 1
        for pi, gi, iou in outcome.matches:
            cc = class_counts(preds[pi].label)
            cc.tp += 1
            cc.iou_sum += iou
        for pi in outcome.unmatched_preds:
            class_counts(preds[pi].label).fp += 1
        for gi in outcome.unmatched_gts:
            class_counts(gts[gi].label).fn += 1

        # --- failed cases (false positives / false negatives) --------------
        for pi in outcome.unmatched_preds:
            pred = preds[pi]
            same = [
                (matrix[pi][gi], gts[gi].label)
                for gi in range(len(gts))
                if gts[gi].label == pred.label
            ]
            any_class = [(matrix[pi][gi], gts[gi].label, gi) for gi in range(len(gts))]
            best_same_iou: float | None = None
            if same:
                best_same_iou = max(iou for iou, _ in same)
                detail = f"best same-class IoU {best_same_iou:.3f} < {threshold:.2f}"
            else:
                detail = f"no ground-truth object of class '{pred.label}'"
            related_label = ""
            if any_class:
                best_any_iou, best_any_label, _ = max(
                    any_class, key=lambda item: (item[0], item[1])
                )
                if best_any_iou > 0.0:
                    related_label = best_any_label
                if best_any_label != pred.label and best_any_iou >= threshold:
                    detail += (
                        f"; overlaps ground-truth '{best_any_label}' at IoU "
                        f"{best_any_iou:.3f} (possible class mismatch)"
                    )
            failed.append(
                FailedCase(
                    image=rel,
                    kind=_KIND_FALSE_POSITIVE,
                    label=pred.label,
                    best_iou=best_same_iou,
                    related_label=related_label,
                    detail=detail,
                    json_path=str(pred_path),
                )
            )

        for gi in outcome.unmatched_gts:
            gt = gts[gi]
            same = [
                (matrix[pi][gi], preds[pi].label)
                for pi in range(len(preds))
                if preds[pi].label == gt.label
            ]
            any_class = [(matrix[pi][gi], preds[pi].label, pi) for pi in range(len(preds))]
            best_same_iou = None
            if same:
                best_same_iou = max(iou for iou, _ in same)
                detail = f"best same-class IoU {best_same_iou:.3f} < {threshold:.2f}"
            else:
                detail = f"no prediction of class '{gt.label}'"
            related_label = ""
            if any_class:
                best_any_iou, best_any_label, _ = max(
                    any_class, key=lambda item: (item[0], item[1])
                )
                if best_any_iou > 0.0:
                    related_label = best_any_label
                if best_any_label != gt.label and best_any_iou >= threshold:
                    detail += (
                        f"; overlaps prediction '{best_any_label}' at IoU "
                        f"{best_any_iou:.3f} (possible class mismatch)"
                    )
            failed.append(
                FailedCase(
                    image=rel,
                    kind=_KIND_FALSE_NEGATIVE,
                    label=gt.label,
                    best_iou=best_same_iou,
                    related_label=related_label,
                    detail=detail,
                    json_path=str(gt_path),
                )
            )

        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        recall = tp / (tp + fn) if (tp + fn) > 0 else None
        per_image.append(
            {
                "image": rel,
                "status": "evaluated",
                "gt_objects": len(gts),
                "pred_objects": len(preds),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "mask_iou": iou_sum / tp if tp > 0 else None,
                "note": "",
            }
        )

    # --- GT files that do not correspond to any discovered image -----------
    known_stems = {Path(rel).with_suffix("").as_posix().lower() for rel in predictions}
    gt_without_image = 0
    for gt_file in gt_root.rglob("*.json"):
        if not gt_file.is_file():
            continue
        stem = gt_file.relative_to(gt_root).with_suffix("").as_posix().lower()
        if stem not in known_stems:
            gt_without_image += 1

    per_class: list[dict[str, Any]] = []
    for label in sorted(per_class_counts):
        summary = _summary_dict(per_class_counts[label])
        per_class.append({"label": label, **summary})

    overall_summary = _summary_dict(overall)
    overall_summary["failed_cases"] = len(failed)
    failed_counts = Counter(case.kind for case in failed)

    metrics: dict[str, Any] = {
        "version": 1,
        "iou_threshold": threshold,
        "images": {
            "total": len(results),
            "with_predictions": len(predictions),
            "evaluated": evaluated,
            "without_gt": no_gt,
            "missing_predictions": missing_predictions,
            "errors": errors,
            "gt_without_image": gt_without_image,
        },
        "overall": overall_summary,
        "per_class": {row["label"]: {k: v for k, v in row.items() if k != "label"} for row in per_class},
        "failed_cases": {
            "total": len(failed),
            "counts": dict(sorted(failed_counts.items())),
        },
    }

    metrics_path = eval_dir / METRICS_FILENAME
    per_image_path = eval_dir / PER_IMAGE_FILENAME
    per_class_path = eval_dir / PER_CLASS_FILENAME
    failed_cases_path = eval_dir / FAILED_CASES_FILENAME

    _write_text_atomic(metrics_path, json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    _write_csv_atomic(per_image_path, PER_IMAGE_COLUMNS, [_per_image_row(row) for row in per_image])
    _write_csv_atomic(per_class_path, PER_CLASS_COLUMNS, [_per_class_row(row) for row in per_class])
    _write_csv_atomic(
        failed_cases_path, FAILED_CASES_COLUMNS, [_failed_case_row(case) for case in failed]
    )

    if echo is not None and failed:
        for case in failed[:5]:
            prefix = f"{case.image}: {case.kind}"
            if case.label:
                prefix += f" [{case.label}]"
            echo(f"[eval] {prefix} - {case.detail}")
        if len(failed) > 5:
            echo(f"[eval] ... and {len(failed) - 5} more failed case(s) in {failed_cases_path}")

    return EvaluationResult(
        metrics=metrics,
        metrics_path=metrics_path,
        per_image_path=per_image_path,
        per_class_path=per_class_path,
        failed_cases_path=failed_cases_path,
        failed_cases=failed,
        per_image=per_image,
        per_class=per_class,
    )
