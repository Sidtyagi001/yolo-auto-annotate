"""Tests for evaluation against LabelMe ground truth (v2): IoU, P/R, failed cases."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from yolo_auto_annotate.evaluate import (
    FAILED_CASES_COLUMNS,
    FAILED_CASES_FILENAME,
    METRICS_FILENAME,
    PER_CLASS_COLUMNS,
    PER_CLASS_FILENAME,
    PER_IMAGE_COLUMNS,
    PER_IMAGE_FILENAME,
    EvalShape,
    evaluate_predictions,
    iou_from_masks,
    match_objects,
    rasterize_shape,
)
from yolo_auto_annotate.report import (
    STATUS_FAILED,
    STATUS_PROCESSED,
    STATUS_SKIPPED_CORRUPT,
    ImageResult,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _shape(label: str, points, shape_type: str = "polygon") -> dict:
    return {
        "label": label,
        "points": [[float(x), float(y)] for x, y in points],
        "group_id": None,
        "description": "",
        "shape_type": shape_type,
        "flags": {},
    }


def _rect(label: str, x1: float, y1: float, x2: float, y2: float) -> dict:
    return _shape(label, [(x1, y1), (x2, y2)], "rectangle")


def _square(label: str, x1: float, y1: float, x2: float, y2: float) -> dict:
    return _shape(label, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)], "polygon")


def _write_labelme(path: Path, shapes: list[dict], width: int = 100, height: int = 80) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": "5.8.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": f"../images/{path.stem}.jpg",
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _processed(*names: str) -> list[ImageResult]:
    return [ImageResult(image=name, status=STATUS_PROCESSED) for name in names]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _evaluate(tmp_path: Path, *, gt: dict[str, list[dict]], pred: dict[str, list[dict]], results=None, **kwargs):
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    for rel, shapes in gt.items():
        _write_labelme(gt_dir / Path(rel).with_suffix(".json"), shapes)
    predictions: dict[str, str] = {}
    for rel, shapes in pred.items():
        target = pred_dir / Path(rel).with_suffix(".json")
        _write_labelme(target, shapes)
        predictions[rel] = str(target)
    if results is None:
        results = _processed(*pred.keys(), *(name for name in gt if name not in pred))
    messages: list[str] = []
    result = evaluate_predictions(
        image_dir=tmp_path / "images",
        gt_dir=gt_dir,
        predictions=predictions,
        results=results,
        output_dir=tmp_path / "out",
        echo=messages.append,
        **kwargs,
    )
    return result, messages


# ---------------------------------------------------------------------------
# Geometry + matching building blocks
# ---------------------------------------------------------------------------


def test_rasterize_rectangle_and_polygon_and_iou():
    rect = EvalShape("a", "rectangle", ((2, 2), (10, 10)))
    poly = EvalShape("a", "polygon", ((2, 2), (10, 2), (10, 10), (2, 10)))
    mask_rect = rasterize_shape(rect, 20, 20)
    mask_poly = rasterize_shape(poly, 20, 20)
    assert mask_rect.dtype == bool and mask_rect.shape == (20, 20)
    assert int(mask_rect.sum()) == 81 and int(mask_poly.sum()) == 81
    assert np.array_equal(mask_rect, mask_poly)
    assert iou_from_masks(mask_rect, mask_poly) == 1.0

    # Reversed rectangle corners are normalised; out-of-image coords are clipped.
    reversed_rect = EvalShape("a", "rectangle", ((10, 10), (2, 2)))
    assert np.array_equal(rasterize_shape(reversed_rect, 20, 20), mask_rect)
    clipped = rasterize_shape(EvalShape("a", "rectangle", ((15, 15), (50, 50))), 20, 20)
    assert int(clipped.sum()) == 25  # PIL clips to the 20x20 canvas: pixels 15..19
    # Degenerate shapes rasterize to empty masks.
    assert not rasterize_shape(EvalShape("a", "polygon", ((1, 1), (5, 5))), 20, 20).any()
    assert not rasterize_shape(EvalShape("a", "rectangle", ((5, 5), (5, 9))), 20, 20).any()

    a = np.array([1, 1, 0, 0], dtype=bool)
    b = np.array([1, 0, 1, 0], dtype=bool)
    assert iou_from_masks(a, b) == pytest.approx(1 / 3)
    assert iou_from_masks(a, ~a) == 0.0
    empty = np.zeros(4, dtype=bool)
    assert iou_from_masks(empty, empty) == 0.0  # two empty masks -> 0, not 1
    assert iou_from_masks(a, a) == 1.0


def _masked(label: str, mask) -> EvalShape:
    return EvalShape(label=label, shape_type="polygon", points=(), mask=np.array(mask, dtype=bool))


def test_match_objects_greedy_one_to_one_by_class_and_iou_threshold():
    A, B, C, D = (1, 1, 0, 0), (0, 1, 1, 0), (0, 0, 1, 1), (1, 0, 0, 0)
    preds = [_masked("person", A), _masked("person", A), _masked("car", C)]
    gts = [_masked("person", A), _masked("person", B), _masked("car", C)]

    outcome = match_objects(preds, gts, 0.5)
    # The second identical person prediction cannot match the same GT twice.
    assert sorted(outcome.matches, key=lambda m: m[0]) == [(0, 0, 1.0), (2, 2, 1.0)]
    assert outcome.unmatched_preds == [1]
    assert outcome.unmatched_gts == [1]
    # Full IoU matrix is exposed for failure diagnostics (3 preds x 3 gts).
    assert outcome.iou_matrix[0][1] == pytest.approx(1 / 3)
    assert outcome.iou_matrix[1][0] == 1.0 and outcome.iou_matrix[1][1] == pytest.approx(1 / 3)
    assert outcome.iou_matrix[2][2] == 1.0 and outcome.iou_matrix[2][0] == 0.0

    # A lower threshold accepts the partial overlap.
    loose = match_objects(preds, gts, 0.3)
    assert sorted(loose.matches, key=lambda m: m[0]) == [
        (0, 0, 1.0), (1, 1, pytest.approx(1 / 3)), (2, 2, 1.0),
    ]
    assert loose.unmatched_preds == [] and loose.unmatched_gts == []

    # Classes are matched independently.
    truck = [_masked("person", A), _masked("person", A), _masked("truck", C)]
    by_class = match_objects(truck, gts, 0.5)
    assert by_class.matches == [(0, 0, 1.0)]
    assert by_class.unmatched_preds == [1, 2] and by_class.unmatched_gts == [1, 2]

    # Exact threshold counts as a match (>=).
    exact = match_objects([_masked("x", D)], [_masked("x", D)], 1.0)
    assert exact.matches == [(0, 0, 1.0)]


def test_match_objects_is_greedy_highest_iou_first():
    # p0 overlaps g0 (0.667) more than g1 (0.5); p1 overlaps g0 (0.667) but g1 only 0.25.
    p0, p1 = [0, 1, 1, 0], [1, 1, 0, 0]
    g0, g1 = [1, 1, 1, 0], [0, 1, 1, 1]
    outcome = match_objects(
        [_masked("x", p0), _masked("x", p1)], [_masked("x", g0), _masked("x", g1)], 0.5
    )
    assert [(pi, gi) for pi, gi, _ in outcome.matches] == [(0, 0)]
    assert outcome.matches[0][2] == pytest.approx(2 / 3)
    assert outcome.unmatched_preds == [1] and outcome.unmatched_gts == [1]


def test_match_objects_rejects_invalid_threshold():
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="iou_threshold"):
            match_objects([], [], bad)


# ---------------------------------------------------------------------------
# End-to-end evaluation
# ---------------------------------------------------------------------------


def test_perfect_match_writes_all_reports(tmp_path: Path):
    shapes_gt = [
        _rect("person", 10, 10, 50, 40),
        _shape("car", [(60, 10), (90, 10), (90, 60), (60, 60)]),
    ]
    shapes_pred = [
        _square("person", 10, 10, 50, 40),  # polygon and rectangle compare as masks
        _shape("car", [(60, 10), (90, 10), (90, 60), (60, 60)]),
    ]
    result, messages = _evaluate(tmp_path, gt={"a.jpg": shapes_gt}, pred={"a.jpg": shapes_pred})

    eval_dir = tmp_path / "out" / "evaluation"
    assert result.metrics_path == eval_dir / METRICS_FILENAME
    assert result.per_image_path == eval_dir / PER_IMAGE_FILENAME
    assert result.per_class_path == eval_dir / PER_CLASS_FILENAME
    assert result.failed_cases_path == eval_dir / FAILED_CASES_FILENAME
    assert sorted(p.name for p in eval_dir.iterdir()) == sorted(
        [METRICS_FILENAME, PER_IMAGE_FILENAME, PER_CLASS_FILENAME, FAILED_CASES_FILENAME]
    )
    assert messages == []  # no failed cases -> no noisy echo lines

    overall = result.metrics["overall"]
    assert overall["gt_objects"] == 2 and overall["pred_objects"] == 2
    assert (overall["tp"], overall["fp"], overall["fn"]) == (2, 0, 0)
    assert overall["precision"] == 1.0 and overall["recall"] == 1.0 and overall["f1"] == 1.0
    assert overall["mask_iou"] == 1.0 and overall["mask_iou_over_gt"] == 1.0
    assert overall["failed_cases"] == 0

    metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert metrics == result.metrics
    assert metrics["version"] == 1 and metrics["iou_threshold"] == 0.5
    assert metrics["images"] == {
        "total": 1,
        "with_predictions": 1,
        "evaluated": 1,
        "without_gt": 0,
        "missing_predictions": 0,
        "errors": 0,
        "gt_without_image": 0,
    }
    assert metrics["failed_cases"] == {"total": 0, "counts": {}}
    assert set(metrics["per_class"]) == {"person", "car"}
    assert metrics["per_class"]["person"]["precision"] == 1.0
    assert metrics["per_class"]["car"]["mask_iou"] == 1.0

    with open(result.per_image_path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == PER_IMAGE_COLUMNS
        rows = list(reader)
    assert rows == [
        {
            "image": "a.jpg", "status": "evaluated", "gt_objects": "2", "pred_objects": "2",
            "tp": "2", "fp": "0", "fn": "0", "precision": "1.0000", "recall": "1.0000",
            "mask_iou": "1.0000", "note": "",
        }
    ]

    with open(result.per_class_path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == PER_CLASS_COLUMNS
        class_rows = {row["label"]: row for row in reader}
    assert class_rows["person"]["gt_objects"] == "1" and class_rows["person"]["tp"] == "1"
    assert class_rows["person"]["precision"] == "1.0000"
    assert class_rows["car"]["f1"] == "1.0000" and class_rows["car"]["mask_iou_over_gt"] == "1.0000"

    with open(result.failed_cases_path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == FAILED_CASES_COLUMNS
        assert list(reader) == []
    assert result.failed_cases == [] and result.per_image[0]["status"] == "evaluated"


def test_false_positives_false_negatives_and_class_confusion(tmp_path: Path):
    gt = {
        "a.jpg": [
            _rect("person", 0, 0, 20, 20),
            _rect("car", 40, 40, 60, 60),
        ]
    }
    pred = {
        "a.jpg": [
            _rect("person", 0, 0, 20, 20),  # TP
            _rect("dog", 40, 40, 60, 60),    # FP: perfect overlap with GT car -> class mismatch
            _rect("car", 70, 70, 90, 90),    # FP: car prediction with IoU 0 to GT car
        ]
    }
    result, messages = _evaluate(tmp_path, gt=gt, pred=pred)

    overall = result.metrics["overall"]
    assert (overall["tp"], overall["fp"], overall["fn"]) == (1, 2, 1)
    assert overall["precision"] == pytest.approx(1 / 3)
    assert overall["recall"] == pytest.approx(0.5)
    assert overall["f1"] == pytest.approx(0.4)
    assert overall["mask_iou"] == pytest.approx(1.0)
    assert overall["mask_iou_over_gt"] == pytest.approx(0.5)
    assert overall["failed_cases"] == 3

    per_class = result.metrics["per_class"]
    assert per_class["person"] == {
        "gt_objects": 1, "pred_objects": 1, "tp": 1, "fp": 0, "fn": 0,
        "precision": 1.0, "recall": 1.0, "f1": 1.0, "mask_iou": 1.0, "mask_iou_over_gt": 1.0,
    }
    assert per_class["car"]["tp"] == 0 and per_class["car"]["fp"] == 1 and per_class["car"]["fn"] == 1
    assert per_class["car"]["precision"] == 0.0 and per_class["car"]["recall"] == 0.0
    assert per_class["car"]["f1"] == 0.0
    assert per_class["car"]["mask_iou"] is None and per_class["car"]["mask_iou_over_gt"] == 0.0
    assert per_class["dog"]["gt_objects"] == 0 and per_class["dog"]["pred_objects"] == 1
    assert per_class["dog"]["precision"] == 0.0 and per_class["dog"]["recall"] is None
    assert per_class["dog"]["f1"] is None and per_class["dog"]["mask_iou"] is None

    assert result.metrics["failed_cases"]["counts"] == {"false_negative": 1, "false_positive": 2}
    cases = result.failed_cases
    assert [(c.kind, c.label) for c in cases] == [
        ("false_positive", "dog"),
        ("false_positive", "car"),
        ("false_negative", "car"),
    ]
    dog_fp, car_fp, car_fn = cases
    assert dog_fp.best_iou is None and dog_fp.related_label == "car"
    assert "no ground-truth object of class 'dog'" in dog_fp.detail
    assert "overlaps ground-truth 'car' at IoU 1.000 (possible class mismatch)" in dog_fp.detail
    assert car_fp.best_iou == 0.0 and car_fp.related_label == ""
    assert car_fp.detail == "best same-class IoU 0.000 < 0.50"
    assert car_fn.best_iou == 0.0 and car_fn.related_label == "dog"
    assert car_fn.detail == (
        "best same-class IoU 0.000 < 0.50; overlaps prediction 'dog' at IoU 1.000 "
        "(possible class mismatch)"
    )
    assert Path(car_fp.json_path).parent.name == "pred"
    assert Path(car_fn.json_path).parent.name == "gt"

    rows = _read_csv(result.failed_cases_path)
    assert [(r["kind"], r["label"], r["best_iou"], r["related_label"]) for r in rows] == [
        ("false_positive", "dog", "", "car"),
        ("false_positive", "car", "0.000", ""),
        ("false_negative", "car", "0.000", "dog"),
    ]
    # Echo lists the failed cases.
    assert any(m.startswith("[eval] a.jpg: false_positive [dog]") for m in messages)

    image_row = _read_csv(result.per_image_path)[0]
    assert (image_row["tp"], image_row["fp"], image_row["fn"]) == ("1", "2", "1")
    assert image_row["precision"] == "0.3333" and image_row["recall"] == "0.5000"
    assert image_row["mask_iou"] == "1.0000"

    class_rows = {r["label"]: r for r in _read_csv(result.per_class_path)}
    assert class_rows["car"]["fp"] == "1" and class_rows["car"]["fn"] == "1"
    assert class_rows["car"]["precision"] == "0.0000" and class_rows["car"]["recall"] == "0.0000"
    assert class_rows["car"]["f1"] == "0.0000" and class_rows["car"]["mask_iou"] == ""
    assert class_rows["car"]["mask_iou_over_gt"] == "0.0000"
    assert class_rows["dog"]["recall"] == "" and class_rows["dog"]["f1"] == ""


def test_threshold_controls_matching_and_mask_iou(tmp_path: Path):
    gt = {"a.jpg": [_rect("person", 0, 0, 20, 20)]}
    pred = {"a.jpg": [_rect("person", 10, 0, 30, 20)]}  # IoU = 231/651 ~= 0.3548

    loose, _ = _evaluate(tmp_path, gt=gt, pred=pred, iou_threshold=0.3)
    overall = loose.metrics["overall"]
    assert (overall["tp"], overall["fp"], overall["fn"]) == (1, 0, 0)
    assert overall["precision"] == 1.0 and overall["recall"] == 1.0
    assert overall["mask_iou"] == pytest.approx(231 / 651)
    assert overall["mask_iou_over_gt"] == pytest.approx(231 / 651)
    assert loose.metrics["iou_threshold"] == 0.3 and loose.failed_cases == []

    strict, _ = _evaluate(tmp_path, gt=gt, pred=pred, iou_threshold=0.5)
    overall = strict.metrics["overall"]
    assert (overall["tp"], overall["fp"], overall["fn"]) == (0, 1, 1)
    assert overall["precision"] == 0.0 and overall["recall"] == 0.0 and overall["f1"] == 0.0
    assert overall["mask_iou"] is None and overall["mask_iou_over_gt"] == 0.0
    assert [(c.kind, c.best_iou) for c in strict.failed_cases] == [
        ("false_positive", pytest.approx(231 / 651)),
        ("false_negative", pytest.approx(231 / 651)),
    ]


def test_missing_predictions_no_gt_size_mismatch_and_bad_files(tmp_path: Path):
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    out_dir = tmp_path / "out"
    _write_labelme(gt_dir / "a.json", [_rect("person", 0, 0, 10, 10), _rect("car", 20, 20, 40, 40)])  # no pred
    _write_labelme(pred_dir / "b.json", [_rect("person", 0, 0, 10, 10)])  # no GT
    _write_labelme(gt_dir / "c.json", [_rect("person", 0, 0, 10, 10)], width=100, height=80)
    _write_labelme(pred_dir / "c.json", [_rect("person", 0, 0, 10, 10)], width=90, height=80)
    (gt_dir / "d.json").write_text("{broken", encoding="utf-8")
    _write_labelme(pred_dir / "d.json", [_rect("person", 0, 0, 10, 10)])
    _write_labelme(gt_dir / "e.json", [_rect("person", 0, 0, 10, 10)])
    (pred_dir / "e.json").write_text("[]", encoding="utf-8")
    _write_labelme(
        gt_dir / "f.json",
        [
            _shape("person", [(0, 0), (10, 0), (10, 10), (0, 10)], "circle"),
            _rect("person", 0, 0, 10, 10),
        ],
    )
    _write_labelme(
        pred_dir / "f.json",
        [
            _shape("person", [(0, 0), (5, 5)], "line"),
            _rect("person", 0, 0, 10, 10),
        ],
    )
    # Ground-truth files with no matching image.
    _write_labelme(gt_dir / "orphan.json", [_rect("person", 0, 0, 5, 5)])
    _write_labelme(gt_dir / "nested" / "orphan2.json", [_rect("person", 0, 0, 5, 5)])

    predictions = {
        name: str(pred_dir / f"{Path(name).stem}.json")
        for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg", "f.jpg")
    }
    results = _processed(*predictions)
    messages: list[str] = []
    result = evaluate_predictions(
        image_dir=tmp_path / "images",
        gt_dir=gt_dir,
        predictions=predictions,
        results=results,
        output_dir=out_dir,
        echo=messages.append,
    )

    metrics = result.metrics
    assert metrics["images"] == {
        "total": 6,
        "with_predictions": 6,
        "evaluated": 1,
        "without_gt": 1,
        "missing_predictions": 1,
        "errors": 3,  # size mismatch + gt_error + pred_error
        "gt_without_image": 2,
    }
    overall = metrics["overall"]
    assert (overall["gt_objects"], overall["pred_objects"]) == (3, 1)
    assert (overall["tp"], overall["fp"], overall["fn"]) == (1, 0, 2)
    assert overall["precision"] == 1.0
    assert overall["recall"] == pytest.approx(1 / 3)
    assert overall["f1"] == pytest.approx(0.5)
    assert overall["mask_iou"] == 1.0
    assert overall["mask_iou_over_gt"] == pytest.approx(1 / 3)
    assert metrics["per_class"]["person"]["gt_objects"] == 2
    assert metrics["per_class"]["car"]["fn"] == 1 and metrics["per_class"]["car"]["recall"] == 0.0

    assert metrics["failed_cases"]["counts"] == {
        "gt_error": 1,
        "missing_prediction": 1,
        "pred_error": 1,
        "size_mismatch": 1,
        "unsupported_shape": 2,
    }
    assert [(c.image, c.kind) for c in result.failed_cases] == [
        ("a.jpg", "missing_prediction"),
        ("c.jpg", "size_mismatch"),
        ("d.jpg", "gt_error"),
        ("e.jpg", "pred_error"),
        ("f.jpg", "unsupported_shape"),
        ("f.jpg", "unsupported_shape"),
    ]
    size_case = next(c for c in result.failed_cases if c.kind == "size_mismatch")
    assert "prediction is 90x80 but ground truth is 100x80" in size_case.detail
    missing_case = result.failed_cases[0]
    assert "2 ground-truth object(s); prediction JSON not found" in missing_case.detail
    unsupported = [c.detail for c in result.failed_cases if c.kind == "unsupported_shape"]
    assert "circle" in unsupported[0] and "ground-truth" in unsupported[0]
    assert "line" in unsupported[1] and "prediction" in unsupported[1]

    rows = {r["image"]: r for r in _read_csv(result.per_image_path)}
    assert {name: r["status"] for name, r in rows.items()} == {
        "a.jpg": "missing_prediction",
        "b.jpg": "no_gt",
        "c.jpg": "size_mismatch",
        "d.jpg": "gt_error",
        "e.jpg": "pred_error",
        "f.jpg": "evaluated",
    }
    assert rows["a.jpg"]["gt_objects"] == "2" and rows["a.jpg"]["fn"] == "2"
    assert rows["a.jpg"]["recall"] == "0.0000" and rows["a.jpg"]["precision"] == ""
    assert rows["b.jpg"]["gt_objects"] == "" and rows["b.jpg"]["mask_iou"] == ""
    assert rows["f.jpg"]["tp"] == "1" and rows["f.jpg"]["precision"] == "1.0000"
    assert "prediction JSON not found" in rows["a.jpg"]["note"]
    assert "image not evaluated" in rows["c.jpg"]["note"]
    assert "cannot read LabelMe JSON" in rows["d.jpg"]["note"]
    assert "not a LabelMe JSON object" in rows["e.jpg"]["note"]
    # Only the first 5 failed cases are echoed, plus a pointer to the CSV.
    eval_lines = [m for m in messages if m.startswith("[eval] ")]
    assert sum(1 for m in eval_lines if "more failed case(s)" not in m) == 5
    assert any("1 more failed case(s)" in m for m in eval_lines)


def test_run_failures_are_failed_cases_but_not_counted_as_missing_predictions(tmp_path: Path):
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    good_json = _write_labelme(pred_dir / "good.json", [_rect("person", 0, 0, 10, 10)])
    _write_labelme(gt_dir / "good.json", [_rect("person", 0, 0, 10, 10)])
    _write_labelme(gt_dir / "failed.json", [_rect("person", 0, 0, 10, 10)])
    _write_labelme(gt_dir / "corrupt.json", [_rect("car", 0, 0, 10, 10)])
    results = [
        ImageResult(image="good.jpg", status=STATUS_PROCESSED, json_path=str(good_json)),
        ImageResult(image="failed.jpg", status=STATUS_FAILED, error="synthetic boom"),
        ImageResult(image="corrupt.jpg", status=STATUS_SKIPPED_CORRUPT, error="cannot decode image"),
    ]
    predictions = {
        "good.jpg": str(good_json),
        "failed.jpg": str(pred_dir / "failed.json"),
        "corrupt.jpg": str(pred_dir / "corrupt.json"),
    }
    result = evaluate_predictions(
        image_dir=tmp_path / "images",
        gt_dir=gt_dir,
        predictions=predictions,
        results=results,
        output_dir=tmp_path / "out",
    )
    metrics = result.metrics
    assert metrics["images"]["missing_predictions"] == 0
    assert metrics["images"]["errors"] == 0
    assert metrics["images"]["evaluated"] == 1
    overall = metrics["overall"]
    assert (overall["gt_objects"], overall["tp"], overall["fp"], overall["fn"]) == (1, 1, 0, 0)
    assert overall["recall"] == 1.0
    assert [(c.image, c.kind) for c in result.failed_cases] == [
        ("failed.jpg", "run_failed"),
        ("corrupt.jpg", "corrupt_image"),
    ]
    assert "synthetic boom" in result.failed_cases[0].detail
    assert "cannot decode image" in result.failed_cases[1].detail
    rows = _read_csv(result.per_image_path)
    assert [(r["image"], r["status"]) for r in rows] == [
        ("good.jpg", "evaluated"),
        ("failed.jpg", "run_failed"),
        ("corrupt.jpg", "corrupt_image"),
    ]
    assert "not evaluated: synthetic boom" in rows[1]["note"]
    assert rows[1]["gt_objects"] == "" and rows[1]["precision"] == ""


def test_evaluate_validates_arguments(tmp_path: Path):
    gt_file = tmp_path / "gt.txt"
    gt_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="iou_threshold"):
        evaluate_predictions(
            image_dir=tmp_path, gt_dir=tmp_path, predictions={}, results=[], output_dir=tmp_path, iou_threshold=0
        )
    with pytest.raises(FileNotFoundError, match="ground-truth folder"):
        evaluate_predictions(
            image_dir=tmp_path, gt_dir=tmp_path / "nope", predictions={}, results=[], output_dir=tmp_path
        )
    with pytest.raises(NotADirectoryError, match="not a folder"):
        evaluate_predictions(
            image_dir=tmp_path, gt_dir=gt_file, predictions={}, results=[], output_dir=tmp_path
        )


def test_empty_evaluation_temp_files_are_cleaned_up(tmp_path: Path):
    result, _ = _evaluate(tmp_path, gt={"a.jpg": []}, pred={"a.jpg": []})
    eval_dir = tmp_path / "out" / "evaluation"
    assert not [p.name for p in eval_dir.iterdir() if p.name.startswith(".")]
    overall = result.metrics["overall"]
    assert overall["precision"] is None and overall["recall"] is None and overall["f1"] is None
    assert overall["mask_iou"] is None and overall["mask_iou_over_gt"] is None
    assert result.metrics["per_class"] == {}
    assert overall["failed_cases"] == 0
