"""Integration tests with real Ultralytics weights (downloads official weights).

Run with:  pytest -m integration tests/integration
Skipped by default (see ``addopts`` in pyproject.toml).
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from yolo_auto_annotate.config import Settings
from yolo_auto_annotate.pipeline import run_annotation
from yolo_auto_annotate.report import STATUS_PROCESSED

pytestmark = pytest.mark.integration

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLES = PROJECT_ROOT / "samples" / "images"
SAMPLE_NAMES = ["bus.jpg", "dog.jpg", "eagle.jpg", "horses.jpg", "zidane.jpg"]

LABELME_KEYS = [
    "version", "flags", "shapes", "imagePath", "imageData", "imageHeight", "imageWidth",
]
SHAPE_KEYS = ["label", "points", "group_id", "description", "shape_type", "flags"]


def _run(images: Path, output: Path, model: str, **overrides):
    kwargs = dict(images=images, output=output, model=model)
    kwargs.update(overrides)
    settings = Settings(**kwargs)
    return run_annotation(settings, progress=False, echo=lambda _: None)


def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


@pytest.mark.parametrize("sample", SAMPLE_NAMES)
def test_samples_exist(sample: str):
    path = SAMPLES / sample
    assert path.is_file(), f"missing sample image: {path}"
    with Image.open(path) as img:
        assert img.width > 100 and img.height > 100


def test_detection_model_exports_labelme_rectangles(tmp_path: Path):
    out = tmp_path / "out_detect"
    run = _run(SAMPLES, out, "yolo26n.pt")

    assert run.task == "detect"
    assert run.images_discovered == len(SAMPLE_NAMES)
    assert run.status_counts()[STATUS_PROCESSED] == len(SAMPLE_NAMES)
    total_objects = 0

    for sample in SAMPLE_NAMES:
        json_path = out / f"{Path(sample).stem}.json"
        assert json_path.is_file(), f"no JSON for {sample}"
        data = _load(json_path)

        assert list(data.keys()) == LABELME_KEYS
        assert data["imageData"] is None
        assert data["flags"] == {}

        sample_path = SAMPLES / sample
        with Image.open(sample_path) as img:
            width, height = img.size
        assert (data["imageWidth"], data["imageHeight"]) == (width, height)
        # LabelMe resolves imagePath relative to the JSON file's folder.
        resolved = (json_path.parent / data["imagePath"]).resolve()
        assert resolved == sample_path.resolve()

        assert data["shapes"], f"expected at least one detection in {sample}"
        total_objects += len(data["shapes"])
        for shape in data["shapes"]:
            assert list(shape.keys()) == SHAPE_KEYS
            assert shape["shape_type"] == "rectangle"
            assert shape["group_id"] is None and shape["description"] == "" and shape["flags"] == {}
            assert isinstance(shape["label"], str) and shape["label"]
            points = shape["points"]
            assert len(points) == 2
            (x1, y1), (x2, y2) = points
            assert x2 > x1 and y2 > y1
            assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height

    # End-of-run reports
    with open(out / "report.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["image"] for r in rows] == SAMPLE_NAMES
    assert all(r["status"] == "processed" for r in rows)
    assert sum(int(r["num_objects"]) for r in rows) == total_objects

    summary_rows = list(csv.reader(open(out / "report_summary.csv", encoding="utf-8")))
    summary = {key: value for section, key, value in summary_rows[1:] if section == "run"}
    assert summary["processed"] == str(len(SAMPLE_NAMES))
    assert summary["failed"] == "0"
    assert summary["total_objects"] == str(total_objects)
    assert any(row[0] == "class" for row in summary_rows[1:])


def test_segmentation_model_exports_polygons_and_simplification_reduces_vertices(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    for sample in ("bus.jpg", "dog.jpg"):
        shutil.copy(SAMPLES / sample, images / sample)

    out_full = tmp_path / "out_full"
    out_simple = tmp_path / "out_simple"
    run_full = _run(images, out_full, "yolo26n-seg.pt", simplify=0.0)
    run_simple = _run(images, out_simple, "yolo26n-seg.pt", simplify=2.0)

    assert run_full.task == "segment" and run_simple.task == "segment"
    assert run_full.status_counts()[STATUS_PROCESSED] == 2
    assert run_simple.status_counts()[STATUS_PROCESSED] == 2

    totals = {}
    for label, out in (("full", out_full), ("simple", out_simple)):
        vertex_total = 0
        shape_total = 0
        for sample in ("bus.jpg", "dog.jpg"):
            json_path = out / f"{Path(sample).stem}.json"
            data = _load(json_path)
            with Image.open(images / sample) as img:
                width, height = img.size
            assert (data["imageWidth"], data["imageHeight"]) == (width, height)
            assert (json_path.parent / data["imagePath"]).resolve() == (images / sample).resolve()
            assert data["shapes"], f"expected shapes in {sample}"
            for shape in data["shapes"]:
                assert list(shape.keys()) == SHAPE_KEYS
                assert shape["shape_type"] == "polygon"
                points = shape["points"]
                assert len(points) >= 3
                for x, y in points:
                    assert 0 <= x <= width and 0 <= y <= height
                vertex_total += len(points)
                shape_total += 1
        totals[label] = (shape_total, vertex_total)

    # Same objects exported, but the simplified polygons need fewer vertices.
    assert totals["full"][0] == totals["simple"][0]
    assert totals["simple"][1] < totals["full"][1]


def test_yolo_sam_pipeline_review_queue_and_evaluation(tmp_path: Path):
    """v2 end-to-end: YOLO boxes -> SAM polygons -> review queue -> evaluation.

    SAM runs on CPU (one image, roughly a minute). The evaluation half reuses
    the exported JSON as its own ground truth via a fresh run that skips
    existing files, so SAM is only loaded once.
    """
    images = tmp_path / "images"
    images.mkdir()
    shutil.copy(SAMPLES / "bus.jpg", images / "bus.jpg")

    out_sam = tmp_path / "out_sam"
    run = _run(
        images,
        out_sam,
        "yolo26n.pt",
        sam_model="sam2.1_t.pt",
        device="cpu",
        low_conf=0.99,  # force the low-confidence review path for any detection
    )

    assert run.pipeline == "yolo_sam" and run.sam_model == "sam2.1_t.pt"
    assert run.status_counts()[STATUS_PROCESSED] == 1
    result = run.results[0]
    assert result.image == "bus.jpg" and result.status == STATUS_PROCESSED
    assert result.num_objects > 0

    json_path = out_sam / "bus.json"
    data = _load(json_path)
    assert list(data.keys()) == LABELME_KEYS
    assert (json_path.parent / data["imagePath"]).resolve() == (images / "bus.jpg").resolve()
    with Image.open(images / "bus.jpg") as img:
        width, height = img.size
    assert (data["imageWidth"], data["imageHeight"]) == (width, height)

    # Every exported shape is a simplified SAM polygon; labels + confidences survive.
    assert len(data["shapes"]) == result.num_objects
    for shape in data["shapes"]:
        assert list(shape.keys()) == SHAPE_KEYS
        assert shape["shape_type"] == "polygon"
        assert isinstance(shape["label"], str) and shape["label"]
        points = shape["points"]
        assert len(points) >= 3
        assert all(0 <= x <= width and 0 <= y <= height for x, y in points)
    assert result.mean_confidence is not None and 0.0 < result.mean_confidence <= 1.0
    assert result.min_confidence is not None and 0.0 < result.min_confidence <= result.mean_confidence
    assert result.low_conf_objects == result.num_objects
    assert result.needs_review is True
    report_row = _read_report(out_sam)["bus.jpg"]
    assert int(report_row["num_objects"]) == result.num_objects
    assert float(report_row["mean_confidence"]) == pytest.approx(result.mean_confidence, abs=1e-4)
    assert float(report_row["min_confidence"]) == pytest.approx(result.min_confidence, abs=1e-4)

    # Low-confidence image landed in the review queue with its polygon JSON + image.
    assert run.review_queue_dir == out_sam / "review_queue"
    assert (run.review_queue_pending, run.review_queue_reviewed, run.review_queue_total) == (1, 0, 1)
    queue_dir = out_sam / "review_queue"
    manifest = _load(queue_dir / "queue.json")
    assert manifest["counts"] == {"pending": 1, "reviewed": 0, "total": 1}
    assert manifest["items"][0]["image"] == "bus.jpg"
    assert manifest["items"][0]["status"] == "pending"
    assert manifest["items"][0]["reason"] == (
        f"low_conf_objects={result.num_objects}/{result.num_objects}; "
        "mean_confidence_below_low_conf"
    )
    queued_json = _load(queue_dir / "annotations" / "bus.json")
    assert queued_json["imagePath"] == "../images/bus.jpg"
    assert queued_json["shapes"] == data["shapes"]
    assert (queue_dir / "annotations" / queued_json["imagePath"]).resolve().is_file()
    assert (queue_dir / "images" / "bus.jpg").is_file()

    # Evaluation: a second run skips the existing JSON (no SAM) and compares it
    # against a ground-truth copy of the same annotation -> perfect scores.
    gt_dir = tmp_path / "gt"
    gt_dir.mkdir()
    shutil.copy(out_sam / "bus.json", gt_dir / "bus.json")
    out_eval = tmp_path / "out_eval"
    out_eval.mkdir()
    shutil.copy(out_sam / "bus.json", out_eval / "bus.json")  # same depth -> imagePath still valid

    eval_run = _run(images, out_eval, "yolo26n.pt", gt_dir=gt_dir, device="cpu")
    assert eval_run.pipeline == "yolo"
    assert eval_run.status_counts()["skipped_existing"] == 1
    evaluation = eval_run.evaluation
    assert evaluation is not None
    overall = evaluation.metrics["overall"]
    assert overall["tp"] == len(data["shapes"])
    assert overall["fp"] == 0 and overall["fn"] == 0
    assert overall["precision"] == 1.0 and overall["recall"] == 1.0 and overall["f1"] == 1.0
    assert overall["mask_iou"] == 1.0 and overall["mask_iou_over_gt"] == 1.0
    assert overall["failed_cases"] == 0
    assert evaluation.metrics["iou_threshold"] == 0.5
    for name in ("metrics.json", "per_image.csv", "per_class.csv", "failed_cases.csv"):
        assert (out_eval / "evaluation" / name).is_file()
    with open(out_eval / "evaluation" / "failed_cases.csv", encoding="utf-8", newline="") as handle:
        assert list(csv.DictReader(handle)) == []


def _read_report(out: Path) -> dict[str, dict[str, str]]:
    with open(out / "report.csv", encoding="utf-8", newline="") as handle:
        return {row["image"]: row for row in csv.DictReader(handle)}
