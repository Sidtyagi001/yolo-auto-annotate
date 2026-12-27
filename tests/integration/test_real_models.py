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
