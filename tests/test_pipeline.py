"""Pipeline tests with a fake model: real files on disk, no YOLO weights."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest
from PIL import Image

import yolo_auto_annotate.pipeline as pipeline
from fakes import FakeModel, FakeSamModel, make_boxless_result, make_result, make_sam_result
from yolo_auto_annotate.config import ConfigError, Settings
from yolo_auto_annotate.inference import Detection, ModelLoadError
from yolo_auto_annotate.labelme import load_labelme_json
from yolo_auto_annotate.pipeline import build_shapes, plan_output_paths, run_annotation
from yolo_auto_annotate.report import format_summary
from yolo_auto_annotate.review_queue import load_queue, mark_reviewed


def _run(tmp_path: Path, model: FakeModel, *, sam_model=None, **overrides):
    settings = Settings(
        images=tmp_path / "images",
        output=tmp_path / "out",
        **overrides,
    )
    messages: list[str] = []
    run = run_annotation(
        settings, model=model, sam_model=sam_model, progress=False, echo=messages.append
    )
    return run, messages


def _read_report(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_summary(path: Path) -> dict[str, str]:
    with open(path, encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.reader(handle)][1:]
    return {key: value for section, key, value in rows if section == "run"}


# ---------------------------------------------------------------------------
# Happy path: detection
# ---------------------------------------------------------------------------


def test_detection_run_exports_labelme_json_and_reports(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    write_image("images/b.jpg", size=(120, 80))
    (tmp_path / "images" / "broken.jpg").write_bytes(b"definitely not an image")
    (tmp_path / "images" / "notes.txt").write_text("ignore me", encoding="utf-8")

    model = FakeModel(
        handler=lambda kw: make_result(
            [(10, 20, 120, 150, 0.9, 0), (20, 20, 80, 60, 0.35, 1)]
        )
    )
    run, messages = _run(tmp_path, model)

    # --- counts ---------------------------------------------------------
    assert run.images_discovered == 3
    counts = run.status_counts()
    assert counts == {
        "processed": 2,
        "skipped_existing": 0,
        "skipped_corrupt": 1,
        "failed": 0,
    }
    assert [r.image for r in run.results] == ["a.jpg", "b.jpg", "broken.jpg"]
    assert run.results[2].status == "skipped_corrupt"
    assert "cannot decode image" in run.results[2].error
    assert any(m.startswith("[corrupt] broken.jpg") for m in messages)
    assert not any(m.startswith("[skip]") for m in messages)

    # --- exported JSON --------------------------------------------------
    out = tmp_path / "out"
    assert sorted(p.name for p in out.iterdir()) == [
        "a.json", "b.json", "report.csv", "report_summary.csv", "review_queue",
    ]
    data = load_labelme_json(out / "a.json")
    assert list(data.keys()) == [
        "version", "flags", "shapes", "imagePath", "imageData", "imageHeight", "imageWidth",
    ]
    assert data["flags"] == {}
    assert data["imageData"] is None
    assert data["imageWidth"] == 100 and data["imageHeight"] == 80
    assert data["imagePath"] == "../images/a.jpg"  # relative to out/a.json
    assert [(s["label"], s["shape_type"]) for s in data["shapes"]] == [
        ("person", "rectangle"),
        ("car", "rectangle"),
    ]
    # person box (10,20,120,150) clipped to the 100x80 image; car box untouched.
    assert data["shapes"][0]["points"] == [[10, 20], [100, 80]]
    assert data["shapes"][1]["points"] == [[20, 20], [80, 60]]
    for shape in data["shapes"]:
        assert list(shape.keys()) == [
            "label", "points", "group_id", "description", "shape_type", "flags",
        ]
        assert shape["group_id"] is None and shape["description"] == "" and shape["flags"] == {}

    data_b = load_labelme_json(out / "b.json")
    assert data_b["imagePath"] == "../images/b.jpg"
    # 120 is inside the 120x80 image, 150 still clipped to 80.
    assert data_b["shapes"][0]["points"] == [[10, 20], [120, 80]]

    # --- inference call -------------------------------------------------
    assert len(model.calls) == 2
    assert model.calls[0]["source"].size == (100, 80)
    assert model.calls[0]["conf"] == 0.25 and model.calls[0]["iou"] == 0.7
    assert model.calls[0]["imgsz"] == 640 and model.calls[0]["verbose"] is False

    # --- per-image stats ------------------------------------------------
    a_result = run.results[0]
    assert a_result.num_objects == 2
    assert a_result.class_counts == {"person": 1, "car": 1}
    assert a_result.mean_confidence == pytest.approx(0.625)
    assert a_result.min_confidence == pytest.approx(0.35)
    assert a_result.low_conf_objects == 1          # 0.35 < low_conf 0.5
    assert a_result.needs_review is True
    assert a_result.exif_rotated is False

    # --- reports --------------------------------------------------------
    rows = _read_report(out / "report.csv")
    assert [r["image"] for r in rows] == ["a.jpg", "b.jpg", "broken.jpg"]
    assert [r["status"] for r in rows] == ["processed", "processed", "skipped_corrupt"]
    assert rows[0]["mean_confidence"] == "0.6250"
    assert rows[0]["min_confidence"] == "0.3500"
    assert rows[0]["needs_review"] == "yes"
    assert rows[0]["objects"] == "car:1;person:1"
    assert rows[0]["json_path"] == str(out / "a.json")
    assert rows[2]["status"] == "skipped_corrupt" and rows[2]["width"] == ""
    assert rows[2]["error"].startswith("cannot decode image")

    summary = _read_summary(out / "report_summary.csv")
    assert summary["images_discovered"] == "3"
    assert summary["processed"] == "2"
    assert summary["skipped_existing"] == "0"
    assert summary["skipped_corrupt"] == "1"
    assert summary["failed"] == "0"
    assert summary["total_objects"] == "4"
    assert summary["images_needing_review"] == "2"
    assert summary["model_task"] == "detect"


def test_custom_report_path(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    report = tmp_path / "reports" / "custom.csv"
    run, _ = _run(tmp_path, FakeModel(handler=lambda kw: make_boxless_result()), report=report)

    assert run.report_path == report
    assert run.summary_path == tmp_path / "reports" / "custom_summary.csv"
    assert report.is_file() and run.summary_path.is_file()
    assert not (tmp_path / "out" / "report.csv").exists()


def test_image_with_no_detections_still_gets_json(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    run, _ = _run(tmp_path, FakeModel(handler=lambda kw: make_boxless_result()))

    data = load_labelme_json(tmp_path / "out" / "a.json")
    assert data["shapes"] == []
    result = run.results[0]
    assert result.status == "processed" and result.num_objects == 0
    assert result.mean_confidence is None and result.needs_review is False
    row = _read_report(tmp_path / "out" / "report.csv")[0]
    assert row["num_objects"] == "0" and row["mean_confidence"] == "" and row["needs_review"] == "no"


# ---------------------------------------------------------------------------
# Never overwrite / resume
# ---------------------------------------------------------------------------


def test_existing_json_is_never_overwritten_without_flag(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    write_image("images/b.jpg", size=(120, 80))
    (tmp_path / "images" / "broken.jpg").write_bytes(b"not an image")

    first_model = FakeModel(handler=lambda kw: make_result([(10, 10, 50, 50, 0.9, 0)]))
    _run(tmp_path, first_model)
    a_json = tmp_path / "out" / "a.json"
    original = a_json.read_text(encoding="utf-8")

    def _must_not_predict(kwargs):
        raise AssertionError("predict must not be called when every valid image is skipped")

    second_model = FakeModel(handler=_must_not_predict)
    run, messages = _run(tmp_path, second_model)

    assert second_model.calls == []
    assert a_json.read_text(encoding="utf-8") == original
    counts = run.status_counts()
    assert counts == {
        "processed": 0,
        "skipped_existing": 2,
        "skipped_corrupt": 1,
        "failed": 0,
    }
    assert any(m.startswith("[skip] a.jpg") for m in messages)
    rows = _read_report(tmp_path / "out" / "report.csv")
    assert [r["status"] for r in rows] == ["skipped_existing", "skipped_existing", "skipped_corrupt"]
    summary = _read_summary(tmp_path / "out" / "report_summary.csv")
    assert summary["skipped_existing"] == "2" and summary["processed"] == "0"
    assert summary["total_objects"] == "0"


def test_overwrite_flag_replaces_existing_json(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    (tmp_path / "out").mkdir()
    stale = tmp_path / "out" / "a.json"
    stale.write_text('{"stale": true}', encoding="utf-8")

    model = FakeModel(handler=lambda kw: make_result([(1, 2, 30, 40, 0.9, 0)]))
    run, _ = _run(tmp_path, model, overwrite=True)

    assert len(model.calls) == 1
    assert run.results[0].status == "processed"
    data = load_labelme_json(stale)
    assert "stale" not in data
    assert data["shapes"][0]["label"] == "person"


def test_failed_image_does_not_abort_batch_and_is_retried_next_run(tmp_path: Path, write_image):
    write_image("images/fail.jpg", size=(100, 80))
    write_image("images/ok.jpg", size=(140, 80))
    (tmp_path / "images" / "broken.jpg").write_bytes(b"not an image")

    def flaky(kwargs):
        if kwargs["source"].size == (100, 80):
            raise RuntimeError("synthetic boom")
        return [make_result([(5, 5, 60, 60, 0.9, 0)])]

    run, messages = _run(tmp_path, FakeModel(handler=flaky))
    counts = run.status_counts()
    assert counts == {
        "processed": 1,
        "skipped_existing": 0,
        "skipped_corrupt": 1,
        "failed": 1,
    }
    by_name = {r.image: r for r in run.results}
    assert by_name["fail.jpg"].status == "failed"
    assert "synthetic boom" in by_name["fail.jpg"].error
    assert by_name["ok.jpg"].status == "processed"
    assert any(m.startswith("[failed] fail.jpg") for m in messages)
    assert not (tmp_path / "out" / "fail.json").exists()
    assert (tmp_path / "out" / "ok.json").exists()
    rows = {r["image"]: r for r in _read_report(tmp_path / "out" / "report.csv")}
    assert rows["fail.jpg"]["status"] == "failed" and "synthetic boom" in rows["fail.jpg"]["error"]
    assert rows["ok.jpg"]["status"] == "processed"

    # Resume with a working model: only the previously failed image is inferred.
    run2, _ = _run(tmp_path, FakeModel(handler=lambda kw: make_result([(5, 5, 60, 60, 0.9, 0)])))
    counts2 = run2.status_counts()
    assert counts2 == {
        "processed": 1,
        "skipped_existing": 1,
        "skipped_corrupt": 1,
        "failed": 0,
    }
    by_name2 = {r.image: r for r in run2.results}
    assert by_name2["fail.jpg"].status == "processed"
    assert by_name2["ok.jpg"].status == "skipped_existing"
    assert (tmp_path / "out" / "fail.json").exists()


# ---------------------------------------------------------------------------
# Class filter + class name mapping
# ---------------------------------------------------------------------------


def test_class_filter_then_mapping(tmp_path: Path, write_image):
    write_image("images/x.jpg", size=(100, 80))
    model = FakeModel(
        handler=lambda kw: make_result(
            [(10, 10, 40, 40, 0.9, 0), (10, 10, 40, 40, 0.8, 1), (10, 10, 40, 40, 0.7, 2)]
        )
    )
    run, _ = _run(
        tmp_path,
        model,
        classes=("person", "dog"),
        class_map={"person": "pedestrian", "dog": "puppy", "car": "vehicle"},
    )

    data = load_labelme_json(tmp_path / "out" / "x.json")
    assert [s["label"] for s in data["shapes"]] == ["pedestrian", "puppy"]
    assert run.results[0].class_counts == {"pedestrian": 1, "puppy": 1}
    summary_rows = list(csv.reader(open(tmp_path / "out" / "report_summary.csv", encoding="utf-8")))
    class_rows = [(row[1], row[2]) for row in summary_rows if row and row[0] == "class"]
    assert class_rows == [("pedestrian", "1"), ("puppy", "1")]


def test_class_filter_can_remove_everything(tmp_path: Path, write_image):
    write_image("images/x.jpg", size=(100, 80))
    model = FakeModel(handler=lambda kw: make_result([(10, 10, 40, 40, 0.9, 0)]))
    run, _ = _run(tmp_path, model, classes=("bicycle",))
    data = load_labelme_json(tmp_path / "out" / "x.json")
    assert data["shapes"] == []
    assert run.results[0].status == "processed" and run.results[0].num_objects == 0


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def _circle(cx: float, cy: float, radius: float, n: int = 120):
    return [
        (cx + radius * math.cos(2 * math.pi * i / n), cy + radius * math.sin(2 * math.pi * i / n))
        for i in range(n)
    ]


def test_segmentation_model_exports_simplified_polygons(tmp_path: Path, write_image):
    write_image("images/s.jpg", size=(200, 200))

    def segment_handler(kwargs):
        return [
            make_result(
                boxes=[
                    (40, 40, 160, 160, 0.9, 0),
                    (5, 5, 10, 10, 0.8, 1),
                    (-10, -5, 250, 250, 0.6, 2),
                ],
                polygons=[
                    _circle(100, 100, 60),
                    [(5, 5), (10, 10)],                       # degenerate -> dropped
                    [(-10, 10), (50, -5), (230, 40), (150, 90), (250, 250)],
                ],
            )
        ]

    model = FakeModel(segment_handler, task="segment")
    run, _ = _run(tmp_path, model, simplify=2.0, low_conf=0.7)

    assert model.calls[0]["retina_masks"] is True
    data = load_labelme_json(tmp_path / "out" / "s.json")
    shapes = data["shapes"]
    assert [s["label"] for s in shapes] == ["person", "dog"]
    assert all(s["shape_type"] == "polygon" for s in shapes)
    assert all(len(s["points"]) >= 3 for s in shapes)
    # 120-point circle was simplified down.
    assert 3 <= len(shapes[0]["points"]) < 120
    # Third polygon was clamped into the 200x200 image.
    for shape in shapes:
        for x, y in shape["points"]:
            assert 0 <= x <= 200 and 0 <= y <= 200
    assert min(x for x, _ in shapes[1]["points"]) == 0
    assert any(y == 0 for _, y in shapes[1]["points"])
    # Degenerate mask was dropped, so stats cover only the 2 exported shapes.
    result = run.results[0]
    assert result.num_objects == 2
    assert result.class_counts == {"person": 1, "dog": 1}
    assert result.mean_confidence == pytest.approx(0.75)
    assert result.min_confidence == pytest.approx(0.6)
    assert result.low_conf_objects == 1  # 0.6 < low_conf 0.7
    assert result.needs_review is True
    assert run.task == "segment"


def test_simplify_zero_keeps_full_polygon(tmp_path: Path, write_image):
    write_image("images/s.jpg", size=(200, 200))
    circle = _circle(100, 100, 60, n=40)
    handler = lambda kw: make_result([(40, 40, 160, 160, 0.9, 0)], polygons=[circle])

    run_full, _ = _run(tmp_path, FakeModel(handler, task="segment"), simplify=0.0)
    full = load_labelme_json(tmp_path / "out" / "s.json")["shapes"][0]["points"]
    assert len(full) == 40
    assert run_full.results[0].num_objects == 1

    run_simple, _ = _run(tmp_path, FakeModel(handler, task="segment"), simplify=3.0, overwrite=True)
    simple = load_labelme_json(tmp_path / "out" / "s.json")["shapes"][0]["points"]
    assert 3 <= len(simple) < 40


def test_build_shapes_drops_degenerate_detections_and_keeps_metadata():
    detections = [
        Detection("a", 0.9, box=None),
        Detection("b", 0.8, box=(10, 10, 10, 50)),
        Detection("c", 0.7, box=(700, 700, 800, 800)),
        Detection("d", 0.6, box=(1, 2, 30, 40)),
        Detection("e", 0.5, box=None, polygon=((1, 2), (30, 2), (15, 40))),
    ]
    rect = build_shapes(detections, task="detect", image_width=640, image_height=480, simplify=2.0)
    assert [(shape.label, conf, shape.shape_type) for shape, conf in rect] == [("d", 0.6, "rectangle")]

    seg = build_shapes(detections, task="segment", image_width=640, image_height=480, simplify=0.0)
    assert [(shape.label, conf, shape.shape_type) for shape, conf in seg] == [("e", 0.5, "polygon")]
    assert seg[0][0].points == ((1.0, 2.0), (30.0, 2.0), (15.0, 40.0))


# ---------------------------------------------------------------------------
# EXIF rotation
# ---------------------------------------------------------------------------


def test_exif_rotated_image_exports_displayed_dimensions_and_boxes(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    stored = Image.new("RGB", (60, 40), (0, 0, 255))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW for display -> 40x60 portrait
    stored.save(images / "rot.jpg", exif=exif, quality=95)

    seen_sizes = []

    def handler(kwargs):
        seen_sizes.append(kwargs["source"].size)
        return [make_result([(0, 0, 40, 60, 0.95, 0)])]

    run, _ = _run(tmp_path, FakeModel(handler=handler))

    # The model saw the EXIF-corrected orientation.
    assert seen_sizes == [(40, 60)]
    data = load_labelme_json(tmp_path / "out" / "rot.json")
    assert (data["imageWidth"], data["imageHeight"]) == (40, 60)
    assert data["shapes"][0]["points"] == [[0, 0], [40, 60]]
    assert run.results[0].width == 40 and run.results[0].height == 60
    assert run.results[0].exif_rotated is True
    row = _read_report(tmp_path / "out" / "report.csv")[0]
    assert (row["width"], row["height"], row["exif_rotated"]) == ("40", "60", "yes")


# ---------------------------------------------------------------------------
# Planning / collisions / errors
# ---------------------------------------------------------------------------


def test_plan_output_paths_flat_and_recursive(tmp_path: Path):
    img_dir = tmp_path / "images"
    out_dir = tmp_path / "out"

    flat = plan_output_paths(
        [img_dir / "a.jpg", img_dir / "b.png"], img_dir, out_dir, recursive=False
    )
    assert flat == {img_dir / "a.jpg": out_dir / "a.json", img_dir / "b.png": out_dir / "b.json"}

    recursive = plan_output_paths(
        [img_dir / "sub" / "c.jpg", img_dir / "top.png"], img_dir, out_dir, recursive=True
    )
    assert recursive == {
        img_dir / "sub" / "c.jpg": out_dir / "sub" / "c.json",
        img_dir / "top.png": out_dir / "top.json",
    }


def test_recursive_same_stem_in_different_folders_does_not_collide(tmp_path: Path):
    img_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    plans = plan_output_paths(
        [img_dir / "d1" / "a.jpg", img_dir / "d2" / "a.png"], img_dir, out_dir, recursive=True
    )
    assert plans[img_dir / "d1" / "a.jpg"] == out_dir / "d1" / "a.json"
    assert plans[img_dir / "d2" / "a.png"] == out_dir / "d2" / "a.json"


@pytest.mark.parametrize("recursive", [False, True])
def test_same_stem_same_folder_collision_is_a_config_error(tmp_path: Path, write_image, recursive):
    write_image("images/a.jpg", size=(100, 80))
    write_image("images/a.png", size=(100, 80))
    model = FakeModel()
    messages: list[str] = []
    settings = Settings(images=tmp_path / "images", output=tmp_path / "out", recursive=recursive)

    with pytest.raises(ConfigError, match="a.json"):
        run_annotation(settings, model=model, progress=False, echo=messages.append)

    assert model.calls == []
    assert not (tmp_path / "out").exists()


def test_recursive_run_mirrors_folders_and_writes_relative_image_paths(tmp_path: Path, write_image):
    write_image("images/d1/a.jpg", size=(100, 80))
    write_image("images/d2/b.jpg", size=(120, 80))
    write_image("images/top.jpg", size=(140, 80))
    model = FakeModel(handler=lambda kw: make_result([(1, 2, 30, 40, 0.9, 0)]))

    run, _ = _run(tmp_path, model, recursive=True)

    out = tmp_path / "out"
    assert run.status_counts()["processed"] == 3
    assert (out / "d1" / "a.json").is_file()
    assert (out / "d2" / "b.json").is_file()
    assert (out / "top.json").is_file()
    # out/d1/a.json -> images/d1/a.jpg is two levels up.
    assert load_labelme_json(out / "d1" / "a.json")["imagePath"] == "../../images/d1/a.jpg"
    assert load_labelme_json(out / "top.json")["imagePath"] == "../images/top.jpg"
    assert [r.image for r in run.results] == ["d1/a.jpg", "d2/b.jpg", "top.jpg"]


def test_missing_or_invalid_paths(tmp_path: Path):
    model = FakeModel()
    with pytest.raises(ConfigError, match="image folder"):
        run_annotation(Settings(output=tmp_path / "out"), model=model, progress=False)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        run_annotation(
            Settings(images=tmp_path / "nope", output=tmp_path / "out"), model=model, progress=False
        )
    file_path = tmp_path / "file.txt"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        run_annotation(
            Settings(images=file_path, output=tmp_path / "out"), model=model, progress=False
        )


def test_unsupported_model_task_fails_before_touching_images(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    with pytest.raises(ModelLoadError):
        _run(tmp_path, FakeModel(task="classify"))
    assert not (tmp_path / "out" / "a.json").exists()


def test_empty_folder_warns_and_still_writes_reports(tmp_path: Path):
    (tmp_path / "images").mkdir()
    model = FakeModel()
    run, messages = _run(tmp_path, model)

    assert model.calls == []
    assert run.images_discovered == 0 and run.results == []
    assert any("[warn] no supported images" in m for m in messages)
    summary = _read_summary(tmp_path / "out" / "report_summary.csv")
    assert summary["images_discovered"] == "0" and summary["processed"] == "0"
    assert _read_report(tmp_path / "out" / "report.csv") == []


def test_model_is_loaded_from_settings_when_not_injected(tmp_path: Path, write_image, monkeypatch):
    write_image("images/a.jpg", size=(100, 80))
    loaded_with: list[str] = []
    fake = FakeModel(handler=lambda kw: make_result([(1, 2, 30, 40, 0.9, 0)]))

    def fake_loader(name: str):
        loaded_with.append(name)
        return fake

    monkeypatch.setattr(pipeline, "load_model", fake_loader)
    settings = Settings(images=tmp_path / "images", output=tmp_path / "out", model="my-custom.pt")
    run = run_annotation(settings, progress=False, echo=lambda _: None)

    assert loaded_with == ["my-custom.pt"]
    assert run.status_counts()["processed"] == 1
    assert run.task == "detect"


# ---------------------------------------------------------------------------
# v2: YOLO + SAM polygons
# ---------------------------------------------------------------------------


def _sam_handler(kwargs):
    """Return one circle polygon per box prompt, sized to the box."""
    polygons = []
    for x1, y1, x2, y2 in kwargs["bboxes"]:
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        radius = max(min(x2 - x1, y2 - y1) / 2.0 - 1.0, 2.0)
        polygons.append(_circle(cx, cy, radius, n=60))
    return [make_sam_result(polygons)]


def _write_gt(path: Path, shapes: list[tuple[str, str, list]], width: int, height: int) -> Path:
    """Write a minimal LabelMe ground-truth JSON; shapes = [(label, type, points)]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": "5.8.1",
        "flags": {},
        "shapes": [
            {
                "label": label,
                "points": [[float(x), float(y)] for x, y in points],
                "group_id": None,
                "description": "",
                "shape_type": shape_type,
                "flags": {},
            }
            for label, shape_type, points in shapes
        ],
        "imagePath": f"../images/{path.stem}.jpg",
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }
    import json

    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_sam_pipeline_exports_polygons_and_updates_review_queue(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(200, 200))
    write_image("images/b.jpg", size=(200, 200))

    calls = {"n": 0}

    def detector(kwargs):
        calls["n"] += 1
        if calls["n"] == 1:  # a.jpg
            return [
                make_result(
                    [
                        (20, 20, 180, 180, 0.9, 0),   # person -> kept, renamed
                        (50, 50, 150, 150, 0.4, 1),   # car -> kept, low confidence
                        (10, 10, 40, 40, 0.7, 16),    # dog -> filtered out by classes
                    ]
                )
            ]
        return [make_result([(30, 30, 170, 170, 0.9, 0)])]  # b.jpg: person

    sam = FakeSamModel(handler=_sam_handler)
    settings = Settings(
        images=tmp_path / "images",
        output=tmp_path / "out",
        sam_model="fake-sam.pt",
        classes=("person", "car"),
        class_map={"person": "pedestrian"},
        simplify=2.0,
        low_conf=0.5,
    )
    messages = []
    run = run_annotation(
        settings, model=FakeModel(detector), sam_model=sam, progress=False, echo=messages.append
    )

    # --- pipeline metadata ---------------------------------------------------
    assert run.pipeline == "yolo_sam" and run.sam_model == "fake-sam.pt"
    assert run.task == "detect"
    assert (run.review_queue_pending, run.review_queue_reviewed, run.review_queue_total) == (1, 0, 1)
    assert run.review_queue_dir == tmp_path / "out" / "review_queue"

    # --- SAM was prompted only with kept/filtered boxes (one call per image) --
    assert len(sam.calls) == 2
    assert sam.prompts[0] == [[20.0, 20.0, 180.0, 180.0], [50.0, 50.0, 150.0, 150.0]]
    assert sam.prompts[1] == [[30.0, 30.0, 170.0, 170.0]]
    assert all(call["verbose"] is False and "device" not in call for call in sam.calls)
    assert sam.calls[0]["source"].size == (200, 200)

    # --- exported JSON: every shape is a simplified polygon ------------------
    out = tmp_path / "out"
    data_a = load_labelme_json(out / "a.json")
    assert [s["label"] for s in data_a["shapes"]] == ["pedestrian", "car"]
    for shape in data_a["shapes"]:
        assert shape["shape_type"] == "polygon"
        assert 3 <= len(shape["points"]) < 60  # 60-point circle was simplified
        for x, y in shape["points"]:
            assert 0 <= x <= 200 and 0 <= y <= 200
    assert data_a["imageWidth"] == 200 and data_a["imageHeight"] == 200
    data_b = load_labelme_json(out / "b.json")
    assert [s["label"] for s in data_b["shapes"]] == ["pedestrian"]
    assert data_b["shapes"][0]["shape_type"] == "polygon"

    # --- confidence stats describe the exported polygons ---------------------
    result_a, result_b = run.results
    assert (result_a.image, result_a.num_objects) == ("a.jpg", 2)
    assert result_a.class_counts == {"pedestrian": 1, "car": 1}
    assert result_a.low_conf_objects == 1 and result_a.needs_review is True
    assert result_a.mean_confidence == pytest.approx(0.65)
    assert result_b.needs_review is False and result_b.num_objects == 1

    # --- review queue holds only the low-confidence image --------------------
    queue_dir = out / "review_queue"
    assert any(m.startswith("[review] a.jpg -> review queue") for m in messages)
    assert not any("b.jpg -> review queue" in m for m in messages)
    assert (queue_dir / "images" / "a.jpg").is_file()
    assert not (queue_dir / "images" / "b.jpg").exists()
    queued_json = load_labelme_json(queue_dir / "annotations" / "a.json")
    assert queued_json["imagePath"] == "../images/a.jpg"
    assert (queue_dir / "annotations" / queued_json["imagePath"]).resolve().is_file()
    assert queued_json["shapes"] == data_a["shapes"]
    items = load_queue(queue_dir)
    assert [(it.rank, it.image, it.status) for it in items] == [(1, "a.jpg", "pending")]
    assert "low_conf_objects=1/2" in items[0].reasons

    # --- reports / console summary -------------------------------------------
    summary = _read_summary(out / "report_summary.csv")
    assert summary["pipeline"] == "yolo_sam"
    assert summary["sam_model"] == "fake-sam.pt"
    assert summary["review_queue_pending"] == "1"
    assert summary["review_queue_reviewed"] == "0"
    assert summary["review_queue_total"] == "1"
    text = format_summary(run)
    assert "Pipeline          : YOLO + SAM (fake-sam.pt)" in text
    assert f"Review queue      : 1 pending, 0 reviewed -> {queue_dir}" in text


def test_sam_is_not_called_when_no_boxes_survive_and_failures_are_isolated(tmp_path: Path, write_image):
    write_image("images/empty.jpg", size=(100, 80))
    write_image("images/fail.jpg", size=(140, 80))
    write_image("images/ok.jpg", size=(120, 80))

    def detector(kwargs):
        width = kwargs["source"].size[0]
        if width == 140:  # fail.jpg: SAM will blow up for this image
            return [make_result([(5, 5, 50, 50, 0.9, 0)])]
        if width == 120:  # ok.jpg
            return [make_result([(10, 10, 100, 70, 0.9, 0)])]
        return [make_boxless_result()]  # empty.jpg -> nothing to prompt SAM with

    def sam_handler(kwargs):
        if kwargs["source"].size == (140, 80):
            raise RuntimeError("SAM exploded")
        return _sam_handler(kwargs)

    sam = FakeSamModel(handler=sam_handler)
    settings = Settings(
        images=tmp_path / "images", output=tmp_path / "out", sam_model="fake.pt", low_conf=0.5
    )
    messages: list[str] = []
    run = run_annotation(
        settings, model=FakeModel(detector), sam_model=sam, progress=False, echo=messages.append
    )

    by_name = {r.image: r for r in run.results}
    assert by_name["empty.jpg"].status == "processed" and by_name["empty.jpg"].num_objects == 0
    assert by_name["ok.jpg"].status == "processed" and by_name["ok.jpg"].num_objects == 1
    assert by_name["fail.jpg"].status == "failed"
    assert "SAM inference failed" in by_name["fail.jpg"].error and "SAM exploded" in by_name["fail.jpg"].error
    assert any(m.startswith("[failed] fail.jpg") for m in messages)
    # SAM was never called for the image with no boxes.
    assert all(call["source"].size != (100, 80) for call in sam.calls)
    assert len(sam.calls) == 2
    assert load_labelme_json(tmp_path / "out" / "empty.json")["shapes"] == []
    assert load_labelme_json(tmp_path / "out" / "ok.json")["shapes"][0]["shape_type"] == "polygon"
    assert not (tmp_path / "out" / "fail.json").exists()
    assert run.status_counts()["failed"] == 1 and run.pipeline == "yolo_sam"


def test_sam_model_is_loaded_from_settings_when_not_injected(tmp_path: Path, write_image, monkeypatch):
    write_image("images/a.jpg", size=(100, 80))
    loaded: list[str] = []
    fake_sam = FakeSamModel(handler=_sam_handler)

    def fake_load_sam(name: str):
        loaded.append(name)
        return fake_sam

    monkeypatch.setattr(pipeline, "load_sam", fake_load_sam)
    settings = Settings(
        images=tmp_path / "images", output=tmp_path / "out", model="yolo.pt", sam_model="sam2.1_t.pt"
    )
    run = run_annotation(
        settings,
        model=FakeModel(handler=lambda kw: make_result([(10, 10, 90, 70, 0.9, 0)])),
        progress=False,
        echo=lambda _: None,
    )
    assert loaded == ["sam2.1_t.pt"]
    assert len(fake_sam.calls) == 1
    shapes = load_labelme_json(tmp_path / "out" / "a.json")["shapes"]
    assert [s["shape_type"] for s in shapes] == ["polygon"]
    assert run.pipeline == "yolo_sam"


def test_sam_load_error_aborts_before_inference(tmp_path: Path, write_image, monkeypatch):
    write_image("images/a.jpg", size=(100, 80))
    model = FakeModel(handler=lambda kw: make_result([(10, 10, 90, 70, 0.9, 0)]))

    def failing_load(name: str):
        raise ModelLoadError(f"could not load SAM model {name!r}")

    monkeypatch.setattr(pipeline, "load_sam", failing_load)
    settings = Settings(
        images=tmp_path / "images", output=tmp_path / "out", sam_model="missing-sam.pt"
    )
    with pytest.raises(ModelLoadError, match="could not load SAM model"):
        run_annotation(settings, model=model, progress=False, echo=lambda _: None)
    assert model.calls == []
    assert not (tmp_path / "out" / "a.json").exists()


def test_review_queue_lifecycle_across_runs(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    write_image("images/b.jpg", size=(120, 80))

    def detector(a_conf: float, b_conf: float):
        def handler(kwargs):
            if kwargs["source"].size == (100, 80):
                return [make_result([(10, 10, 50, 50, a_conf, 0)])]
            return [make_result([(10, 10, 60, 60, b_conf, 0)])]

        return FakeModel(handler)

    queue_dir = tmp_path / "out" / "review_queue"

    # Run 1: a.jpg low confidence, b.jpg fine.
    run1, _ = _run(tmp_path, detector(0.4, 0.9))
    assert (run1.review_queue_pending, run1.review_queue_reviewed) == (1, 0)
    assert [it.image for it in load_queue(queue_dir)] == ["a.jpg"]

    # Human reviews a.jpg.
    assert mark_reviewed(queue_dir, "a.jpg") is True

    # Run 2 (resume, nothing regenerated): reviewed state is preserved.
    run2, messages2 = _run(tmp_path, detector(0.4, 0.9))
    assert run2.status_counts()["skipped_existing"] == 2
    assert (run2.review_queue_pending, run2.review_queue_reviewed, run2.review_queue_total) == (0, 1, 1)
    assert [(it.image, it.status) for it in load_queue(queue_dir)] == [("a.jpg", "reviewed")]
    assert not any(m.startswith("[review]") for m in messages2)

    # Run 3 (overwrite): a.jpg is still low-confidence -> regenerated item is reopened.
    run3, messages3 = _run(tmp_path, detector(0.45, 0.9), overwrite=True)
    assert (run3.review_queue_pending, run3.review_queue_reviewed, run3.review_queue_total) == (1, 0, 1)
    assert [(it.image, it.status) for it in load_queue(queue_dir)] == [("a.jpg", "pending")]
    assert run3.review_queue_dir == queue_dir

    # Run 4 (overwrite): everything is confident now -> queue is emptied and copies removed.
    run4, _ = _run(tmp_path, detector(0.9, 0.9), overwrite=True)
    assert (run4.review_queue_pending, run4.review_queue_reviewed, run4.review_queue_total) == (0, 0, 0)
    assert load_queue(queue_dir) == []
    assert not (queue_dir / "images" / "a.jpg").exists()
    assert not (queue_dir / "annotations" / "a.json").exists()
    assert (queue_dir / "queue.csv").is_file()
    rows = _read_queue_csv(queue_dir)
    assert rows == []


def _read_queue_csv(queue_dir: Path) -> list[dict[str, str]]:
    with open(queue_dir / "queue.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_custom_review_queue_location(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    custom = tmp_path / "elsewhere" / "my_queue"
    run, _ = _run(
        tmp_path,
        FakeModel(handler=lambda kw: make_result([(10, 10, 50, 50, 0.4, 0)])),
        review_queue=custom,
    )
    assert run.review_queue_dir == custom
    assert (custom / "queue.json").is_file() and (custom / "images" / "a.jpg").is_file()
    assert not (tmp_path / "out" / "review_queue").exists()


def test_recursive_sam_queue_and_evaluation_paths(tmp_path: Path, write_image):
    from yolo_auto_annotate.evaluate import evaluate_predictions

    write_image("images/sub/x.jpg", size=(100, 80))
    write_image("images/y.jpg", size=(120, 80))
    gt_dir = tmp_path / "gt"
    _write_gt(gt_dir / "sub" / "x.json", [("person", "rectangle", [(5, 5), (40, 40)])], 100, 80)
    _write_gt(gt_dir / "y.json", [("person", "rectangle", [(5, 5), (40, 40)])], 120, 80)

    def detector(kwargs):
        if kwargs["source"].size == (100, 80):  # sub/x.jpg -> low confidence
            return [make_result([(5, 5, 40, 40, 0.4, 0)])]
        return [make_result([(5, 5, 40, 40, 0.9, 0)])]  # y.jpg -> confident

    sam = FakeSamModel(handler=_sam_handler)
    settings = Settings(
        images=tmp_path / "images",
        output=tmp_path / "out",
        recursive=True,
        sam_model="fake.pt",
        gt_dir=gt_dir,
    )
    run = run_annotation(
        settings, model=FakeModel(detector), sam_model=sam, progress=False, echo=lambda _: None
    )
    queue_dir = tmp_path / "out" / "review_queue"
    items = load_queue(queue_dir)
    assert [(it.image, it.queued_image, it.queued_json) for it in items] == [
        ("sub/x.jpg", "images/sub/x.jpg", "annotations/sub/x.json")
    ]
    queued_json = load_labelme_json(queue_dir / "annotations" / "sub" / "x.json")
    assert queued_json["imagePath"] == "../../images/sub/x.jpg"
    assert (queue_dir / "annotations" / "sub" / queued_json["imagePath"]).resolve().is_file()

    # Evaluation matches recursive GT paths and compares SAM polygon masks against
    # rectangle GT; verify files & structure here (IoU numbers are covered in test_evaluate).
    assert run.evaluation is not None
    assert (tmp_path / "out" / "evaluation" / "metrics.json").is_file()
    metrics = run.evaluation.metrics
    assert metrics["images"]["total"] == 2 and metrics["images"]["evaluated"] == 2
    assert metrics["overall"]["gt_objects"] == 2 and metrics["overall"]["pred_objects"] == 2
    # The SAM circle touches the box only near the middle: IoU is well below 1.
    assert 0.0 < metrics["overall"]["mask_iou"] < 1.0
    assert metrics["images"]["gt_without_image"] == 0


# ---------------------------------------------------------------------------
# v2: evaluation wiring in the pipeline
# ---------------------------------------------------------------------------


def test_pipeline_writes_evaluation_reports_and_summary(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(200, 200))
    write_image("images/b.jpg", size=(200, 200))
    gt_dir = tmp_path / "gt"
    _write_gt(
        gt_dir / "a.json",
        [
            ("person", "rectangle", [(20, 20), (180, 180)]),
            ("car", "rectangle", [(120, 100), (160, 140)]),
        ],
        200,
        200,
    )
    _write_gt(gt_dir / "b.json", [("dog", "rectangle", [(100, 50), (200, 150)])], 200, 200)

    calls = {"n": 0}

    def detector(kwargs):
        calls["n"] += 1
        if calls["n"] == 1:  # a.jpg
            return [
                make_result(
                    [
                        (20, 20, 180, 180, 0.9, 0),  # person -> TP
                        (10, 10, 60, 60, 0.4, 1),    # car -> FP (GT car is elsewhere)
                    ]
                )
            ]
        return [make_result([(100, 50, 200, 150, 0.9, 0)])]  # b.jpg: person vs GT dog

    run, messages = _run(tmp_path, FakeModel(detector), gt_dir=gt_dir)

    out = tmp_path / "out"
    evaluation = run.evaluation
    assert evaluation is not None
    assert evaluation.metrics_path == out / "evaluation" / "metrics.json"
    for name in ("metrics.json", "per_image.csv", "per_class.csv", "failed_cases.csv"):
        assert (out / "evaluation" / name).is_file()

    overall = evaluation.metrics["overall"]
    assert (overall["gt_objects"], overall["pred_objects"]) == (3, 3)
    assert (overall["tp"], overall["fp"], overall["fn"]) == (1, 2, 2)
    assert overall["precision"] == pytest.approx(1 / 3)
    assert overall["recall"] == pytest.approx(1 / 3)
    assert overall["f1"] == pytest.approx(1 / 3)
    assert overall["mask_iou"] == 1.0
    assert overall["mask_iou_over_gt"] == pytest.approx(1 / 3)
    assert overall["failed_cases"] == 4
    assert evaluation.metrics["failed_cases"]["counts"] == {
        "false_negative": 2,
        "false_positive": 2,
    }
    # Pipeline echoes evaluation failures as [eval] lines.
    assert any(m.startswith("[eval] a.jpg: false_positive [car]") for m in messages)
    assert any(m.startswith("[eval] b.jpg: false_positive [person]") for m in messages)

    # Summary CSV gains an "eval" section.
    with open(out / "report_summary.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))[1:]
    eval_rows = {key: value for section, key, value in rows if section == "eval"}
    assert eval_rows["precision"] == "0.3333"
    assert eval_rows["recall"] == "0.3333"
    assert eval_rows["f1"] == "0.3333"
    assert eval_rows["mask_iou"] == "1.0000"
    assert eval_rows["mask_iou_over_gt"] == "0.3333"
    assert eval_rows["tp"] == "1" and eval_rows["fp"] == "2" and eval_rows["fn"] == "2"
    assert eval_rows["failed_cases"] == "4"
    assert eval_rows["iou_threshold"] == "0.5"
    assert [r for r in rows if r and r[0] == "eval"][-1] == ["eval", "iou_threshold", "0.5"]

    text = format_summary(run)
    assert (
        "Evaluation        : precision=0.3333 recall=0.3333 f1=0.3333 mask_iou=1.0000 "
        "(TP=1 FP=2 FN=2, IoU>=0.50)" in text
    )
    assert "Failed cases      : 4 (false_negative=2, false_positive=2)" in text
    assert f"Evaluation report : {out / 'evaluation' / 'metrics.json'}" in text


def test_pipeline_custom_eval_iou_threshold(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    gt_dir = tmp_path / "gt"
    # GT rectangle shifted 25px relative to the 41x41 prediction: overlap 16x41, IoU ~= 0.242.
    _write_gt(gt_dir / "a.json", [("person", "rectangle", [(25, 0), (65, 40)])], 100, 80)
    model = FakeModel(handler=lambda kw: make_result([(0, 0, 40, 40, 0.9, 0)]))

    loose, _ = _run(tmp_path, model, gt_dir=gt_dir, eval_iou=0.2)
    assert loose.evaluation is not None
    assert loose.evaluation.metrics["iou_threshold"] == 0.2
    assert loose.evaluation.metrics["overall"]["tp"] == 1

    strict, _ = _run(tmp_path, FakeModel(handler=model.handler), gt_dir=gt_dir, eval_iou=0.3)
    assert strict.evaluation is not None
    assert strict.evaluation.metrics["overall"]["tp"] == 0
    assert strict.evaluation.metrics["overall"]["fp"] == 1
    assert strict.evaluation.metrics["overall"]["fn"] == 1


def test_pipeline_skipped_existing_images_are_still_evaluated(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    gt_dir = tmp_path / "gt"
    _write_gt(gt_dir / "a.json", [("person", "rectangle", [(10, 10), (50, 50)])], 100, 80)
    model = FakeModel(handler=lambda kw: make_result([(10, 10, 50, 50, 0.9, 0)]))

    first, _ = _run(tmp_path, model)
    assert first.evaluation is None
    assert not (tmp_path / "out" / "evaluation").exists()

    second, _ = _run(tmp_path, FakeModel(), gt_dir=gt_dir)
    assert second.status_counts()["skipped_existing"] == 1
    assert second.evaluation is not None
    assert second.evaluation.metrics["overall"]["tp"] == 1
    assert second.evaluation.metrics["overall"]["precision"] == 1.0


def test_pipeline_gt_dir_errors_abort_before_inference(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    model = FakeModel(handler=lambda kw: make_result([(1, 2, 30, 40, 0.9, 0)]))
    with pytest.raises(FileNotFoundError, match="ground-truth folder does not exist"):
        _run(tmp_path, model, gt_dir=tmp_path / "missing_gt")
    gt_file = tmp_path / "gt.txt"
    gt_file.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError, match="not a folder"):
        _run(tmp_path, model, gt_dir=gt_file)
    assert model.calls == []
    assert not (tmp_path / "out").exists()
