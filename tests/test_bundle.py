"""Tests for the self-contained review zip builder."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from fakes import FakeModel, make_result
from yolo_auto_annotate.bundle import build_review_zip
from yolo_auto_annotate.config import Settings
from yolo_auto_annotate.pipeline import run_annotation


def _annotate(tmp_path: Path, *, recursive: bool = False) -> tuple[Path, Path]:
    images = tmp_path / "images"
    out = tmp_path / "out"
    images.mkdir(exist_ok=True)
    model = FakeModel(handler=lambda kw: make_result([(10, 10, 60, 50, 0.9, 0)]))
    settings = Settings(images=images, output=out, recursive=recursive)
    run_annotation(settings, model=model, progress=False, echo=lambda _: None)
    return images, out


def _names(zip_path: Path) -> list[str]:
    with zipfile.ZipFile(zip_path) as archive:
        return sorted(archive.namelist())


def test_zip_contains_annotations_reports_and_images(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    write_image("images/b.png", size=(120, 60))
    images, out = _annotate(tmp_path)
    zip_path = tmp_path / "review" / "annotations.zip"

    result = build_review_zip(out, images, zip_path)

    assert result == zip_path
    assert _names(zip_path) == [
        "annotations/a.json",
        "annotations/b.json",
        "annotations/report.csv",
        "annotations/report_summary.csv",
        "images/a.jpg",
        "images/b.png",
    ]
    # No temp files left next to the zip.
    assert [p.name for p in zip_path.parent.iterdir()] == ["annotations.zip"]


def test_extracted_zip_is_self_contained_for_labelme(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    images, out = _annotate(tmp_path)
    original_json_bytes = (out / "a.json").read_bytes()
    zip_path = build_review_zip(out, images, tmp_path / "bundle.zip")

    extract_dir = tmp_path / "extracted"
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extract_dir)

    data = json.loads((extract_dir / "annotations" / "a.json").read_text(encoding="utf-8"))
    assert data["imagePath"] == "../images/a.jpg"
    resolved = (extract_dir / "annotations" / data["imagePath"]).resolve()
    assert resolved.is_file()
    assert resolved.read_bytes() == (images / "a.jpg").read_bytes()
    assert [s["label"] for s in data["shapes"]] == ["person"]
    assert data["imageWidth"] == 100 and data["imageHeight"] == 80

    # The annotations on disk are untouched.
    assert (out / "a.json").read_bytes() == original_json_bytes


def test_zip_without_images_keeps_json_unchanged(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    images, out = _annotate(tmp_path)
    original_json_bytes = (out / "a.json").read_bytes()

    zip_path = build_review_zip(out, images, tmp_path / "bundle.zip", include_images=False)

    assert _names(zip_path) == [
        "annotations/a.json",
        "annotations/report.csv",
        "annotations/report_summary.csv",
    ]
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.read("annotations/a.json") == original_json_bytes


def test_recursive_layout_rewrites_nested_image_paths(tmp_path: Path, write_image):
    write_image("images/sub/x.jpg", size=(90, 70))
    write_image("images/top.jpg", size=(80, 60))
    images, out = _annotate(tmp_path, recursive=True)
    zip_path = build_review_zip(out, images, tmp_path / "bundle.zip")

    assert _names(zip_path) == [
        "annotations/report.csv",
        "annotations/report_summary.csv",
        "annotations/sub/x.json",
        "annotations/top.json",
        "images/sub/x.jpg",
        "images/top.jpg",
    ]
    extract_dir = tmp_path / "extracted"
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extract_dir)
    nested = json.loads((extract_dir / "annotations" / "sub" / "x.json").read_text(encoding="utf-8"))
    top = json.loads((extract_dir / "annotations" / "top.json").read_text(encoding="utf-8"))
    assert nested["imagePath"] == "../../images/sub/x.jpg"
    assert top["imagePath"] == "../images/top.jpg"
    assert (extract_dir / "annotations" / "sub" / nested["imagePath"]).resolve().is_file()
    assert (extract_dir / "annotations" / top["imagePath"]).resolve().is_file()


def test_images_outside_image_dir_are_bundled_by_name_with_collision_suffix(tmp_path: Path):
    outside_a = tmp_path / "elsewhere_a"
    outside_b = tmp_path / "elsewhere_b"
    outside_a.mkdir()
    outside_b.mkdir()
    from PIL import Image

    Image.new("RGB", (30, 20), (255, 0, 0)).save(outside_a / "pic.jpg")
    Image.new("RGB", (40, 20), (0, 255, 0)).save(outside_b / "pic.jpg")

    out = tmp_path / "out"
    (out / "one").mkdir(parents=True)
    (out / "two").mkdir(parents=True)
    base = {"version": "5.8.1", "flags": {}, "imageData": None, "imageHeight": 20}
    for folder, rel_image, width in (
        (out / "one", "../../elsewhere_a/pic.jpg", 30),
        (out / "two", "../../elsewhere_b/pic.jpg", 40),
    ):
        data = dict(base, imagePath=rel_image, imageWidth=width, shapes=[])
        (folder / "a.json").write_text(json.dumps(data), encoding="utf-8")

    zip_path = build_review_zip(out, tmp_path / "images", tmp_path / "bundle.zip")

    assert _names(zip_path) == [
        "annotations/one/a.json",
        "annotations/two/a.json",
        "images/pic.jpg",
        "images/pic_2.jpg",
    ]
    extract_dir = tmp_path / "extracted"
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extract_dir)
    one = json.loads((extract_dir / "annotations" / "one" / "a.json").read_text(encoding="utf-8"))
    two = json.loads((extract_dir / "annotations" / "two" / "a.json").read_text(encoding="utf-8"))
    assert one["imagePath"] == "../../images/pic.jpg"
    assert two["imagePath"] == "../../images/pic_2.jpg"
    assert (extract_dir / "annotations" / "one" / one["imagePath"]).resolve().is_file()
    assert (extract_dir / "annotations" / "two" / two["imagePath"]).resolve().is_file()


def test_missing_referenced_image_is_left_unbundled(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    images, out = _annotate(tmp_path)
    (images / "a.jpg").unlink()  # image vanished after annotation

    zip_path = build_review_zip(out, images, tmp_path / "bundle.zip")

    assert _names(zip_path) == [
        "annotations/a.json",
        "annotations/report.csv",
        "annotations/report_summary.csv",
    ]


def test_zip_replaces_existing_zip_atomically(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    images, out = _annotate(tmp_path)
    zip_path = tmp_path / "bundle.zip"
    zip_path.write_bytes(b"stale junk")

    build_review_zip(out, images, zip_path)

    assert zipfile.is_zipfile(zip_path)
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".bundle")] == []


def test_errors(tmp_path: Path, write_image):
    images, out = _annotate(tmp_path)
    with pytest.raises(FileNotFoundError):
        build_review_zip(tmp_path / "missing", images, tmp_path / "x.zip")
    directory_target = tmp_path / "already_a_dir.zip"
    directory_target.mkdir()
    with pytest.raises(IsADirectoryError):
        build_review_zip(out, images, directory_target)

    (out / "broken.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid LabelMe JSON"):
        build_review_zip(out, images, tmp_path / "x.zip")
    assert not (tmp_path / "x.zip").exists()


def test_empty_output_dir_makes_empty_zip(tmp_path: Path):
    (tmp_path / "out").mkdir()
    zip_path = build_review_zip(tmp_path / "out", tmp_path / "images", tmp_path / "bundle.zip")
    assert _names(zip_path) == []


# ---------------------------------------------------------------------------
# v2: review queue + evaluation folders in the bundle
# ---------------------------------------------------------------------------


def _annotate_v2(tmp_path: Path, *, with_eval: bool = True, queue_dir: Path | None = None) -> tuple[Path, Path]:
    """a.jpg is low-confidence (queued), b.jpg is confident; optional GT evaluation."""
    from fakes import FakeSamModel, make_sam_result

    images = tmp_path / "images"
    out = tmp_path / "out"
    images.mkdir(exist_ok=True)

    def detector(kwargs):
        if kwargs["source"].size == (100, 80):
            return [make_result([(10, 10, 60, 50, 0.4, 0)])]  # flagged
        return [make_result([(10, 10, 60, 50, 0.9, 0)])]

    sam = FakeSamModel(
        handler=lambda kw: [make_sam_result([[(10, 10), (60, 10), (60, 50), (10, 50)] for _ in kw["bboxes"]])]
    )
    gt_dir = None
    if with_eval:
        gt_dir = tmp_path / "gt"
        gt_dir.mkdir()
        data = {
            "version": "5.8.1", "flags": {},
            "shapes": [{
                "label": "person", "points": [[10.0, 10.0], [60.0, 50.0]], "group_id": None,
                "description": "", "shape_type": "rectangle", "flags": {},
            }],
            "imagePath": "x.jpg", "imageData": None, "imageHeight": 80, "imageWidth": 100,
        }
        (gt_dir / "a.json").write_text(json.dumps(data), encoding="utf-8")
    settings = Settings(
        images=images,
        output=out,
        model="yolo.pt",
        sam_model="fake-sam.pt",
        review_queue=queue_dir,
        gt_dir=gt_dir,
    )
    run_annotation(settings, model=FakeModel(detector, task="detect"), sam_model=sam, progress=False, echo=lambda _: None)
    return images, out


def test_zip_bundles_review_queue_and_evaluation_outside_annotations(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    write_image("images/b.jpg", size=(120, 80))
    images, out = _annotate_v2(tmp_path)

    # Pre-conditions from the pipeline.
    assert (out / "review_queue" / "queue.json").is_file()
    assert (out / "evaluation" / "metrics.json").is_file()

    zip_path = build_review_zip(out, images, tmp_path / "bundle.zip")

    assert _names(zip_path) == [
        "annotations/a.json",
        "annotations/b.json",
        "annotations/report.csv",
        "annotations/report_summary.csv",
        "evaluation/failed_cases.csv",
        "evaluation/metrics.json",
        "evaluation/per_class.csv",
        "evaluation/per_image.csv",
        "images/a.jpg",
        "images/b.jpg",
        "review_queue/annotations/a.json",
        "review_queue/images/a.jpg",
        "review_queue/queue.csv",
        "review_queue/queue.json",
    ]
    extract_dir = tmp_path / "extracted"
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extract_dir)
    # Annotation JSONs are rewritten as usual.
    data = json.loads((extract_dir / "annotations" / "a.json").read_text(encoding="utf-8"))
    assert data["imagePath"] == "../images/a.jpg"
    assert (extract_dir / "annotations" / data["imagePath"]).resolve().is_file()
    # Queued JSON still points at the queued image copy inside the zip.
    queued = json.loads((extract_dir / "review_queue" / "annotations" / "a.json").read_text(encoding="utf-8"))
    assert queued["imagePath"] == "../images/a.jpg"
    assert (extract_dir / "review_queue" / "annotations" / queued["imagePath"]).resolve().is_file()
    assert json.loads((extract_dir / "evaluation" / "metrics.json").read_text(encoding="utf-8"))["overall"]["tp"] == 1


def test_zip_omits_review_queue_when_empty_and_no_evaluation(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    images, out = _annotate(tmp_path)  # confident image, no GT
    assert (out / "review_queue").is_dir() and (out / "evaluation").exists() is False

    zip_path = build_review_zip(out, images, tmp_path / "bundle.zip")

    names = _names(zip_path)
    assert names == [
        "annotations/a.json",
        "annotations/report.csv",
        "annotations/report_summary.csv",
        "images/a.jpg",
    ]
    assert not any(name.startswith(("review_queue/", "evaluation/")) for name in names)


def test_zip_with_custom_queue_dir_outside_output(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    write_image("images/b.jpg", size=(120, 80))
    custom_queue = tmp_path / "custom_queue"
    images, out = _annotate_v2(tmp_path, with_eval=False, queue_dir=custom_queue)
    assert (custom_queue / "queue.json").is_file()
    assert not (out / "review_queue").exists()

    zip_path = build_review_zip(out, images, tmp_path / "bundle.zip", queue_dir=custom_queue)

    assert _names(zip_path) == [
        "annotations/a.json",
        "annotations/b.json",
        "annotations/report.csv",
        "annotations/report_summary.csv",
        "images/a.jpg",
        "images/b.jpg",
        "review_queue/annotations/a.json",
        "review_queue/images/a.jpg",
        "review_queue/queue.csv",
        "review_queue/queue.json",
    ]


def test_zip_excludes_custom_named_queue_inside_output_from_annotation_scan(tmp_path: Path, write_image):
    write_image("images/a.jpg", size=(100, 80))
    write_image("images/b.jpg", size=(120, 80))
    custom_queue = tmp_path / "out" / "qa_queue"
    images, out = _annotate_v2(tmp_path, with_eval=False, queue_dir=custom_queue)

    zip_path = build_review_zip(out, images, tmp_path / "bundle.zip", queue_dir=custom_queue)

    names = _names(zip_path)
    # The custom queue's JSONs are not scanned as annotations ...
    assert "annotations/qa_queue/annotations/a.json" not in names
    # ... and are shipped under the canonical review_queue/ prefix instead.
    assert "review_queue/annotations/a.json" in names
    assert "review_queue/images/a.jpg" in names
    assert "annotations/a.json" in names and "annotations/b.json" in names
