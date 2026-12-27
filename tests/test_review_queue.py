"""Tests for the persistent human review queue (v2)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from yolo_auto_annotate.labelme import Annotation, Shape, relative_image_path, write_labelme_json
from yolo_auto_annotate.review_queue import (
    QUEUE_COLUMNS,
    STATUS_PENDING,
    STATUS_REVIEWED,
    ReviewCandidate,
    load_queue,
    mark_reviewed,
    update_review_queue,
)


def _read_queue_csv(queue_dir: Path) -> list[dict[str, str]]:
    with open(queue_dir / "queue.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _make_source(tmp_path: Path, rel_image: str, label: str = "person") -> tuple[Path, Path, Path]:
    """Create image + LabelMe JSON (as the pipeline would) for ``rel_image``."""
    images = tmp_path / "images"
    out = tmp_path / "out"
    image_path = images / rel_image
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(b"fake image bytes for " + rel_image.encode())
    json_path = out / Path(rel_image).with_suffix(".json")
    annotation = Annotation(
        image_path=relative_image_path(image_path, json_path),
        image_width=100,
        image_height=80,
        shapes=(Shape(label=label, points=((1.0, 2.0), (30.0, 40.0)), shape_type="rectangle"),),
    )
    write_labelme_json(annotation, json_path, overwrite=True)
    return images, out, image_path


def test_update_creates_manifest_queue_files_and_rewritten_json(tmp_path: Path):
    images, out, _ = _make_source(tmp_path, "sub/horse.jpg")
    queue_dir = tmp_path / "queue"
    messages: list[str] = []

    result = update_review_queue(
        queue_dir,
        image_dir=images,
        candidates=[
            ReviewCandidate(
                image="sub/horse.jpg",
                json_path=str(out / "sub" / "horse.json"),
                num_objects=2,
                low_conf_objects=1,
                mean_confidence=0.55,
                min_confidence=0.3,
                objects={"horses": 1, "person": 1},
                reasons=("low_conf_objects=1/2",),
            )
        ],
        echo=messages.append,
    )

    assert result.queue_dir == queue_dir
    assert (result.pending, result.reviewed, result.total) == (1, 0, 1)
    assert result.items[0].rank == 1 and result.items[0].status == STATUS_PENDING
    assert any(m.startswith("[review] sub/horse.jpg -> review queue") for m in messages)

    # Manifest CSV / JSON
    rows = _read_queue_csv(queue_dir)
    assert list(rows[0].keys()) == QUEUE_COLUMNS
    assert rows[0]["status"] == "pending"
    assert rows[0]["image"] == "sub/horse.jpg"
    assert rows[0]["reason"] == "low_conf_objects=1/2"
    assert rows[0]["mean_confidence"] == "0.5500"
    assert rows[0]["min_confidence"] == "0.3000"
    assert rows[0]["objects"] == "horses:1;person:1"
    assert rows[0]["queued_image"] == "images/sub/horse.jpg"
    assert rows[0]["queued_json"] == "annotations/sub/horse.json"
    manifest = json.loads((queue_dir / "queue.json").read_text(encoding="utf-8"))
    assert manifest["counts"] == {"pending": 1, "reviewed": 0, "total": 1}
    assert manifest["items"][0]["reason"] == "low_conf_objects=1/2"

    # Image copy + LabelMe JSON copy with imagePath pointing at the queued image.
    queued_image = queue_dir / "images" / "sub" / "horse.jpg"
    queued_json = queue_dir / "annotations" / "sub" / "horse.json"
    assert queued_image.read_bytes() == (images / "sub" / "horse.jpg").read_bytes()
    data = json.loads(queued_json.read_text(encoding="utf-8"))
    assert data["imagePath"] == "../../images/sub/horse.jpg"
    assert (queued_json.parent / data["imagePath"]).resolve() == queued_image.resolve()
    assert [s["label"] for s in data["shapes"]] == ["person"]
    # The source JSON is untouched and still resolves to the original image.
    source = json.loads((out / "sub" / "horse.json").read_text(encoding="utf-8"))
    assert (out / "sub" / source["imagePath"]).resolve() == (images / "sub" / "horse.jpg").resolve()
    assert queued_image.resolve() != (images / "sub" / "horse.jpg").resolve()
    assert source["shapes"] == data["shapes"]


def test_pending_items_are_ranked_by_mean_then_min_confidence(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    queue_dir = tmp_path / "queue"

    def cand(image: str, mean: float | None, min_conf: float | None = None) -> ReviewCandidate:
        return ReviewCandidate(
            image=image, json_path="missing.json", num_objects=1, low_conf_objects=1,
            mean_confidence=mean, min_confidence=min_conf or mean,
        )

    result = update_review_queue(
        queue_dir,
        image_dir=images,
        candidates=[
            cand("z.jpg", 0.7),
            cand("a.jpg", 0.4, 0.2),
            cand("m.jpg", 0.4, 0.1),
            cand("none.jpg", None),
        ],
    )
    assert [(it.rank, it.image) for it in result.items] == [
        (1, "m.jpg"), (2, "a.jpg"), (3, "z.jpg"), (4, "none.jpg"),
    ]
    rows = _read_queue_csv(queue_dir)
    assert [r["image"] for r in rows] == ["m.jpg", "a.jpg", "z.jpg", "none.jpg"]
    assert [r["rank"] for r in rows] == ["1", "2", "3", "4"]
    # Missing images / JSONs do not crash the queue update.
    assert not (queue_dir / "images").exists() or not any(
        p.is_file() for p in (queue_dir / "images").rglob("*")
    )


def test_queue_persists_across_runs_and_preserves_reviewed_state(tmp_path: Path):
    images, out, _ = _make_source(tmp_path, "a.jpg")
    queue_dir = tmp_path / "queue"
    candidate = ReviewCandidate(
        image="a.jpg", json_path=str(out / "a.json"), num_objects=1,
        low_conf_objects=1, mean_confidence=0.4, min_confidence=0.4,
    )
    update_review_queue(queue_dir, image_dir=images, candidates=[candidate])

    # A reviewer marks it reviewed.
    assert mark_reviewed(queue_dir, "a.jpg") is True
    assert load_queue(queue_dir)[0].status == STATUS_REVIEWED

    # Next run (e.g. another image processed, a.jpg skipped as existing):
    # nothing is passed for a.jpg -> its reviewed state and files are kept.
    result = update_review_queue(queue_dir, image_dir=images)
    assert (result.pending, result.reviewed, result.total) == (0, 1, 1)
    assert result.items[0].status == STATUS_REVIEWED
    assert (queue_dir / "images" / "a.jpg").is_file()
    assert (queue_dir / "annotations" / "a.json").is_file()
    assert _read_queue_csv(queue_dir)[0]["status"] == "reviewed"


def test_reprocessed_flagged_image_is_reopened_and_cleared_image_is_removed(tmp_path: Path):
    images, out, _ = _make_source(tmp_path, "a.jpg")
    _make_source(tmp_path, "b.jpg")
    queue_dir = tmp_path / "queue"

    def cand(name: str, mean: float = 0.4) -> ReviewCandidate:
        return ReviewCandidate(
            image=name, json_path=str(out / Path(name).with_suffix(".json")),
            num_objects=1, low_conf_objects=1, mean_confidence=mean, min_confidence=mean,
        )

    update_review_queue(queue_dir, image_dir=images, candidates=[cand("a.jpg"), cand("b.jpg")])
    assert mark_reviewed(queue_dir, "a.jpg") is True

    # a.jpg was regenerated and is still low-confidence -> reopened as pending;
    # b.jpg was regenerated and is fine -> removed from the queue and its copies.
    result = update_review_queue(
        queue_dir,
        image_dir=images,
        candidates=[cand("a.jpg", 0.3)],
        cleared=["b.jpg"],
    )
    assert [(it.image, it.status) for it in result.items] == [("a.jpg", STATUS_PENDING)]
    assert (result.pending, result.reviewed, result.total) == (1, 0, 1)
    assert result.items[0].mean_confidence == 0.3
    assert not (queue_dir / "images" / "b.jpg").exists()
    assert not (queue_dir / "annotations" / "b.json").exists()
    assert (queue_dir / "images" / "a.jpg").is_file()
    # Refreshed annotations on the reopened item.
    assert _read_queue_csv(queue_dir)[0]["status"] == "pending"


def test_mark_reviewed_matches_paths_case_insensitively_and_by_unique_basename(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    queue_dir = tmp_path / "queue"
    candidates = [
        ReviewCandidate(image="d1/img.jpg", json_path="x", num_objects=1, low_conf_objects=1),
        ReviewCandidate(image="d2/img.jpg", json_path="x", num_objects=1, low_conf_objects=1),
        ReviewCandidate(image="only.jpg", json_path="x", num_objects=1, low_conf_objects=1),
    ]
    update_review_queue(queue_dir, image_dir=images, candidates=candidates)

    # Exact path (case-insensitive, forward/back slashes) wins even when basenames collide.
    assert mark_reviewed(queue_dir, "D1\\IMG.JPG") is True
    statuses = {it.image: it.status for it in load_queue(queue_dir)}
    assert statuses == {"d1/img.jpg": STATUS_REVIEWED, "d2/img.jpg": STATUS_PENDING, "only.jpg": STATUS_PENDING}

    # Unique basename resolves.
    assert mark_reviewed(queue_dir, "only.jpg") is True
    assert {it.image: it.status for it in load_queue(queue_dir)}["only.jpg"] == STATUS_REVIEWED

    # Ambiguous basename does not guess.
    assert mark_reviewed(queue_dir, "img.jpg") is False
    # Unknown image.
    assert mark_reviewed(queue_dir, "nope.jpg") is False

    # Reopen.
    assert mark_reviewed(queue_dir, "d1/img.jpg", reviewed=False) is True
    assert {it.image: it.status for it in load_queue(queue_dir)}["d1/img.jpg"] == STATUS_PENDING


def test_load_queue_tolerates_missing_and_corrupt_manifests(tmp_path: Path):
    assert load_queue(tmp_path / "does-not-exist") == []
    queue_dir = tmp_path / "queue"
    queue_dir.mkdir()
    assert load_queue(queue_dir) == []
    (queue_dir / "queue.json").write_text("{not json", encoding="utf-8")
    assert load_queue(queue_dir) == []
    (queue_dir / "queue.json").write_text(
        json.dumps(
            {
                "items": [
                    "garbage",
                    {"image": ""},
                    {"image": "a.jpg", "status": "weird", "mean_confidence": "bad",
                     "objects": {"person": "2", "broken": "x"}, "reason": "a; b"},
                    {"image": "a.jpg", "status": "pending"},  # duplicate
                    {"image": "b.jpg", "status": "reviewed", "reasons": ["r1", "r2"]},
                ]
            }
        ),
        encoding="utf-8",
    )
    items = load_queue(queue_dir)
    assert [it.image for it in items] == ["a.jpg", "b.jpg"]
    first, second = items
    assert first.status == STATUS_PENDING and first.mean_confidence is None
    assert first.objects == {"person": 2} and first.reasons == ["a", "b"]
    assert second.status == STATUS_REVIEWED and second.reasons == ["r1", "r2"]
