"""Human review queue for low-confidence images.

Flagged images are copied into a self-contained queue folder so a reviewer can
open them straight in LabelMe::

    <queue>/
      queue.csv                  one row per queued image (Excel-friendly)
      queue.json                 machine-readable manifest (status, metrics, reasons)
      images/<relative path>     copy of the image
      annotations/<rel>.json     copy of the LabelMe JSON with imagePath rewritten
                                 to point at ../images/... (source JSON untouched)

The queue persists across runs: re-running a finished/resumed batch keeps
existing entries and their ``pending`` / ``reviewed`` status. Only images
processed in the current run change state -- a regenerated image that is still
low-confidence is (re)opened as ``pending``; a regenerated image that is no
longer low-confidence is removed from the queue.
"""

from __future__ import annotations

import csv
import json
import os
import posixpath
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REVIEW_QUEUE_DIRNAME = "review_queue"
QUEUE_CSV = "queue.csv"
QUEUE_JSON = "queue.json"
QUEUED_IMAGES_DIR = "images"
QUEUED_ANNOTATIONS_DIR = "annotations"
STATUS_PENDING = "pending"
STATUS_REVIEWED = "reviewed"
ALL_QUEUE_STATUSES = (STATUS_PENDING, STATUS_REVIEWED)

QUEUE_COLUMNS = [
    "rank",
    "status",
    "image",
    "reason",
    "num_objects",
    "low_conf_objects",
    "mean_confidence",
    "min_confidence",
    "objects",
    "queued_image",
    "queued_json",
    "source_json",
]


@dataclass(frozen=True)
class ReviewCandidate:
    """A low-confidence image processed in the current run."""

    image: str
    json_path: str
    num_objects: int
    low_conf_objects: int
    mean_confidence: float | None = None
    min_confidence: float | None = None
    objects: Mapping[str, int] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()


@dataclass
class ReviewItem:
    """One entry in the persistent review queue."""

    image: str
    status: str = STATUS_PENDING
    reasons: list[str] = field(default_factory=list)
    num_objects: int = 0
    low_conf_objects: int = 0
    mean_confidence: float | None = None
    min_confidence: float | None = None
    objects: dict[str, int] = field(default_factory=dict)
    queued_image: str = ""
    queued_json: str = ""
    source_json: str = ""
    rank: int = 0


@dataclass
class ReviewQueueResult:
    queue_dir: Path
    pending: int
    reviewed: int
    total: int
    items: list[ReviewItem] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _objects_text(objects: Mapping[str, int]) -> str:
    return ";".join(f"{label}:{count}" for label, count in sorted(objects.items()))


def _fmt_conf(value: float | None) -> str:
    return "" if value is None else f"{value:.4f}"


def _queued_paths(image: str) -> tuple[str, str]:
    """Return ``(queued_image, queued_json)`` relative to the queue folder."""
    rel = posixpath.normpath(image.replace("\\", "/"))
    queued_image = f"{QUEUED_IMAGES_DIR}/{rel}"
    stem, _ = posixpath.splitext(rel)
    queued_json = f"{QUEUED_ANNOTATIONS_DIR}/{stem}.json"
    return queued_image, queued_json


def _priority_key(item: ReviewItem) -> tuple[Any, ...]:
    return (
        item.mean_confidence if item.mean_confidence is not None else 1.0,
        item.min_confidence if item.min_confidence is not None else 1.0,
        item.image.lower(),
        item.image,
    )


def _sorted_items(items: Sequence[ReviewItem]) -> list[ReviewItem]:
    pending = sorted((it for it in items if it.status == STATUS_PENDING), key=_priority_key)
    reviewed = sorted(
        (it for it in items if it.status != STATUS_PENDING),
        key=lambda it: (it.status, it.image.lower(), it.image),
    )
    return pending + reviewed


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


def _copy_atomic(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(source, tmp_path)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Loading / writing manifests
# ---------------------------------------------------------------------------


def _item_from_dict(raw: Mapping[str, Any]) -> ReviewItem | None:
    image = raw.get("image")
    if not isinstance(image, str) or not image.strip():
        return None
    status = raw.get("status") if raw.get("status") in ALL_QUEUE_STATUSES else STATUS_PENDING
    queued_image, queued_json = _queued_paths(image)
    objects_raw = raw.get("objects")
    objects: dict[str, int] = {}
    if isinstance(objects_raw, Mapping):
        for key, value in objects_raw.items():
            try:
                objects[str(key)] = int(value)
            except (TypeError, ValueError):
                continue
    raw_reasons = raw.get("reasons", raw.get("reason", []))
    if isinstance(raw_reasons, str):
        reasons = [part.strip() for part in raw_reasons.split(";") if part.strip()]
    elif isinstance(raw_reasons, Sequence):
        reasons = [str(part) for part in raw_reasons if str(part).strip()]
    else:
        reasons = []

    def _opt_float(value: Any) -> float | None:
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _opt_int(value: Any) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    return ReviewItem(
        image=image,
        status=status,
        reasons=reasons,
        num_objects=_opt_int(raw.get("num_objects")),
        low_conf_objects=_opt_int(raw.get("low_conf_objects")),
        mean_confidence=_opt_float(raw.get("mean_confidence")),
        min_confidence=_opt_float(raw.get("min_confidence")),
        objects=objects,
        queued_image=queued_image,
        queued_json=queued_json,
        source_json=str(raw.get("source_json") or ""),
        rank=_opt_int(raw.get("rank")),
    )


def load_queue(queue_dir: str | Path) -> list[ReviewItem]:
    """Read ``queue.json``; missing or unreadable manifests yield ``[]``."""
    path = Path(queue_dir) / QUEUE_JSON
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    raw_items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(raw_items, list):
        return []
    items: list[ReviewItem] = []
    seen: set[str] = set()
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            continue
        item = _item_from_dict(raw)
        if item is None or item.image in seen:
            continue
        seen.add(item.image)
        items.append(item)
    return items


def _item_to_dict(item: ReviewItem) -> dict[str, Any]:
    return {
        "rank": item.rank,
        "status": item.status,
        "image": item.image,
        "reason": "; ".join(item.reasons),
        "num_objects": item.num_objects,
        "low_conf_objects": item.low_conf_objects,
        "mean_confidence": item.mean_confidence,
        "min_confidence": item.min_confidence,
        "objects": dict(sorted(item.objects.items())),
        "queued_image": item.queued_image,
        "queued_json": item.queued_json,
        "source_json": item.source_json,
    }


def _persist_manifests(queue_dir: Path, items: Sequence[ReviewItem]) -> list[ReviewItem]:
    queue_dir.mkdir(parents=True, exist_ok=True)
    ordered = _sorted_items(items)
    for rank, item in enumerate(ordered, start=1):
        item.rank = rank

    counts = {
        "pending": sum(1 for it in ordered if it.status == STATUS_PENDING),
        "reviewed": sum(1 for it in ordered if it.status == STATUS_REVIEWED),
        "total": len(ordered),
    }
    manifest = {
        "version": 1,
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "counts": counts,
        "items": [_item_to_dict(item) for item in ordered],
    }
    _write_text_atomic(queue_dir / QUEUE_JSON, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    # queue.csv is written through a temp file as well (atomic replace).
    target = queue_dir / QUEUE_CSV
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(queue_dir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(QUEUE_COLUMNS)
            for item in ordered:
                writer.writerow(
                    [
                        item.rank,
                        item.status,
                        item.image,
                        "; ".join(item.reasons),
                        item.num_objects,
                        item.low_conf_objects,
                        _fmt_conf(item.mean_confidence),
                        _fmt_conf(item.min_confidence),
                        _objects_text(item.objects),
                        item.queued_image,
                        item.queued_json,
                        item.source_json,
                    ]
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return ordered


# ---------------------------------------------------------------------------
# Queue files
# ---------------------------------------------------------------------------


def _rewrite_queued_json(source_json: Path, target_json: Path, *, queued_json_rel: str, queued_image_rel: str) -> None:
    """Copy a LabelMe JSON into the queue with ``imagePath`` pointing at the queued image."""
    data = json.loads(source_json.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"not a LabelMe JSON object: {source_json}")
    target_dir = posixpath.dirname(queued_json_rel) or "."
    data = dict(data)
    data["imagePath"] = posixpath.relpath(queued_image_rel, target_dir)
    _write_text_atomic(target_json, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _refresh_item_files(queue_dir: Path, image_dir: Path, item: ReviewItem) -> None:
    source_image = image_dir / Path(item.image)
    target_image = queue_dir / Path(item.queued_image)
    if source_image.is_file():
        _copy_atomic(source_image, target_image)

    source_json = Path(item.source_json) if item.source_json else None
    if source_json is not None and source_json.is_file():
        try:
            _rewrite_queued_json(
                source_json,
                queue_dir / Path(item.queued_json),
                queued_json_rel=item.queued_json,
                queued_image_rel=item.queued_image,
            )
        except (OSError, ValueError):
            # Keep an existing queued copy if the source JSON is unreadable.
            pass


def _remove_stale_files(queue_dir: Path, items: Sequence[ReviewItem]) -> None:
    expected = {Path(it.queued_image).as_posix() for it in items} | {
        Path(it.queued_json).as_posix() for it in items
    }
    for sub in (QUEUED_IMAGES_DIR, QUEUED_ANNOTATIONS_DIR):
        root = queue_dir / sub
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*"), reverse=True):
            rel = path.relative_to(queue_dir).as_posix()
            if path.is_file():
                if rel not in expected:
                    path.unlink(missing_ok=True)
            elif path.is_dir():
                try:
                    path.rmdir()  # only removes empty directories
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def update_review_queue(
    queue_dir: str | Path,
    *,
    image_dir: str | Path,
    candidates: Sequence[ReviewCandidate] = (),
    cleared: Sequence[str] = (),
    echo: Callable[[str], None] | None = None,
) -> ReviewQueueResult:
    """Apply the current run's results to the persistent queue.

    * ``candidates``: images processed in this run that need review -> ``pending``
      (a previously reviewed image is reopened because it was regenerated).
    * ``cleared``: images processed in this run that no longer need review ->
      removed from the queue.
    * Everything else already in the queue (e.g. images skipped as existing) is
      left untouched, including its ``pending`` / ``reviewed`` status.
    """
    queue_root = Path(queue_dir)
    images_root = Path(image_dir)
    items: dict[str, ReviewItem] = {item.image: item for item in load_queue(queue_root)}

    for image in cleared:
        items.pop(image, None)

    for cand in candidates:
        queued_image, queued_json = _queued_paths(cand.image)
        items[cand.image] = ReviewItem(
            image=cand.image,
            status=STATUS_PENDING,
            reasons=[str(reason) for reason in cand.reasons],
            num_objects=int(cand.num_objects),
            low_conf_objects=int(cand.low_conf_objects),
            mean_confidence=cand.mean_confidence,
            min_confidence=cand.min_confidence,
            objects={str(k): int(v) for k, v in cand.objects.items()},
            queued_image=queued_image,
            queued_json=queued_json,
            source_json=str(cand.json_path),
        )

    ordered = _persist_manifests(queue_root, list(items.values()))
    for item in ordered:
        _refresh_item_files(queue_root, images_root, item)
    _remove_stale_files(queue_root, ordered)

    if echo is not None:
        queued_now = {cand.image for cand in candidates}
        for item in ordered:
            if item.image in queued_now:
                reason = "; ".join(item.reasons) or "low confidence"
                echo(f"[review] {item.image} -> review queue ({reason})")

    counts = {status: 0 for status in ALL_QUEUE_STATUSES}
    for item in ordered:
        counts[item.status] = counts.get(item.status, 0) + 1
    return ReviewQueueResult(
        queue_dir=queue_root,
        pending=counts[STATUS_PENDING],
        reviewed=counts[STATUS_REVIEWED],
        total=len(ordered),
        items=ordered,
    )


def _find_item(items: Sequence[ReviewItem], image: str) -> ReviewItem | None:
    key = str(image).replace("\\", "/").strip().strip("/")
    if not key:
        return None
    exact = [it for it in items if it.image.lower() == key.lower()]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        return None
    base = posixpath.basename(key).lower()
    by_base = [it for it in items if posixpath.basename(it.image).lower() == base]
    if len(by_base) == 1:
        return by_base[0]
    return None


def mark_reviewed(queue_dir: str | Path, image: str, *, reviewed: bool = True) -> bool:
    """Mark queued ``image`` as reviewed (or back to pending).

    Returns ``False`` when the queue has no unambiguous matching entry.
    """
    queue_root = Path(queue_dir)
    items = load_queue(queue_root)
    item = _find_item(items, image)
    if item is None:
        return False
    item.status = STATUS_REVIEWED if reviewed else STATUS_PENDING
    _persist_manifests(queue_root, items)
    return True
