"""Build a self-contained review zip (LabelMe JSON + CSV reports + images).

LabelMe resolves ``imagePath`` relative to the JSON file's folder. When
annotations are zipped without their images, they no longer open anywhere
else. This module copies each referenced image into ``images/`` inside the
zip and rewrites ``imagePath`` in the zipped JSON copies so an extracted zip
works out of the box. The JSON files on disk are never modified.

When present, the v2 ``review_queue/`` (only if it has queued items) and
``evaluation/`` folders are shipped alongside as top-level zip folders, and
are excluded from the LabelMe annotation scan.
"""

from __future__ import annotations

import json
import os
import posixpath
import tempfile
import zipfile
from pathlib import Path

from .evaluate import EVALUATION_DIRNAME
from .review_queue import QUEUE_JSON, REVIEW_QUEUE_DIRNAME


def _arcname_for_image(src: Path, image_dir: Path, used: set[str]) -> str:
    try:
        rel = src.relative_to(image_dir).as_posix()
        if rel.startswith("../") or rel == "..":
            raise ValueError
    except ValueError:
        rel = src.name
    arc = f"images/{rel}"
    if arc in used:
        stem, suffix = posixpath.splitext(rel)
        counter = 2
        while f"images/{stem}_{counter}{suffix}" in used:
            counter += 1
        arc = f"images/{stem}_{counter}{suffix}"
    return arc


def _is_within(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:  # pragma: no cover - defensive (broken links, ...)
        return False


def _folder_files(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("."))


def _queue_has_items(queue_root: Path) -> bool:
    """True when the queue manifest lists at least one item (or has no manifest)."""
    if not queue_root.is_dir():
        return False
    manifest = queue_root / QUEUE_JSON
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(data, dict) and bool(data.get("items"))
    return bool(_folder_files(queue_root))


def build_review_zip(
    output_dir: str | Path,
    image_dir: str | Path,
    zip_path: str | Path,
    *,
    include_images: bool = True,
    queue_dir: str | Path | None = None,
) -> Path:
    """Create ``zip_path`` from ``output_dir`` (JSON + CSV) and ``image_dir``.

    Layout inside the zip::

        annotations/<json and csv files, same sub-folders as output_dir>
        images/<input images referenced by the JSON files>
        review_queue/<queue manifests, images/, annotations/>   (if non-empty)
        evaluation/<metrics.json, CSV reports>                   (if present)

    With ``include_images=True`` the zipped JSON copies get an ``imagePath``
    that points at the bundled ``images/`` copy, so extracting the zip
    anywhere keeps the annotations linked to their images. With
    ``include_images=False`` JSON files are included unchanged.

    ``queue_dir`` defaults to ``<output_dir>/review_queue``. Queued JSON copies
    already point at the queue's own ``images/`` folder, so they stay valid
    inside the zip.
    """
    out_root = Path(output_dir)
    img_root = Path(image_dir)
    target = Path(zip_path)
    if not out_root.is_dir():
        raise FileNotFoundError(f"output folder does not exist: {out_root}")
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"zip path is a directory: {target}")

    target_resolved = target.resolve()
    queue_root = Path(queue_dir) if queue_dir is not None else out_root / REVIEW_QUEUE_DIRNAME
    eval_root = out_root / EVALUATION_DIRNAME
    excluded_roots = [root for root in (queue_root, eval_root) if root.is_dir()]

    def _excluded(path: Path) -> bool:
        return any(_is_within(path, root) for root in excluded_roots)

    json_files = sorted(
        p
        for p in out_root.rglob("*.json")
        if p.is_file() and p.resolve() != target_resolved and not _excluded(p)
    )
    csv_files = sorted(
        p for p in out_root.rglob("*.csv") if p.is_file() and not _excluded(p)
    )

    image_arcnames: dict[Path, str] = {}
    used_arcnames: set[str] = set()
    annotation_entries: list[tuple[str, bytes]] = []

    for json_file in json_files:
        rel_json = json_file.relative_to(out_root).as_posix()
        arc_json = f"annotations/{rel_json}"
        raw = json_file.read_bytes()

        if not include_images:
            annotation_entries.append((arc_json, raw))
            continue

        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid LabelMe JSON in {json_file}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"LabelMe JSON is not an object: {json_file}")

        image_path_value = data.get("imagePath")
        if isinstance(image_path_value, str) and image_path_value:
            source_image = (json_file.parent / image_path_value).resolve()
            if source_image.is_file():
                if source_image not in image_arcnames:
                    arc_image = _arcname_for_image(source_image, img_root.resolve(), used_arcnames)
                    image_arcnames[source_image] = arc_image
                    used_arcnames.add(arc_image)
                arc_image = image_arcnames[source_image]
                new_relative = posixpath.relpath(arc_image, posixpath.dirname(arc_json))
                data = dict(data)
                data["imagePath"] = new_relative
                raw = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

        annotation_entries.append((arc_json, raw))

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for arcname, payload in annotation_entries:
                archive.writestr(arcname, payload)
            for csv_file in csv_files:
                rel_csv = csv_file.relative_to(out_root).as_posix()
                archive.write(csv_file, f"annotations/{rel_csv}")
            for source_image, arc_image in image_arcnames.items():
                archive.write(source_image, arc_image)
            if _queue_has_items(queue_root):
                for queued_file in _folder_files(queue_root):
                    arc = f"{REVIEW_QUEUE_DIRNAME}/{queued_file.relative_to(queue_root).as_posix()}"
                    archive.write(queued_file, arc)
            if eval_root.is_dir():
                for eval_file in _folder_files(eval_root):
                    arc = f"{EVALUATION_DIRNAME}/{eval_file.relative_to(eval_root).as_posix()}"
                    archive.write(eval_file, arc)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target
