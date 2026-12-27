"""Build a self-contained review zip (LabelMe JSON + CSV reports + images).

LabelMe resolves ``imagePath`` relative to the JSON file's folder. When
annotations are zipped without their images, they no longer open anywhere
else. This module copies each referenced image into ``images/`` inside the
zip and rewrites ``imagePath`` in the zipped JSON copies so an extracted zip
works out of the box. The JSON files on disk are never modified.
"""

from __future__ import annotations

import json
import os
import posixpath
import tempfile
import zipfile
from pathlib import Path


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


def build_review_zip(
    output_dir: str | Path,
    image_dir: str | Path,
    zip_path: str | Path,
    *,
    include_images: bool = True,
) -> Path:
    """Create ``zip_path`` from ``output_dir`` (JSON + CSV) and ``image_dir``.

    Layout inside the zip::

        annotations/<json and csv files, same sub-folders as output_dir>
        images/<input images referenced by the JSON files>

    With ``include_images=True`` the zipped JSON copies get an ``imagePath``
    that points at the bundled ``images/`` copy, so extracting the zip
    anywhere keeps the annotations linked to their images. With
    ``include_images=False`` JSON files are included unchanged.
    """
    out_root = Path(output_dir)
    img_root = Path(image_dir)
    target = Path(zip_path)
    if not out_root.is_dir():
        raise FileNotFoundError(f"output folder does not exist: {out_root}")
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"zip path is a directory: {target}")

    target_resolved = target.resolve()
    json_files = sorted(
        p
        for p in out_root.rglob("*.json")
        if p.is_file() and p.resolve() != target_resolved
    )
    csv_files = sorted(p for p in out_root.rglob("*.csv") if p.is_file())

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
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target
