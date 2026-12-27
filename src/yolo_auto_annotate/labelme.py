"""LabelMe JSON export.

Builds LabelMe-compatible JSON documents from YOLO detections and masks.
Everything here is pure Python (no torch / ultralytics import) so the
exporter can be unit-tested without the heavy inference stack.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

LABELME_VERSION = "5.8.1"
RECTANGLE = "rectangle"
POLYGON = "polygon"
SHAPE_TYPES = (RECTANGLE, POLYGON)

Point = tuple[float, float]

PointLike = Sequence[float]
BoxLike = Sequence[float]


def _clean_number(value: float, digits: int = 2) -> float | int:
    """Round for JSON, avoiding ``-0.0``."""
    rounded = round(float(value), digits)
    if rounded == 0:
        return 0
    return rounded


def _is_finite_point(point: Sequence[float]) -> bool:
    return len(point) == 2 and math.isfinite(point[0]) and math.isfinite(point[1])


@dataclass(frozen=True)
class Shape:
    """A single LabelMe shape (rectangle or polygon)."""

    label: str
    points: tuple[Point, ...]
    shape_type: str = RECTANGLE
    group_id: int | None = None
    description: str = ""
    flags: Mapping[str, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("shape label must be a non-empty string")
        if self.shape_type not in SHAPE_TYPES:
            raise ValueError(f"unsupported shape_type: {self.shape_type!r}")
        if self.shape_type == RECTANGLE and len(self.points) != 2:
            raise ValueError("a rectangle needs exactly 2 points")
        if self.shape_type == POLYGON and len(self.points) < 3:
            raise ValueError("a polygon needs at least 3 points")
        for point in self.points:
            if not _is_finite_point(point):
                raise ValueError(f"invalid point: {point!r}")
        if self.group_id is not None and not isinstance(self.group_id, int):
            raise ValueError("group_id must be an int or None")

    def to_dict(self) -> dict[str, Any]:
        """Return the LabelMe shape dict with LabelMe's key order."""
        return {
            "label": self.label,
            "points": [[_clean_number(x), _clean_number(y)] for x, y in self.points],
            "group_id": self.group_id,
            "description": self.description,
            "shape_type": self.shape_type,
            "flags": dict(self.flags),
        }


@dataclass(frozen=True)
class Annotation:
    """One LabelMe JSON document (one image)."""

    image_path: str
    image_width: int
    image_height: int
    shapes: tuple[Shape, ...] = ()
    flags: Mapping[str, bool] = field(default_factory=dict)
    version: str = LABELME_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.image_path, str) or not self.image_path:
            raise ValueError("image_path must be a non-empty string")
        if not isinstance(self.image_width, int) or self.image_width <= 0:
            raise ValueError("image_width must be a positive int")
        if not isinstance(self.image_height, int) or self.image_height <= 0:
            raise ValueError("image_height must be a positive int")

    def to_dict(self) -> dict[str, Any]:
        """Return the LabelMe JSON dict with LabelMe's key order."""
        return {
            "version": self.version,
            "flags": dict(self.flags),
            "shapes": [shape.to_dict() for shape in self.shapes],
            "imagePath": self.image_path,
            "imageData": None,
            "imageHeight": int(self.image_height),
            "imageWidth": int(self.image_width),
        }


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def clamp_point(point: PointLike, width: int, height: int) -> Point:
    """Clamp a point into the image rectangle ``[0, width] x [0, height]``."""
    x = min(max(float(point[0]), 0.0), float(width))
    y = min(max(float(point[1]), 0.0), float(height))
    return (x, y)


def polygon_area(points: Sequence[PointLike]) -> float:
    """Unsigned shoelace area of a polygon."""
    n = len(points)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def _perpendicular_distance(point: Point, start: Point, end: Point) -> float:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length_sq = dx * dx + dy * dy
    if length_sq == 0.0:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_sq
    t = min(1.0, max(0.0, t))
    proj_x = start[0] + t * dx
    proj_y = start[1] + t * dy
    return math.hypot(point[0] - proj_x, point[1] - proj_y)


def _rdp_open(points: Sequence[Point], epsilon: float) -> list[Point]:
    """Ramer-Douglas-Peucker for an open polyline (iterative)."""
    if len(points) < 3:
        return list(points)
    keep = [False] * len(points)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, len(points) - 1)]
    while stack:
        first, last = stack.pop()
        if last <= first + 1:
            continue
        start = points[first]
        end = points[last]
        max_dist = -1.0
        max_index = -1
        for i in range(first + 1, last):
            dist = _perpendicular_distance(points[i], start, end)
            if dist > max_dist:
                max_dist = dist
                max_index = i
        if max_dist > epsilon and max_index != -1:
            keep[max_index] = True
            stack.append((first, max_index))
            stack.append((max_index, last))
    return [point for point, kept in zip(points, keep) if kept]


def simplify_polygon(points: Sequence[PointLike], epsilon: float = 0.0) -> list[Point]:
    """Simplify a closed polygon ring with Ramer-Douglas-Peucker.

    ``epsilon`` is the maximum allowed deviation in pixels. The polygon is
    treated as a closed ring, so the closing edge is simplified too. The
    result never drops below 3 points: if aggressive simplification would
    collapse the ring, the de-duplicated original ring is returned instead.
    """
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be a finite number >= 0")

    cleaned: list[Point] = []
    for raw in points:
        if not _is_finite_point(raw):
            raise ValueError(f"invalid point: {raw!r}")
        point = (float(raw[0]), float(raw[1]))
        if not cleaned or point != cleaned[-1]:
            cleaned.append(point)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()

    if len(cleaned) < 3 or epsilon == 0:
        return cleaned

    # Split the ring at the vertex farthest from the first point so both
    # halves are open polylines that can be simplified independently.
    anchor = max(
        range(1, len(cleaned)),
        key=lambda i: math.hypot(cleaned[i][0] - cleaned[0][0], cleaned[i][1] - cleaned[0][1]),
    )
    ring = cleaned + [cleaned[0]]
    chain_a = _rdp_open(ring[: anchor + 1], epsilon)  # cleaned[0] ... anchor
    chain_b = _rdp_open(ring[anchor:], epsilon)  # anchor ... cleaned[0]
    simplified = chain_a[:-1] + chain_b[:-1]

    if len(simplified) < 3:
        return cleaned
    return simplified


# ---------------------------------------------------------------------------
# Shape builders
# ---------------------------------------------------------------------------


def make_rectangle(
    label: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    group_id: int | None = None,
    description: str = "",
    flags: Mapping[str, bool] | None = None,
) -> Shape:
    """Build a rectangle from any two opposite corners (order is normalised)."""
    left, right = sorted((float(x1), float(x2)))
    top, bottom = sorted((float(y1), float(y2)))
    return Shape(
        label=label,
        points=((left, top), (right, bottom)),
        shape_type=RECTANGLE,
        group_id=group_id,
        description=description,
        flags=dict(flags or {}),
    )


def rectangle_from_box(
    box: BoxLike,
    image_width: int,
    image_height: int,
    label: str,
    *,
    group_id: int | None = None,
    description: str = "",
    flags: Mapping[str, bool] | None = None,
) -> Shape | None:
    """Convert an ``xyxy`` box to a rectangle clipped to the image.

    Returns ``None`` when the clipped box has no visible area.
    """
    if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
        raise ValueError(f"box must be 4 finite numbers, got {box!r}")
    if not isinstance(image_width, int) or not isinstance(image_height, int):
        raise ValueError("image dimensions must be ints")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")

    x1, y1, x2, y2 = (float(v) for v in box)
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    left = min(max(left, 0.0), float(image_width))
    right = min(max(right, 0.0), float(image_width))
    top = min(max(top, 0.0), float(image_height))
    bottom = min(max(bottom, 0.0), float(image_height))

    left_r, right_r = _clean_number(left), _clean_number(right)
    top_r, bottom_r = _clean_number(top), _clean_number(bottom)
    if left_r >= right_r or top_r >= bottom_r:
        return None

    return Shape(
        label=label,
        points=((float(left_r), float(top_r)), (float(right_r), float(bottom_r))),
        shape_type=RECTANGLE,
        group_id=group_id,
        description=description,
        flags=dict(flags or {}),
    )


def polygon_from_mask(
    points: Sequence[PointLike],
    image_width: int,
    image_height: int,
    label: str,
    *,
    simplify_epsilon: float = 0.0,
    group_id: int | None = None,
    description: str = "",
    flags: Mapping[str, bool] | None = None,
) -> Shape | None:
    """Convert mask contour points (pixel coords) to a clipped LabelMe polygon.

    Coordinates are clamped to the image, the ring is simplified with
    Ramer-Douglas-Peucker (``simplify_epsilon`` pixels) and duplicate points
    are removed. Returns ``None`` if fewer than 3 distinct points remain.
    """
    if not isinstance(image_width, int) or not isinstance(image_height, int):
        raise ValueError("image dimensions must be ints")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    if not math.isfinite(simplify_epsilon) or simplify_epsilon < 0:
        raise ValueError("simplify_epsilon must be a finite number >= 0")

    clamped: list[Point] = []
    for raw in points:
        if not _is_finite_point(raw):
            raise ValueError(f"invalid point: {raw!r}")
        clamped.append(clamp_point(raw, image_width, image_height))

    cleaned = simplify_polygon(clamped, epsilon=0.0)  # drop duplicates / closing point
    if len(cleaned) < 3:
        return None
    simplified = simplify_polygon(cleaned, epsilon=simplify_epsilon)

    # Round first, then drop points that collapse into their neighbour.
    rounded: list[Point] = []
    for x, y in simplified:
        point = (float(_clean_number(x)), float(_clean_number(y)))
        if not rounded or point != rounded[-1]:
            rounded.append(point)
    if len(rounded) > 1 and rounded[0] == rounded[-1]:
        rounded.pop()
    if len(rounded) < 3:
        return None

    return Shape(
        label=label,
        points=tuple(rounded),
        shape_type=POLYGON,
        group_id=group_id,
        description=description,
        flags=dict(flags or {}),
    )


# ---------------------------------------------------------------------------
# Paths + writing
# ---------------------------------------------------------------------------


def relative_image_path(image_path: str | os.PathLike[str], json_path: str | os.PathLike[str]) -> str:
    """Return ``imagePath`` for LabelMe: the image path relative to the JSON.

    LabelMe resolves ``imagePath`` relative to the directory of the JSON file
    (when it is not absolute), so this keeps exported JSON usable even when
    the output folder differs from the image folder. Falls back to an
    absolute POSIX path when the two paths are on different drives.
    """
    image_abs = Path(image_path).resolve()
    json_dir = Path(json_path).resolve().parent
    try:
        rel = os.path.relpath(image_abs, json_dir)
    except ValueError:
        return image_abs.as_posix()
    return Path(rel).as_posix()


def write_labelme_json(
    annotation: Annotation,
    json_path: str | os.PathLike[str],
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write ``annotation`` as LabelMe JSON.

    Refuses to touch an existing file unless ``overwrite=True`` (raises
    ``FileExistsError``). The document is fully written and flushed to a
    temporary file in the same directory before being moved into place, so
    an interrupted run never leaves a half-written ``.json`` behind.
    """
    target = Path(json_path)
    if target.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing annotation: {target}")

    # Serialise before touching the filesystem so bad data creates nothing.
    payload = json.dumps(annotation.to_dict(), ensure_ascii=False, indent=2) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if target.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite existing annotation: {target}")
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def load_labelme_json(json_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a LabelMe JSON file."""
    with open(json_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"not a LabelMe JSON object: {json_path}")
    return data
