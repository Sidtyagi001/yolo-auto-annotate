"""Unit tests for the LabelMe exporter (no YOLO / torch needed)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from yolo_auto_annotate.labelme import (
    LABELME_VERSION,
    Annotation,
    Shape,
    load_labelme_json,
    make_rectangle,
    polygon_area,
    polygon_from_mask,
    rectangle_from_box,
    relative_image_path,
    simplify_polygon,
    write_labelme_json,
)


def _circle(n: int = 360, radius: float = 100.0, cx: float = 150.0, cy: float = 150.0):
    return [
        (cx + radius * math.cos(2 * math.pi * i / n), cy + radius * math.sin(2 * math.pi * i / n))
        for i in range(n)
    ]


def _square_with_midpoints():
    return [
        (0.0, 0.0), (5.0, 0.0), (10.0, 0.0),
        (10.0, 5.0), (10.0, 10.0),
        (5.0, 10.0), (0.0, 10.0),
        (0.0, 5.0),
    ]


# ---------------------------------------------------------------------------
# Schema / dataclasses
# ---------------------------------------------------------------------------


def test_annotation_dict_has_exact_labelme_schema_and_order():
    rect = Shape("person", ((10.0, 20.0), (110.0, 220.0)))
    poly = Shape("car", ((1.0, 2.0), (3.0, 2.0), (2.0, 4.0)), shape_type="polygon")
    ann = Annotation("bus.jpg", 640, 480, (rect, poly))
    data = ann.to_dict()

    assert list(data.keys()) == [
        "version", "flags", "shapes", "imagePath", "imageData", "imageHeight", "imageWidth",
    ]
    assert data["version"] == LABELME_VERSION
    assert data["flags"] == {}
    assert data["imagePath"] == "bus.jpg"
    assert data["imageData"] is None
    assert data["imageHeight"] == 480
    assert data["imageWidth"] == 640

    assert list(data["shapes"][0].keys()) == [
        "label", "points", "group_id", "description", "shape_type", "flags",
    ]
    assert data["shapes"][0] == {
        "label": "person",
        "points": [[10.0, 20.0], [110.0, 220.0]],
        "group_id": None,
        "description": "",
        "shape_type": "rectangle",
        "flags": {},
    }
    assert data["shapes"][1]["shape_type"] == "polygon"
    assert data["shapes"][1]["points"] == [[1.0, 2.0], [3.0, 2.0], [2.0, 4.0]]
    # Whole document must be JSON serialisable.
    json.dumps(data)


def test_shape_defaults_and_metadata_are_preserved():
    shape = Shape(
        "sign",
        ((1.0, 2.0), (3.0, 4.0)),
        group_id=7,
        description="needs review",
        flags={"occluded": True},
    )
    out = shape.to_dict()
    assert out["shape_type"] == "rectangle"
    assert out["group_id"] == 7
    assert out["description"] == "needs review"
    assert out["flags"] == {"occluded": True}


def test_rectangle_from_box_converts_xyxy_to_two_points():
    shape = rectangle_from_box((10.4, 20.2, 100.6, 200.9), 640, 480, "person")
    assert shape is not None
    assert shape.shape_type == "rectangle"
    assert shape.to_dict()["points"] == [[10.4, 20.2], [100.6, 200.9]]


def test_rectangle_from_box_normalises_reversed_coordinates():
    shape = rectangle_from_box((100, 100, 20, 20), 640, 480, "dog")
    assert shape is not None
    assert shape.to_dict()["points"] == [[20, 20], [100, 100]]


def test_rectangle_from_box_clips_to_image_bounds():
    shape = rectangle_from_box((-10.5, -5, 700, 500), 640, 480, "bus")
    assert shape is not None
    assert shape.to_dict()["points"] == [[0, 0], [640, 480]]


def test_rectangle_from_box_keeps_metadata_and_does_not_alias_flags():
    flags = {"hard": True}
    shape = rectangle_from_box(
        (1, 2, 30, 40), 100, 100, "x", group_id=2, description="d", flags=flags
    )
    assert shape is not None
    flags["hard"] = False
    assert shape.to_dict()["flags"] == {"hard": True}
    assert shape.group_id == 2
    assert shape.description == "d"


@pytest.mark.parametrize(
    "box",
    [
        (10, 10, 10, 50),          # zero width
        (10, 10, 50, 10),          # zero height
        (700, 500, 800, 600),      # fully outside (right / bottom)
        (-80, -60, -10, -5),       # fully outside (left / top)
        (10.001, 10.001, 10.004, 50.0),  # collapses to zero width after rounding
    ],
)
def test_rectangle_from_box_degenerate_returns_none(box):
    assert rectangle_from_box(box, 640, 480, "x") is None


@pytest.mark.parametrize(
    "args",
    [
        ((1, 2, 3), 640, 480),
        ((1, 2, 3, float("nan")), 640, 480),
        ((1, 2, 3, float("inf")), 640, 480),
        ((1, 2, 3, 4), 0, 480),
        ((1, 2, 3, 4), 640, -1),
        ((1, 2, 3, 4), 640.0, 480),
    ],
)
def test_rectangle_from_box_rejects_bad_input(args):
    with pytest.raises(ValueError):
        rectangle_from_box(*args, "x")


# ---------------------------------------------------------------------------
# Polygon simplification
# ---------------------------------------------------------------------------


def test_simplify_polygon_collapses_square_with_collinear_points():
    result = simplify_polygon(_square_with_midpoints(), epsilon=0.5)
    assert set(result) == {(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)}
    assert len(result) == 4


def test_simplify_polygon_reduces_dense_circle_and_keeps_shape():
    circle = _circle(360, radius=100.0)
    original_area = polygon_area(circle)
    result = simplify_polygon(circle, epsilon=2.0)

    assert 3 <= len(result) < 80
    assert polygon_area(result) == pytest.approx(original_area, rel=0.03)
    # Every returned vertex is an original vertex, in ring order.
    assert all(point in circle for point in result)
    indices = [circle.index(point) for point in result]
    assert indices == sorted(indices)


def test_simplify_polygon_tiny_epsilon_is_lossless():
    circle = _circle(24)
    assert len(simplify_polygon(circle, epsilon=1e-9)) == 24


def test_simplify_polygon_zero_epsilon_only_cleans():
    cleaned = simplify_polygon(_square_with_midpoints(), epsilon=0.0)
    assert cleaned == _square_with_midpoints()


def test_simplify_polygon_rejects_negative_epsilon():
    with pytest.raises(ValueError):
        simplify_polygon(_square_with_midpoints(), epsilon=-0.5)
    with pytest.raises(ValueError):
        simplify_polygon(_square_with_midpoints(), epsilon=float("nan"))


def test_simplify_polygon_removes_duplicates_and_closing_point():
    points = [(0, 0), (0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]
    assert simplify_polygon(points, epsilon=0.0) == [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]


def test_simplify_polygon_never_drops_below_three_points():
    triangle = [(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)]
    result = simplify_polygon(triangle, epsilon=10_000.0)
    assert len(result) == 3
    assert set(result) == set(triangle)


def test_simplify_polygon_handles_degenerate_input():
    assert simplify_polygon([], epsilon=1.0) == []
    assert simplify_polygon([(1, 1), (1, 1), (1, 1)], epsilon=1.0) == [(1.0, 1.0)]
    assert simplify_polygon([(0, 0), (5, 5), (10, 10)], epsilon=0.5) == [(0.0, 0.0), (5.0, 5.0), (10.0, 10.0)]


def test_simplify_polygon_rejects_non_finite_points():
    with pytest.raises(ValueError):
        simplify_polygon([(0, 0), (1, float("nan")), (2, 2)], epsilon=1.0)


def test_rationale_for_iterative_rdp_on_large_input():
    # 5k points would blow a naive recursive RDP; make sure it is fast and stable.
    circle = _circle(5000, radius=1000.0)
    result = simplify_polygon(circle, epsilon=1.0)
    assert 3 <= len(result) < 400


# ---------------------------------------------------------------------------
# Polygon shape builder
# ---------------------------------------------------------------------------


def test_polygon_from_mask_clamps_simplifies_and_rounds():
    points = [(-5, 10), (50, -3), (110, 40), (60, 90), (-5, 10)]
    shape = polygon_from_mask(points, 100, 80, "cat", simplify_epsilon=0.0)
    assert shape is not None
    assert shape.shape_type == "polygon"
    assert shape.to_dict()["points"] == [[0, 10], [50, 0], [100, 40], [60, 80]]


def test_polygon_from_mask_simplification_applies():
    circle = [(150 + 60 * math.cos(2 * math.pi * i / 180), 150 + 60 * math.sin(2 * math.pi * i / 180)) for i in range(180)]
    dense = polygon_from_mask(circle, 300, 300, "car", simplify_epsilon=0.0)
    simple = polygon_from_mask(circle, 300, 300, "car", simplify_epsilon=2.0)
    assert dense is not None and simple is not None
    assert len(simple.points) < len(dense.points)
    assert len(simple.points) >= 3


@pytest.mark.parametrize(
    "points",
    [
        [],
        [(1, 1), (2, 2)],
        [(1, 1), (1, 1), (1, 1)],
        [(1.001, 1.001), (1.002, 1.002), (1.003, 1.003), (5, 5)],  # rounds down to <3
    ],
)
def test_polygon_from_mask_degenerate_returns_none(points):
    assert polygon_from_mask(points, 100, 100, "x") is None


def test_polygon_from_mask_rejects_bad_input():
    with pytest.raises(ValueError):
        polygon_from_mask([(0, 0), (1, 0), (0, 1)], 0, 100, "x")
    with pytest.raises(ValueError):
        polygon_from_mask([(0, 0), (1, 0), (0, 1)], 100, 100, "x", simplify_epsilon=-1)
    with pytest.raises(ValueError):
        polygon_from_mask([(0, 0), (1, float("inf")), (0, 1)], 100, 100, "x")


# ---------------------------------------------------------------------------
# Dataclass validation
# ---------------------------------------------------------------------------


def test_shape_validation():
    with pytest.raises(ValueError):
        Shape("", ((0, 0), (1, 1)))
    with pytest.raises(ValueError):
        Shape("x", ((0, 0), (1, 1)), shape_type="circle")
    with pytest.raises(ValueError):
        Shape("x", ((0, 0), (1, 1), (2, 2)), shape_type="rectangle")
    with pytest.raises(ValueError):
        Shape("x", ((0, 0), (1, 1)), shape_type="polygon")
    with pytest.raises(ValueError):
        Shape("x", ((0, 0), (float("nan"), 1)))
    with pytest.raises(ValueError):
        Shape("x", ((0, 0), (1, 1)), group_id="a")  # type: ignore[arg-type]


def test_annotation_validation():
    with pytest.raises(ValueError):
        Annotation("", 10, 10)
    with pytest.raises(ValueError):
        Annotation("a.jpg", 0, 10)
    with pytest.raises(ValueError):
        Annotation("a.jpg", 10, -2)
    with pytest.raises(ValueError):
        Annotation("a.jpg", 10.0, 10)  # type: ignore[arg-type]
    assert Annotation("a.jpg", 10, 20).to_dict()["shapes"] == []


def test_make_rectangle_round_trip():
    shape = make_rectangle("p", 5, 9, 1, 3)
    assert shape.to_dict()["points"] == [[1, 3], [5, 9]]


# ---------------------------------------------------------------------------
# imagePath resolution + atomic writes
# ---------------------------------------------------------------------------


def test_relative_image_path_variants(tmp_path: Path):
    image = tmp_path / "images" / "a.jpg"
    assert relative_image_path(image, tmp_path / "images" / "a.json") == "a.jpg"
    assert relative_image_path(image, tmp_path / "out" / "a.json") == "../images/a.jpg"
    assert relative_image_path(image, tmp_path / "a.json") == "images/a.jpg"
    assert relative_image_path(image, tmp_path / "out" / "jsons" / "a.json") == "../../images/a.jpg"


def test_relative_image_path_is_posix_style(tmp_path: Path):
    value = relative_image_path(tmp_path / "imgs" / "sub" / "a.jpg", tmp_path / "out" / "a.json")
    assert "\\" not in value
    assert value == "../imgs/sub/a.jpg"


def _sample_annotation() -> Annotation:
    rect = Shape("café", ((10.0, 20.0), (110.0, 220.0)))
    poly = Shape("car", ((1.0, 2.0), (30.0, 2.5), (20.0, 40.0)), shape_type="polygon")
    return Annotation("../images/a.jpg", 640, 480, (rect, poly), flags={"reviewed": False})


def test_write_and_load_roundtrip(tmp_path: Path):
    ann = _sample_annotation()
    target = tmp_path / "out" / "a.json"
    returned = write_labelme_json(ann, target)

    assert returned == target
    assert load_labelme_json(target) == ann.to_dict()
    raw = target.read_text(encoding="utf-8")
    assert '"café"' in raw  # UTF-8 kept, not escaped
    assert raw.startswith('{\n  "version":')
    assert [p.name for p in target.parent.iterdir()] == ["a.json"]  # no temp files left


def test_write_refuses_to_overwrite_by_default(tmp_path: Path):
    target = tmp_path / "a.json"
    target.write_text('{"keep": "me"}', encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_labelme_json(_sample_annotation(), target)

    assert target.read_text(encoding="utf-8") == '{"keep": "me"}'
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_write_overwrite_true_replaces_existing(tmp_path: Path):
    target = tmp_path / "a.json"
    target.write_text("not json", encoding="utf-8")
    write_labelme_json(_sample_annotation(), target, overwrite=True)
    assert load_labelme_json(target) == _sample_annotation().to_dict()


def test_write_creates_missing_parent_directories(tmp_path: Path):
    target = tmp_path / "deep" / "nested" / "a.json"
    write_labelme_json(_sample_annotation(), target)
    assert target.is_file()


def test_write_serialisation_failure_leaves_nothing_behind(tmp_path: Path):
    bad = Shape("x", ((0.0, 0.0), (1.0, 1.0)), flags={"broken": object()})  # type: ignore[dict-item]
    ann = Annotation("a.jpg", 10, 10, (bad,))
    target = tmp_path / "out" / "a.json"
    with pytest.raises(TypeError):
        write_labelme_json(ann, target)
    assert not target.exists()
    assert not target.parent.exists()


def test_load_rejects_non_object_json(tmp_path: Path):
    target = tmp_path / "a.json"
    target.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_labelme_json(target)
