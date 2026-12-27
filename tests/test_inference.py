"""Tests for the Ultralytics wrapper using fakes (no weights, no torch calls)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PIL import Image

from fakes import FakeModel, make_boxless_result, make_result
from yolo_auto_annotate.images import LoadedImage
from yolo_auto_annotate.inference import (
    Detection,
    InferenceError,
    ModelLoadError,
    detections_from_result,
    filter_and_rename,
    model_task,
    predict,
)


class FakeTensor:
    """Mimics the ``tensor.detach().cpu().tolist()`` chain."""

    def __init__(self, data):
        self._data = data

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self._data


def _image(width: int = 640, height: int = 480) -> LoadedImage:
    rgb = Image.new("RGB", (width, height))
    return LoadedImage(path=__import__("pathlib").Path("x.jpg"), width=width, height=height, rgb=rgb, exif_transposed=False)


# ---------------------------------------------------------------------------
# detections_from_result
# ---------------------------------------------------------------------------


def test_detections_from_result_detection():
    result = make_result(
        [
            (10, 20, 110, 220, 0.91, 0),
            (300, 40, 360, 90, 0.42, 1),
        ]
    )
    dets = detections_from_result(result, task="detect")
    assert len(dets) == 2
    assert dets[0] == Detection(
        label="person", confidence=0.91, box=(10.0, 20.0, 110.0, 220.0), polygon=None, source_label="person"
    )
    assert dets[1].label == "car"  # class id 2 in fake names is "car"
    assert dets[1].confidence == 0.42
    assert dets[1].polygon is None


def test_detections_from_result_accepts_tensor_like_values():
    result = SimpleNamespace(
        names={0: "person"},
        boxes=SimpleNamespace(
            xyxy=FakeTensor([[1.0, 2.0, 3.0, 4.0]]),
            conf=FakeTensor([0.75]),
            cls=FakeTensor([0.0]),
        ),
        masks=None,
    )
    dets = detections_from_result(result, task="detect")
    assert len(dets) == 1
    assert dets[0].box == (1.0, 2.0, 3.0, 4.0)
    assert dets[0].label == "person"
    assert dets[0].confidence == 0.75


def test_detections_from_result_segment_uses_masks_xy():
    polygons = [
        [[1, 1], [10, 1], [10, 8], [1, 8]],
        None,
    ]
    result = make_result(
        [(1, 1, 10, 8, 0.9, 0), (20, 20, 30, 30, 0.6, 1)],
        polygons=polygons,
    )
    dets = detections_from_result(result, task="segment")
    assert dets[0].polygon == ((1.0, 1.0), (10.0, 1.0), (10.0, 8.0), (1.0, 8.0))
    assert dets[0].box == (1.0, 1.0, 10.0, 8.0)  # box kept as well
    assert dets[1].polygon is None  # no mask for this row
    assert dets[1].label == "car"


def test_detections_from_result_handles_missing_boxes_and_masks():
    assert detections_from_result(make_boxless_result(), task="detect") == []
    segment_without_masks = make_result([(1, 2, 3, 4, 0.5, 0)])
    dets = detections_from_result(segment_without_masks, task="segment")
    assert len(dets) == 1 and dets[0].polygon is None
    # Fewer polygon rows than boxes: extra boxes just have no polygon.
    short = make_result([(1, 1, 2, 2, 0.5, 0), (3, 3, 4, 4, 0.4, 0)], polygons=[[(0, 0), (1, 0), (0, 1)]])
    dets = detections_from_result(short, task="segment")
    assert dets[0].polygon is not None and dets[1].polygon is None


def test_detections_from_result_names_fallback():
    result = SimpleNamespace(
        names={0: "person"},
        boxes=SimpleNamespace(xyxy=[[0, 0, 1, 1]], conf=[0.5], cls=[7.0]),
        masks=None,
    )
    dets = detections_from_result(result, task="detect")
    assert dets[0].label == "7"


def test_detections_from_result_empty_boxes():
    result = make_result([])
    assert detections_from_result(result, task="detect") == []


# ---------------------------------------------------------------------------
# model_task
# ---------------------------------------------------------------------------


def test_model_task_accepts_detect_and_segment():
    assert model_task(SimpleNamespace(task="detect")) == "detect"
    assert model_task(SimpleNamespace(task="segment")) == "segment"


@pytest.mark.parametrize("task", ["classify", "pose", "obb", None, "", "semantic"])
def test_model_task_rejects_other_tasks(task):
    with pytest.raises(ModelLoadError):
        model_task(SimpleNamespace(task=task))


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------


def test_predict_passes_expected_arguments_detection():
    model = FakeModel(handler=lambda kw: [make_result([(10, 10, 50, 50, 0.8, 0)])], task="detect")
    image = _image(320, 240)

    dets = predict(model, image, conf=0.3, iou=0.6, imgsz=512)

    assert len(model.calls) == 1
    call = model.calls[0]
    assert call["source"] is image.rgb
    assert call["conf"] == 0.3 and call["iou"] == 0.6 and call["imgsz"] == 512
    assert call["verbose"] is False
    assert "device" not in call
    assert "retina_masks" not in call
    assert dets[0].label == "person" and dets[0].box == (10.0, 10.0, 50.0, 50.0)


def test_predict_passes_device_and_segment_options():
    model = FakeModel(
        handler=lambda kw: [make_result([(1, 1, 9, 9, 0.7, 1)], polygons=[[(1, 1), (9, 1), (5, 9)]])],
        task="segment",
    )
    dets = predict(model, _image(), conf=0.25, iou=0.7, imgsz=640, device="cpu")
    call = model.calls[0]
    assert call["device"] == "cpu"
    assert call["retina_masks"] is True
    assert dets[0].label == "car"
    assert dets[0].polygon == ((1.0, 1.0), (9.0, 1.0), (5.0, 9.0))


def test_predict_accepts_generator_of_results():
    model = FakeModel(handler=lambda kw: (r for r in [make_result([(0, 0, 5, 5, 0.9, 0)])]))
    dets = predict(model, _image(), conf=0.25, iou=0.7, imgsz=640)
    assert len(dets) == 1


def test_predict_returns_empty_for_no_results():
    model = FakeModel(handler=lambda kw: [])
    assert predict(model, _image(), conf=0.25, iou=0.7, imgsz=640) == []


def test_predict_wraps_model_errors_as_inference_error():
    model = FakeModel(handler=lambda kw: RuntimeError("CUDA out of memory"))
    with pytest.raises(InferenceError, match="CUDA out of memory"):
        predict(model, _image(), conf=0.25, iou=0.7, imgsz=640)


def test_predict_rejects_unsupported_task_before_calling_model():
    model = FakeModel(task="classify")
    with pytest.raises(ModelLoadError):
        predict(model, _image(), conf=0.25, iou=0.7, imgsz=640)
    assert model.calls == []


# ---------------------------------------------------------------------------
# filter_and_rename
# ---------------------------------------------------------------------------


def _dets():
    return [
        Detection("person", 0.9, (0, 0, 10, 10), None, "person"),
        Detection("car", 0.8, (0, 0, 10, 10), None, "car"),
        Detection("dog", 0.7, (0, 0, 10, 10), None, "dog"),
    ]


def test_filter_keeps_only_allowed_source_classes():
    kept = filter_and_rename(_dets(), classes=("person", "dog"))
    assert [d.label for d in kept] == ["person", "dog"]


def test_filter_none_or_empty_keeps_everything():
    assert [d.label for d in filter_and_rename(_dets())] == ["person", "car", "dog"]
    assert [d.label for d in filter_and_rename(_dets(), classes=())] == ["person", "car", "dog"]
    assert [d.label for d in filter_and_rename(_dets(), classes=[])] == ["person", "car", "dog"]


def test_filter_unknown_class_keeps_nothing():
    assert filter_and_rename(_dets(), classes=("bicycle",)) == []


def test_class_map_renames_and_passes_unmapped_through():
    kept = filter_and_rename(_dets(), class_map={"person": "pedestrian", "dog": "puppy"})
    assert [d.label for d in kept] == ["pedestrian", "car", "puppy"]
    assert [d.source_label for d in kept] == ["person", "car", "dog"]


def test_filter_uses_source_names_before_mapping():
    # "person" is kept, then renamed; filtering by the mapped name keeps nothing.
    kept = filter_and_rename(_dets(), classes=("person",), class_map={"person": "pedestrian"})
    assert [d.label for d in kept] == ["pedestrian"]
    assert kept[0].source_label == "person"
    assert filter_and_rename(_dets(), classes=("pedestrian",), class_map={"person": "pedestrian"}) == []


def test_refiltering_an_already_mapped_detection_uses_its_source_label():
    mapped = filter_and_rename(_dets(), classes=("person",), class_map={"person": "pedestrian"})
    again = filter_and_rename(mapped, classes=("person",), class_map={"person": "human"})
    assert [d.label for d in again] == ["human"]


def test_filter_preserves_geometry_and_confidence():
    det = Detection("person", 0.9, (1, 2, 3, 4), ((1, 2), (3, 4), (1, 4)), "person")
    kept = filter_and_rename([det], class_map={"person": "human"})
    assert kept[0].box == (1, 2, 3, 4)
    assert kept[0].polygon == ((1, 2), (3, 4), (1, 4))
    assert kept[0].confidence == 0.9
