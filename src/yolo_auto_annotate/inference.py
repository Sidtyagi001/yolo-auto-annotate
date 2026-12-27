"""Ultralytics YOLO wrapper.

This module is the only place that talks to the model. It converts
Ultralytics results into plain :class:`Detection` objects so the rest of
the pipeline (and its tests) can work with lightweight fakes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .images import LoadedImage

SUPPORTED_TASKS = ("detect", "segment")


class ModelLoadError(RuntimeError):
    """The model weights could not be loaded or are an unsupported task."""


class InferenceError(RuntimeError):
    """Inference failed for one image."""


@dataclass(frozen=True)
class Detection:
    """One predicted object in original-image pixel coordinates."""

    label: str
    confidence: float
    box: tuple[float, float, float, float] | None = None
    polygon: tuple[tuple[float, float], ...] | None = None
    source_label: str | None = None


def _as_list(values: Any) -> list[Any]:
    """Convert tensors / numpy arrays / sequences to a Python list."""
    if values is None:
        return []
    for attr in ("detach", "cpu"):
        method = getattr(values, attr, None)
        if callable(method):
            values = method()
    tolist = getattr(values, "tolist", None)
    if callable(tolist):
        values = tolist()
    return list(values)


def model_task(model: Any) -> str:
    """Return ``"detect"`` or ``"segment"`` for a loaded model."""
    task = getattr(model, "task", None)
    if task not in SUPPORTED_TASKS:
        raise ModelLoadError(
            f"unsupported model task {task!r}; use a detection model (e.g. yolo26n.pt) "
            "or an instance-segmentation model (e.g. yolo26n-seg.pt)"
        )
    return task


def load_model(model: str) -> Any:
    """Load YOLO weights with Ultralytics (downloads official weights on first use)."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ModelLoadError(
            "ultralytics is not installed; run: pip install -r requirements.txt"
        ) from exc
    try:
        yolo = YOLO(model)
    except Exception as exc:
        raise ModelLoadError(f"could not load YOLO model {model!r}: {exc}") from exc
    model_task(yolo)  # reject classification/pose/obb/... models early
    return yolo


def detections_from_result(result: Any, *, task: str) -> list[Detection]:
    """Convert one Ultralytics result object into :class:`Detection` objects."""
    names: Mapping[Any, Any] = getattr(result, "names", None) or {}
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    xyxy = _as_list(getattr(boxes, "xyxy", None))
    confidences = _as_list(getattr(boxes, "conf", None))
    classes = _as_list(getattr(boxes, "cls", None))

    polygons: list[Any] = []
    if task == "segment":
        masks = getattr(result, "masks", None)
        if masks is not None:
            polygons = _as_list(getattr(masks, "xy", None))

    detections: list[Detection] = []
    for index, raw_conf in enumerate(confidences):
        class_id = int(classes[index]) if index < len(classes) else -1
        name = names.get(class_id, names.get(str(class_id), str(class_id)))  # type: ignore[arg-type]
        label = str(name)

        box: tuple[float, float, float, float] | None = None
        if index < len(xyxy):
            coords = xyxy[index]
            if coords is not None and len(coords) == 4:
                box = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))

        polygon: tuple[tuple[float, float], ...] | None = None
        if task == "segment" and index < len(polygons) and polygons[index] is not None:
            polygon = tuple((float(point[0]), float(point[1])) for point in polygons[index])

        detections.append(
            Detection(
                label=label,
                confidence=float(raw_conf),
                box=box,
                polygon=polygon,
                source_label=label,
            )
        )
    return detections


def predict(
    model: Any,
    image: LoadedImage,
    *,
    conf: float,
    iou: float,
    imgsz: int,
    device: str | None = None,
) -> list[Detection]:
    """Run inference on one EXIF-corrected RGB image."""
    task = model_task(model)
    kwargs: dict[str, Any] = {
        "source": image.rgb,
        "conf": float(conf),
        "iou": float(iou),
        "imgsz": int(imgsz),
        "verbose": False,
    }
    if device:
        kwargs["device"] = device
    if task == "segment":
        # Full-resolution masks give polygons that line up with the image
        # instead of the coarse proto-mask resolution.
        kwargs["retina_masks"] = True

    try:
        results = model.predict(**kwargs)
        results = list(results) if results is not None else []
    except Exception as exc:
        raise InferenceError(f"inference failed ({type(exc).__name__}: {exc})") from exc

    if not results:
        return []
    return detections_from_result(results[0], task=task)


def filter_and_rename(
    detections: Iterable[Detection],
    *,
    classes: Sequence[str] | None = None,
    class_map: Mapping[str, str] | None = None,
) -> list[Detection]:
    """Keep only ``classes`` (source model names) and apply ``class_map``.

    Filtering uses the model's own class names, before mapping. Unmapped
    names pass through unchanged.
    """
    allowed = set(classes) if classes else None
    mapping = dict(class_map or {})
    kept: list[Detection] = []
    for detection in detections:
        source = detection.source_label if detection.source_label is not None else detection.label
        if allowed is not None and source not in allowed:
            continue
        kept.append(
            Detection(
                label=mapping.get(source, source),
                confidence=detection.confidence,
                box=detection.box,
                polygon=detection.polygon,
                source_label=source,
            )
        )
    return kept
