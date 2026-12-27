"""Ultralytics YOLO / SAM wrapper.

This module is the only place that talks to the models. It converts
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


def load_sam(model: str) -> Any:
    """Load Segment Anything weights with Ultralytics (``SAM``).

    Accepts SAM, SAM 2 / 2.1, MobileSAM, ... weights supported by
    ``ultralytics.SAM`` (e.g. ``sam_b.pt``, ``sam2.1_t.pt``, ``mobile_sam.pt``).
    """
    try:
        from ultralytics import SAM
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ModelLoadError(
            "ultralytics is not installed; run: pip install -r requirements.txt"
        ) from exc
    try:
        sam = SAM(model)
    except Exception as exc:
        raise ModelLoadError(f"could not load SAM model {model!r}: {exc}") from exc
    task = getattr(sam, "task", None)
    if task != "segment":
        raise ModelLoadError(
            f"SAM model {model!r} reported unsupported task {task!r}; expected 'segment'"
        )
    return sam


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


def _clip_box(
    box: tuple[float, float, float, float], width: int, height: int
) -> tuple[float, float, float, float] | None:
    """Clip ``xyxy`` to the image; ``None`` if no visible area remains."""
    x1, y1, x2, y2 = box
    left, right = sorted((float(x1), float(x2)))
    top, bottom = sorted((float(y1), float(y2)))
    left = min(max(left, 0.0), float(width))
    right = min(max(right, 0.0), float(width))
    top = min(max(top, 0.0), float(height))
    bottom = min(max(bottom, 0.0), float(height))
    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)


def polygons_from_sam_result(result: Any) -> list[tuple[tuple[float, float], ...] | None]:
    """Extract ``masks.xy`` polygons from one Ultralytics SAM result."""
    masks = getattr(result, "masks", None)
    if masks is None:
        return []
    raw_polygons = _as_list(getattr(masks, "xy", None))
    polygons: list[tuple[tuple[float, float], ...] | None] = []
    for raw in raw_polygons:
        if raw is None:
            polygons.append(None)
            continue
        points: list[tuple[float, float]] = []
        for point in _as_list(raw):
            if point is None or len(point) < 2:
                continue
            points.append((float(point[0]), float(point[1])))
        polygons.append(tuple(points))
    return polygons


def refine_with_sam(
    sam_model: Any,
    image: LoadedImage,
    detections: Sequence[Detection],
    *,
    device: str | None = None,
) -> list[Detection]:
    """Segment each detection with SAM, prompted by the YOLO box.

    Returns one :class:`Detection` per prompted detection with the same
    label, confidence and box, and the SAM mask outline as ``polygon`` (in
    original-image pixel coordinates). Detections without a usable box are
    skipped because SAM cannot be prompted for them.
    """
    prompts: list[list[float]] = []
    prompted: list[Detection] = []
    for detection in detections:
        if detection.box is None:
            continue
        clipped = _clip_box(detection.box, image.width, image.height)
        if clipped is None:
            continue
        prompted.append(detection)
        prompts.append([float(value) for value in clipped])

    if not prompts:
        return []

    kwargs: dict[str, Any] = {
        "source": image.rgb,
        "bboxes": prompts,
        "verbose": False,
    }
    if device:
        kwargs["device"] = device
    try:
        results = sam_model.predict(**kwargs)
        results = list(results) if results is not None else []
    except Exception as exc:
        raise InferenceError(
            f"SAM inference failed ({type(exc).__name__}: {exc})"
        ) from exc

    if not results:
        raise InferenceError("SAM returned no results for the box prompts")
    polygons = polygons_from_sam_result(results[0])
    if len(polygons) != len(prompts):
        raise InferenceError(
            f"SAM returned {len(polygons)} mask(s) for {len(prompts)} box prompt(s)"
        )

    refined: list[Detection] = []
    for detection, polygon in zip(prompted, polygons):
        refined.append(
            Detection(
                label=detection.label,
                confidence=detection.confidence,
                box=detection.box,
                polygon=polygon,
                source_label=detection.source_label,
            )
        )
    return refined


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
