"""Annotation pipeline: discover images, run YOLO, export LabelMe JSON, report."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

from tqdm import tqdm

from .config import ConfigError, Settings
from .images import ImageLoadError, discover_images, load_image_rgb
from .inference import (
    Detection,
    InferenceError,
    filter_and_rename,
    load_model,
    model_task,
    predict,
)
from .labelme import (
    Annotation,
    Shape,
    polygon_from_mask,
    rectangle_from_box,
    relative_image_path,
    write_labelme_json,
)
from .report import (
    STATUS_FAILED,
    STATUS_PROCESSED,
    STATUS_SKIPPED_CORRUPT,
    STATUS_SKIPPED_EXISTING,
    ImageResult,
    RunResult,
    summary_path_for,
    write_reports,
)


def _short_error(exc: BaseException, limit: int = 400) -> str:
    text = " ".join(str(exc).split()) or type(exc).__name__
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def plan_output_paths(
    images: Sequence[Path],
    image_dir: Path,
    output_dir: Path,
    *,
    recursive: bool = False,
) -> dict[Path, Path]:
    """Map each image to its output JSON path.

    Flat output by default (``<output>/<stem>.json``); with ``recursive`` the
    sub-folder layout of ``image_dir`` is mirrored under ``output_dir``.
    Raises :class:`ConfigError` if two images would write the same JSON
    (e.g. ``a.jpg`` and ``a.png`` next to each other).
    """
    plans: dict[Path, Path] = {}
    groups: dict[str, list[tuple[Path, Path]]] = {}
    for image in images:
        if recursive:
            target = output_dir / image.relative_to(image_dir).with_suffix(".json")
        else:
            target = output_dir / f"{image.stem}.json"
        plans[image] = target
        key = os.path.normcase(os.path.abspath(target))
        groups.setdefault(key, []).append((image, target))

    collisions = [items for items in groups.values() if len(items) > 1]
    if collisions:
        details = "; ".join(
            f"{items[0][1].name} <- " + ", ".join(img.name for img, _ in items)
            for items in collisions
        )
        raise ConfigError(
            "multiple images would write the same JSON file: "
            f"{details}. Rename the images or separate them into folders "
            "(use --recursive to mirror folders under the output)."
        )
    return plans


def build_shapes(
    detections: Sequence[Detection],
    *,
    task: str,
    image_width: int,
    image_height: int,
    simplify: float,
) -> list[tuple[Shape, float]]:
    """Turn detections into LabelMe shapes, dropping degenerate ones.

    Detection models -> rectangles; segmentation models -> polygons
    (simplified with ``simplify`` pixels tolerance). Returns
    ``(shape, confidence)`` pairs so the confidence stats describe exactly
    the exported shapes.
    """
    exported: list[tuple[Shape, float]] = []
    for detection in detections:
        if task == "segment":
            if not detection.polygon:
                continue
            shape = polygon_from_mask(
                detection.polygon,
                image_width,
                image_height,
                detection.label,
                simplify_epsilon=float(simplify),
            )
        else:
            if detection.box is None:
                continue
            shape = rectangle_from_box(
                detection.box,
                image_width,
                image_height,
                detection.label,
            )
        if shape is not None:
            exported.append((shape, float(detection.confidence)))
    return exported


def run_annotation(
    settings: Settings,
    *,
    model: Any | None = None,
    progress: bool = True,
    echo: Callable[[str], None] = print,
) -> RunResult:
    """Annotate every image in ``settings.images`` into ``settings.output``.

    * Existing JSON files are skipped (counted as ``skipped_existing``)
      unless ``settings.overwrite`` is true, so an interrupted run resumes
      safely.
    * Corrupt / unreadable images are skipped, logged via ``echo``, and
      recorded in the report.
    * A failure on one image never aborts the batch.
    """
    image_dir, output_dir = settings.require_paths()
    if not image_dir.exists():
        raise FileNotFoundError(f"image folder does not exist: {image_dir}")
    if not image_dir.is_dir():
        raise NotADirectoryError(f"image path is not a folder: {image_dir}")

    images = discover_images(image_dir, recursive=settings.recursive)
    targets = plan_output_paths(
        images, image_dir, output_dir, recursive=settings.recursive
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    if model is None:
        model = load_model(settings.model)
    task = model_task(model)

    if not images:
        echo(f"[warn] no supported images found in {image_dir}")

    results: list[ImageResult] = []
    work = [(image_path, targets[image_path]) for image_path in images]
    bar = tqdm(
        work,
        desc=f"Annotating ({task})",
        unit="img",
        disable=not progress,
    )
    for image_path, target in bar:
        rel = image_path.relative_to(image_dir).as_posix()

        # 1) Resume / never-overwrite guard (before any decoding work).
        if target.exists() and not settings.overwrite:
            results.append(
                ImageResult(
                    image=rel,
                    status=STATUS_SKIPPED_EXISTING,
                    json_path=str(target),
                )
            )
            echo(f"[skip] {rel}: {target.name} already exists (use --overwrite to replace)")
            continue

        # 2) Decode (EXIF-rotated) or skip corrupt files.
        try:
            loaded = load_image_rgb(image_path)
        except (ImageLoadError, FileNotFoundError, OSError) as exc:
            message = _short_error(exc)
            results.append(
                ImageResult(
                    image=rel,
                    status=STATUS_SKIPPED_CORRUPT,
                    error=message,
                )
            )
            echo(f"[corrupt] {rel}: {message}")
            continue

        # 3) Inference + export, isolated per image.
        try:
            detections = predict(
                model,
                loaded,
                conf=settings.conf,
                iou=settings.iou,
                imgsz=settings.imgsz,
                device=settings.device,
            )
            kept = filter_and_rename(
                detections,
                classes=settings.classes,
                class_map=settings.class_map,
            )
            exported = build_shapes(
                kept,
                task=task,
                image_width=loaded.width,
                image_height=loaded.height,
                simplify=settings.simplify,
            )
            annotation = Annotation(
                image_path=relative_image_path(image_path, target),
                image_width=loaded.width,
                image_height=loaded.height,
                shapes=tuple(shape for shape, _ in exported),
            )
            write_labelme_json(annotation, target, overwrite=settings.overwrite)
        except (InferenceError, OSError, ValueError) as exc:
            message = _short_error(exc)
            results.append(
                ImageResult(
                    image=rel,
                    status=STATUS_FAILED,
                    width=loaded.width,
                    height=loaded.height,
                    json_path=str(target),
                    error=message,
                )
            )
            echo(f"[failed] {rel}: {message}")
            continue
        except Exception as exc:  # noqa: BLE001 - keep the batch alive
            message = _short_error(exc)
            results.append(
                ImageResult(
                    image=rel,
                    status=STATUS_FAILED,
                    width=loaded.width,
                    height=loaded.height,
                    json_path=str(target),
                    error=message,
                )
            )
            echo(f"[failed] {rel}: {message}")
            continue

        # 4) Collect stats for the report.
        confidences = [confidence for _, confidence in exported]
        class_counts = dict(Counter(shape.label for shape, _ in exported))
        mean_conf = sum(confidences) / len(confidences) if confidences else None
        min_conf = min(confidences) if confidences else None
        low_objects = sum(1 for c in confidences if c < settings.low_conf)
        needs_review = bool(confidences) and (
            low_objects > 0 or (mean_conf is not None and mean_conf < settings.low_conf)
        )
        results.append(
            ImageResult(
                image=rel,
                status=STATUS_PROCESSED,
                width=loaded.width,
                height=loaded.height,
                exif_rotated=loaded.exif_transposed,
                num_objects=len(exported),
                class_counts=class_counts,
                mean_confidence=mean_conf,
                min_confidence=min_conf,
                low_conf_objects=low_objects,
                needs_review=needs_review,
                json_path=str(target),
            )
        )

    report_path = settings.resolved_report_path()
    run = RunResult(
        results=results,
        task=task,
        report_path=report_path,
        output_dir=output_dir,
        images_discovered=len(images),
        summary_path=summary_path_for(report_path),
    )
    write_reports(run)
    return run
