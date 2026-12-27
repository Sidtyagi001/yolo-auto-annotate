"""Run results, CSV reports, and the end-of-run summary."""

from __future__ import annotations

import csv
import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence

if TYPE_CHECKING:  # pragma: no cover - typing only (avoids an import cycle)
    from .evaluate import EvaluationResult

STATUS_PROCESSED = "processed"
STATUS_SKIPPED_EXISTING = "skipped_existing"
STATUS_SKIPPED_CORRUPT = "skipped_corrupt"
STATUS_FAILED = "failed"
ALL_STATUSES = (
    STATUS_PROCESSED,
    STATUS_SKIPPED_EXISTING,
    STATUS_SKIPPED_CORRUPT,
    STATUS_FAILED,
)

REPORT_COLUMNS = [
    "image",
    "status",
    "width",
    "height",
    "exif_rotated",
    "num_objects",
    "mean_confidence",
    "min_confidence",
    "low_conf_objects",
    "needs_review",
    "objects",
    "json_path",
    "error",
]
SUMMARY_COLUMNS = ["section", "key", "value"]


@dataclass
class ImageResult:
    """Outcome for one discovered image."""

    image: str
    status: str
    width: int | None = None
    height: int | None = None
    exif_rotated: bool = False
    num_objects: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    mean_confidence: float | None = None
    min_confidence: float | None = None
    low_conf_objects: int = 0
    needs_review: bool = False
    json_path: str = ""
    error: str = ""


def summary_path_for(report_path: str | os.PathLike[str]) -> Path:
    """``report.csv`` -> ``report_summary.csv``."""
    path = Path(report_path)
    suffix = path.suffix or ".csv"
    return path.with_name(f"{path.stem}_summary{suffix}")


@dataclass
class RunResult:
    """Everything produced by one annotation run."""

    results: list[ImageResult]
    task: str
    report_path: Path
    output_dir: Path
    images_discovered: int
    summary_path: Path | None = None
    pipeline: str = "yolo"
    sam_model: str | None = None
    review_queue_dir: Path | None = None
    review_queue_pending: int = 0
    review_queue_reviewed: int = 0
    review_queue_total: int = 0
    evaluation: "EvaluationResult | None" = None

    def __post_init__(self) -> None:
        if self.summary_path is None:
            self.summary_path = summary_path_for(self.report_path)

    def status_counts(self) -> dict[str, int]:
        counts = {status: 0 for status in ALL_STATUSES}
        for result in self.results:
            counts[result.status] = counts.get(result.status, 0) + 1
        return counts


def objects_per_class(run: RunResult) -> dict[str, int]:
    """Total exported objects per (mapped) label across processed images."""
    totals: Counter[str] = Counter()
    for result in run.results:
        if result.status == STATUS_PROCESSED:
            totals.update(result.class_counts)
    return dict(sorted(totals.items(), key=lambda item: (-item[1], item[0])))


def review_images(run: RunResult) -> list[ImageResult]:
    """Processed images flagged low-confidence, most concerning first."""
    flagged = [
        result
        for result in run.results
        if result.status == STATUS_PROCESSED and result.needs_review
    ]
    return sorted(
        flagged,
        key=lambda r: (
            r.mean_confidence if r.mean_confidence is not None else 1.0,
            r.min_confidence if r.min_confidence is not None else 1.0,
            r.image.lower(),
        ),
    )


def objects_text(class_counts: dict[str, int]) -> str:
    """``{"person": 2, "bus": 1}`` -> ``"bus:1;person:2"``."""
    return ";".join(f"{label}:{count}" for label, count in sorted(class_counts.items()))


def _fmt_conf(value: float | None) -> str:
    return "" if value is None else f"{value:.4f}"


def build_report_rows(run: RunResult) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for r in run.results:
        rows.append(
            [
                r.image,
                r.status,
                "" if r.width is None else r.width,
                "" if r.height is None else r.height,
                "yes" if r.exif_rotated else "no",
                r.num_objects,
                _fmt_conf(r.mean_confidence),
                _fmt_conf(r.min_confidence),
                r.low_conf_objects,
                "yes" if r.needs_review else "no",
                objects_text(r.class_counts),
                r.json_path,
                r.error,
            ]
        )
    return rows


def build_summary_rows(run: RunResult) -> list[list[Any]]:
    counts = run.status_counts()
    per_class = objects_per_class(run)
    rows: list[list[Any]] = [
        ["run", "images_discovered", run.images_discovered],
        ["run", "processed", counts[STATUS_PROCESSED]],
        ["run", "skipped_existing", counts[STATUS_SKIPPED_EXISTING]],
        ["run", "skipped_corrupt", counts[STATUS_SKIPPED_CORRUPT]],
        [
            "run",
            "skipped_total",
            counts[STATUS_SKIPPED_EXISTING] + counts[STATUS_SKIPPED_CORRUPT],
        ],
        ["run", "failed", counts[STATUS_FAILED]],
        ["run", "total_objects", sum(per_class.values())],
        ["run", "images_needing_review", len(review_images(run))],
        ["run", "model_task", run.task],
        ["run", "pipeline", run.pipeline],
    ]
    if run.sam_model:
        rows.append(["run", "sam_model", run.sam_model])
    if run.review_queue_dir is not None:
        rows.append(["run", "review_queue_pending", run.review_queue_pending])
        rows.append(["run", "review_queue_reviewed", run.review_queue_reviewed])
        rows.append(["run", "review_queue_total", run.review_queue_total])
    for label, count in per_class.items():
        rows.append(["class", label, count])
    for rank, r in enumerate(review_images(run), start=1):
        rows.append(
            [
                "review",
                f"{rank}. {r.image}",
                (
                    f"mean_conf={_fmt_conf(r.mean_confidence)}; "
                    f"min_conf={_fmt_conf(r.min_confidence)}; "
                    f"low_conf_objects={r.low_conf_objects}/{r.num_objects}; "
                    f"objects={objects_text(r.class_counts)}"
                ),
            ]
        )
    if run.evaluation is not None:
        metrics = run.evaluation.metrics
        overall = metrics.get("overall", {})
        for key in (
            "precision",
            "recall",
            "f1",
            "mask_iou",
            "mask_iou_over_gt",
            "tp",
            "fp",
            "fn",
            "gt_objects",
            "pred_objects",
            "failed_cases",
        ):
            value = overall.get(key)
            rows.append(["eval", key, _fmt_metric(value) if isinstance(value, float) or value is None else value])
        rows.append(["eval", "iou_threshold", metrics.get("iou_threshold", "")])
    return rows


def _fmt_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _write_csv_atomic(
    path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def write_reports(run: RunResult, report_path: str | os.PathLike[str] | None = None) -> tuple[Path, Path]:
    """Write the per-image CSV and the summary CSV. Returns ``(report, summary)``."""
    if report_path is not None:
        run.report_path = Path(report_path)
        run.summary_path = summary_path_for(run.report_path)
    assert run.summary_path is not None
    _write_csv_atomic(run.report_path, REPORT_COLUMNS, build_report_rows(run))
    _write_csv_atomic(run.summary_path, SUMMARY_COLUMNS, build_summary_rows(run))
    return run.report_path, run.summary_path


def format_summary(run: RunResult) -> str:
    """Human-readable end-of-run summary for the CLI / notebook."""
    counts = run.status_counts()
    per_class = objects_per_class(run)
    review = review_images(run)
    lines = [
        f"Images discovered : {run.images_discovered}",
        f"Processed         : {counts[STATUS_PROCESSED]}",
        f"Skipped (existing): {counts[STATUS_SKIPPED_EXISTING]}",
        f"Skipped (corrupt) : {counts[STATUS_SKIPPED_CORRUPT]}",
        f"Failed            : {counts[STATUS_FAILED]}",
        f"Objects           : {sum(per_class.values())}",
    ]
    if per_class:
        lines.append(
            "Objects per class : "
            + ", ".join(f"{label}={count}" for label, count in per_class.items())
        )
    if review:
        lines.append(f"Review first      : {len(review)} low-confidence image(s)")
        for rank, r in enumerate(review, start=1):
            lines.append(
                f"  {rank}. {r.image}  mean={_fmt_conf(r.mean_confidence)}  "
                f"min={_fmt_conf(r.min_confidence)}  "
                f"low-conf objects={r.low_conf_objects}/{r.num_objects}  "
                f"[{objects_text(r.class_counts)}]"
            )
    else:
        lines.append("Review first      : none flagged as low-confidence")
    if run.pipeline == "yolo_sam":
        lines.append(f"Pipeline          : YOLO + SAM ({run.sam_model})")
    else:
        lines.append(f"Pipeline          : YOLO ({run.task})")
    if run.review_queue_dir is not None:
        lines.append(
            f"Review queue      : {run.review_queue_pending} pending, "
            f"{run.review_queue_reviewed} reviewed -> {run.review_queue_dir}"
        )
    if run.evaluation is not None:
        metrics = run.evaluation.metrics
        overall = metrics.get("overall", {})
        threshold = float(metrics.get("iou_threshold", 0.5))
        lines.append(
            "Evaluation        : "
            f"precision={_fmt_metric(overall.get('precision'))} "
            f"recall={_fmt_metric(overall.get('recall'))} "
            f"f1={_fmt_metric(overall.get('f1'))} "
            f"mask_iou={_fmt_metric(overall.get('mask_iou'))} "
            f"(TP={overall.get('tp', 0)} FP={overall.get('fp', 0)} "
            f"FN={overall.get('fn', 0)}, IoU>={threshold:.2f})"
        )
        failed = metrics.get("failed_cases", {})
        counts = failed.get("counts", {}) or {}
        counts_text = ", ".join(f"{kind}={count}" for kind, count in sorted(counts.items()))
        suffix = f" ({counts_text})" if counts_text else ""
        lines.append(f"Failed cases      : {failed.get('total', 0)}{suffix}")
        lines.append(f"Evaluation report : {run.evaluation.metrics_path}")
    lines.append(f"Report            : {run.report_path}")
    lines.append(f"Summary           : {run.summary_path}")
    return "\n".join(lines)
