"""Tests for run results, CSV reports, and the console summary."""

from __future__ import annotations

import csv
from pathlib import Path

from yolo_auto_annotate.report import (
    REPORT_COLUMNS,
    STATUS_FAILED,
    STATUS_PROCESSED,
    STATUS_SKIPPED_CORRUPT,
    STATUS_SKIPPED_EXISTING,
    SUMMARY_COLUMNS,
    ImageResult,
    RunResult,
    build_report_rows,
    build_summary_rows,
    format_summary,
    objects_per_class,
    objects_text,
    review_images,
    summary_path_for,
    write_reports,
)


def _sample_run() -> RunResult:
    results = [
        ImageResult(
            image="a.jpg", status=STATUS_PROCESSED, width=640, height=480,
            num_objects=3, class_counts={"person": 2, "bus": 1},
            mean_confidence=0.55, min_confidence=0.31, low_conf_objects=1, needs_review=True,
            json_path="out/a.json",
        ),
        ImageResult(
            image="b.png", status=STATUS_PROCESSED, width=100, height=50, exif_rotated=True,
            num_objects=1, class_counts={"car": 1},
            mean_confidence=0.92, min_confidence=0.92, low_conf_objects=0, needs_review=False,
            json_path="out/b.json",
        ),
        ImageResult(
            image="c.jpg", status=STATUS_PROCESSED, width=64, height=48,
            num_objects=2, class_counts={"person": 1, "car": 1},
            mean_confidence=0.40, min_confidence=0.30, low_conf_objects=2, needs_review=True,
            json_path="out/c.json",
        ),
        ImageResult(image="d.jpg", status=STATUS_SKIPPED_EXISTING, json_path="out/d.json"),
        ImageResult(image="e.jpg", status=STATUS_SKIPPED_CORRUPT, error="cannot decode image"),
        ImageResult(image="f.jpg", status=STATUS_FAILED, width=10, height=10, error="boom"),
    ]
    return RunResult(
        results=results,
        task="detect",
        report_path=Path("out/report.csv"),
        output_dir=Path("out"),
        images_discovered=6,
    )


def test_summary_path_for():
    assert summary_path_for("out/report.csv") == Path("out/report_summary.csv")
    assert summary_path_for(Path("x/my.report.csv")) == Path("x/my.report_summary.csv")
    assert summary_path_for("out/report") == Path("out/report_summary.csv")


def test_run_result_sets_summary_path():
    run = _sample_run()
    assert run.summary_path == Path("out/report_summary.csv")
    counts = run.status_counts()
    assert counts == {
        STATUS_PROCESSED: 3,
        STATUS_SKIPPED_EXISTING: 1,
        STATUS_SKIPPED_CORRUPT: 1,
        STATUS_FAILED: 1,
    }


def test_objects_per_class_totals_only_processed_images_sorted_by_count():
    run = _sample_run()
    assert objects_per_class(run) == {"person": 3, "car": 2, "bus": 1}


def test_objects_text_sorted_and_empty():
    assert objects_text({"person": 2, "bus": 1}) == "bus:1;person:2"
    assert objects_text({}) == ""


def test_review_images_sorted_most_concerning_first():
    run = _sample_run()
    assert [r.image for r in review_images(run)] == ["c.jpg", "a.jpg"]


def test_build_report_rows_columns_and_formatting():
    run = _sample_run()
    rows = build_report_rows(run)
    assert len(rows) == 6

    first = dict(zip(REPORT_COLUMNS, rows[0]))
    assert first["image"] == "a.jpg"
    assert first["status"] == STATUS_PROCESSED
    assert first["width"] == 640 and first["height"] == 480
    assert first["exif_rotated"] == "no"
    assert first["num_objects"] == 3
    assert first["mean_confidence"] == "0.5500"
    assert first["min_confidence"] == "0.3100"
    assert first["low_conf_objects"] == 1
    assert first["needs_review"] == "yes"
    assert first["objects"] == "bus:1;person:2"
    assert first["json_path"] == "out/a.json"
    assert first["error"] == ""

    second = dict(zip(REPORT_COLUMNS, rows[1]))
    assert second["exif_rotated"] == "yes"
    assert second["needs_review"] == "no"

    skipped = dict(zip(REPORT_COLUMNS, rows[3]))
    assert skipped["status"] == STATUS_SKIPPED_EXISTING
    assert skipped["width"] == "" and skipped["mean_confidence"] == ""
    assert skipped["json_path"] == "out/d.json"

    corrupt = dict(zip(REPORT_COLUMNS, rows[4]))
    assert corrupt["status"] == STATUS_SKIPPED_CORRUPT
    assert corrupt["error"] == "cannot decode image"
    assert corrupt["objects"] == ""


def test_build_summary_rows_sections():
    run = _sample_run()
    rows = build_summary_rows(run)
    run_rows = {key: value for section, key, value in rows if section == "run"}
    assert run_rows["images_discovered"] == 6
    assert run_rows["processed"] == 3
    assert run_rows["skipped_existing"] == 1
    assert run_rows["skipped_corrupt"] == 1
    assert run_rows["skipped_total"] == 2
    assert run_rows["failed"] == 1
    assert run_rows["total_objects"] == 6
    assert run_rows["images_needing_review"] == 2
    assert run_rows["model_task"] == "detect"

    class_rows = [(key, value) for section, key, value in rows if section == "class"]
    assert class_rows == [("person", 3), ("car", 2), ("bus", 1)]

    review_rows = [(key, value) for section, key, value in rows if section == "review"]
    assert [key for key, _ in review_rows] == ["1. c.jpg", "2. a.jpg"]
    assert review_rows[0][1] == (
        "mean_conf=0.4000; min_conf=0.3000; low_conf_objects=2/2; objects=car:1;person:1"
    )
    assert review_rows[1][1] == (
        "mean_conf=0.5500; min_conf=0.3100; low_conf_objects=1/3; objects=bus:1;person:2"
    )


def test_write_reports_creates_both_csvs(tmp_path: Path):
    run = _sample_run()
    run.report_path = tmp_path / "reports" / "run.csv"
    report_path, summary_path = write_reports(run, tmp_path / "reports" / "run.csv")

    assert report_path == tmp_path / "reports" / "run.csv"
    assert summary_path == tmp_path / "reports" / "run_summary.csv"
    assert run.report_path == report_path and run.summary_path == summary_path

    with open(report_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0].keys()) == REPORT_COLUMNS
    assert len(rows) == 6
    assert rows[2]["status"] == STATUS_PROCESSED and rows[2]["low_conf_objects"] == "2"

    with open(summary_path, encoding="utf-8", newline="") as handle:
        summary_rows = list(csv.reader(handle))
    assert summary_rows[0] == SUMMARY_COLUMNS
    assert ["run", "processed", "3"] in summary_rows
    assert ["class", "person", "3"] in summary_rows
    assert any(row[0] == "review" and row[1] == "1. c.jpg" for row in summary_rows)
    # No temp files left behind.
    assert sorted(p.name for p in (tmp_path / "reports").iterdir()) == ["run.csv", "run_summary.csv"]


def test_write_reports_empty_run(tmp_path: Path):
    run = RunResult(
        results=[],
        task="detect",
        report_path=tmp_path / "report.csv",
        output_dir=tmp_path,
        images_discovered=0,
    )
    report_path, summary_path = write_reports(run)
    with open(report_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows == [REPORT_COLUMNS]
    summary = {row[1]: row[2] for row in csv.reader(open(summary_path, encoding="utf-8")) if row and row[0] == "run"}
    assert summary["images_discovered"] == "0" and summary["processed"] == "0"


def test_format_summary_lists_metrics_classes_and_review_order():
    text = format_summary(_sample_run())
    assert "Images discovered : 6" in text
    assert "Processed         : 3" in text
    assert "Skipped (existing): 1" in text
    assert "Skipped (corrupt) : 1" in text
    assert "Failed            : 1" in text
    assert "Objects           : 6" in text
    assert "Objects per class : person=3, car=2, bus=1" in text
    assert "Review first      : 2 low-confidence image(s)" in text
    review_lines = [line for line in text.splitlines() if line.strip().startswith(("1.", "2."))]
    assert review_lines[0].strip().startswith("1. c.jpg")
    assert "low-conf objects=2/2" in review_lines[0]
    assert review_lines[1].strip().startswith("2. a.jpg")
    assert "Report            : out\\report.csv" in text or "Report            : out/report.csv" in text


def test_format_summary_without_review_or_objects():
    run = RunResult(
        results=[ImageResult(image="a.jpg", status=STATUS_PROCESSED, width=10, height=10, json_path="out/a.json")],
        task="segment",
        report_path=Path("out/report.csv"),
        output_dir=Path("out"),
        images_discovered=1,
    )
    text = format_summary(run)
    assert "Objects           : 0" in text
    assert "Review first      : none flagged as low-confidence" in text
    assert "Objects per class" not in text


# ---------------------------------------------------------------------------
# v2: pipeline / review queue / evaluation summary fields
# ---------------------------------------------------------------------------


def _eval_stub(overall_overrides=None, *, failed_counts=None, iou_threshold=0.5):
    from types import SimpleNamespace

    overall = {
        "gt_objects": 3,
        "pred_objects": 3,
        "tp": 1,
        "fp": 2,
        "fn": 2,
        "precision": 1 / 3,
        "recall": 0.5,
        "f1": 0.4,
        "mask_iou": 0.75,
        "mask_iou_over_gt": 0.25,
        "failed_cases": 4,
    }
    overall.update(overall_overrides or {})
    counts = {"false_negative": 2, "false_positive": 2} if failed_counts is None else failed_counts
    metrics = {
        "version": 1,
        "iou_threshold": iou_threshold,
        "overall": overall,
        "failed_cases": {"total": sum(counts.values()), "counts": counts},
    }
    return SimpleNamespace(metrics=metrics, metrics_path=Path("out/evaluation/metrics.json"))


def _v2_run():
    run = _sample_run()
    run.pipeline = "yolo_sam"
    run.sam_model = "sam2.1_t.pt"
    run.review_queue_dir = Path("out/review_queue")
    run.review_queue_pending = 1
    run.review_queue_reviewed = 2
    run.review_queue_total = 3
    run.evaluation = _eval_stub()
    return run


def test_v2_summary_rows_include_pipeline_queue_and_evaluation():
    rows = build_summary_rows(_v2_run())
    run_rows = {key: value for section, key, value in rows if section == "run"}
    assert run_rows["pipeline"] == "yolo_sam"
    assert run_rows["sam_model"] == "sam2.1_t.pt"
    assert run_rows["review_queue_pending"] == 1
    assert run_rows["review_queue_reviewed"] == 2
    assert run_rows["review_queue_total"] == 3

    eval_rows = [(key, value) for section, key, value in rows if section == "eval"]
    assert eval_rows == [
        ("precision", "0.3333"),
        ("recall", "0.5000"),
        ("f1", "0.4000"),
        ("mask_iou", "0.7500"),
        ("mask_iou_over_gt", "0.2500"),
        ("tp", 1),
        ("fp", 2),
        ("fn", 2),
        ("gt_objects", 3),
        ("pred_objects", 3),
        ("failed_cases", 4),
        ("iou_threshold", 0.5),
    ]
    # The eval section comes after the class/review sections.
    sections = [section for section, _, _ in rows]
    assert sections.index("eval") > max(i for i, s in enumerate(sections) if s == "review")
    assert sections.index("eval") > max(i for i, s in enumerate(sections) if s == "class")


def test_v2_format_summary_prints_pipeline_queue_and_evaluation():
    run = _v2_run()
    text = format_summary(run)
    lines = text.splitlines()
    assert "Pipeline          : YOLO + SAM (sam2.1_t.pt)" in lines
    assert f"Review queue      : 1 pending, 2 reviewed -> {run.review_queue_dir}" in lines
    assert (
        "Evaluation        : precision=0.3333 recall=0.5000 f1=0.4000 mask_iou=0.7500 "
        "(TP=1 FP=2 FN=2, IoU>=0.50)" in lines
    )
    assert "Failed cases      : 4 (false_negative=2, false_positive=2)" in lines
    assert f"Evaluation report : {run.evaluation.metrics_path}" in lines
    # Evaluation/queue lines are printed before the report paths.
    assert lines.index("Failed cases      : 4 (false_negative=2, false_positive=2)") < next(
        i for i, line in enumerate(lines) if line.startswith("Report            :")
    )


def test_v1_style_run_has_no_v2_lines_or_rows():
    run = _sample_run()
    text = format_summary(run)
    assert "Pipeline          : YOLO (detect)" in text
    for absent in ("Review queue", "Evaluation", "Failed cases", "YOLO + SAM"):
        assert absent not in text
    rows = build_summary_rows(run)
    run_rows = {key: value for section, key, value in rows if section == "run"}
    assert run_rows["pipeline"] == "yolo"
    assert "sam_model" not in run_rows
    assert "review_queue_pending" not in run_rows
    assert not [row for row in rows if row[0] == "eval"]


def test_v2_summary_with_no_matches_uses_na_and_zero_failures():
    run = _sample_run()
    run.pipeline = "yolo_sam"
    run.sam_model = "sam_b.pt"
    run.review_queue_dir = Path("out/review_queue")
    run.evaluation = _eval_stub(
        {
            "gt_objects": 0, "pred_objects": 0, "tp": 0, "fp": 0, "fn": 0,
            "precision": None, "recall": None, "f1": None, "mask_iou": None,
            "mask_iou_over_gt": None, "failed_cases": 0,
        },
        failed_counts={},
        iou_threshold=0.6,
    )
    text = format_summary(run)
    assert (
        "Evaluation        : precision=n/a recall=n/a f1=n/a mask_iou=n/a "
        "(TP=0 FP=0 FN=0, IoU>=0.60)" in text
    )
    assert "Failed cases      : 0" in "\n".join(
        line for line in text.splitlines() if line.startswith("Failed cases")
    )
    assert "Failed cases      : 0 (" not in text
    eval_rows = {key: value for section, key, value in build_summary_rows(run) if section == "eval"}
    assert eval_rows["precision"] == "n/a" and eval_rows["mask_iou"] == "n/a"
    assert eval_rows["tp"] == 0 and eval_rows["iou_threshold"] == 0.6
