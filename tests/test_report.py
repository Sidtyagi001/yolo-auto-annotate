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
