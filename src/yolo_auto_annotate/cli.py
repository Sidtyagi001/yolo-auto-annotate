"""Command-line interface for the YOLO Auto-Annotation Tool."""

from __future__ import annotations

import argparse
import sys
from typing import Any, Sequence

from . import __version__
from .config import ConfigError, load_class_map_file, load_settings
from .inference import ModelLoadError
from .pipeline import run_annotation
from .report import STATUS_FAILED, format_summary
from .review_queue import mark_reviewed

_EPILOG = """\
Settings precedence: CLI flags > --config file > ./config.yaml > built-in defaults.
Existing JSON files are never overwritten unless --overwrite is given; rerun the
same command to resume an interrupted run. Corrupt images are skipped and listed
in the CSV report.

v2: pass --sam-model (e.g. sam2.1_t.pt) to segment every YOLO box with Segment
Anything and export LabelMe polygons. Low-confidence images are copied to the
review queue (<output>/review_queue). Pass --gt-dir with LabelMe ground truth to
write precision / recall / mask IoU / failed-case reports under <output>/evaluation.

examples:
  yolo-auto-annotate --images samples/images --output outputs/annotations --sam-model sam2.1_t.pt
  yolo-auto-annotate --images data/imgs --output data/labels --sam-model sam2.1_t.pt --gt-dir data/gt
  yolo-auto-annotate --images data/imgs --output data/labels --model yolo26n-seg.pt --simplify 1.5
  yolo-auto-annotate --images data/imgs --output data/labels --classes person,car --class-map classes.yaml
  yolo-auto-annotate --mark-reviewed horse.jpg --output data/labels
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yolo-auto-annotate",
        description=(
            "Run YOLO inference on a folder of images and save LabelMe JSON "
            "pre-annotations for human review. Add --sam-model for YOLO + SAM "
            "polygon annotations, a low-confidence review queue and evaluation."
        ),
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        metavar="PATH",
        help="YAML config file (default: ./config.yaml when present)",
    )
    parser.add_argument(
        "--images", type=str, default=None, metavar="DIR", help="folder of input images"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        metavar="DIR",
        help="folder for LabelMe JSON files and reports",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        metavar="WEIGHTS",
        help=(
            "YOLO weights (default: yolo26n.pt). Without --sam-model, detection models "
            "export rectangles and instance-segmentation models (e.g. yolo26n-seg.pt) "
            "export polygons; with --sam-model every shape is a polygon"
        ),
    )
    parser.add_argument(
        "--sam-model",
        dest="sam_model",
        type=str,
        default=None,
        metavar="WEIGHTS",
        help=(
            "Segment Anything weights (e.g. sam2.1_t.pt, sam_b.pt, mobile_sam.pt). "
            "When set, each YOLO box prompts SAM and all shapes are LabelMe polygons; "
            "pass an empty string to disable a sam_model from config"
        ),
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        metavar="FLOAT",
        help="minimum detection confidence, 0-1 (default: 0.25)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=None,
        metavar="FLOAT",
        help="NMS IoU threshold, 0-1 (default: 0.7)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        metavar="INT",
        help="inference image size (default: 640)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        metavar="DEVICE",
        help="cpu, 0, cuda:0, mps, ... (default: auto / Ultralytics default)",
    )
    parser.add_argument(
        "--classes",
        action="append",
        default=None,
        metavar="NAMES",
        help=(
            "keep only these model class names, comma-separated (e.g. person,car); "
            "repeatable; pass an empty string to keep all classes"
        ),
    )
    parser.add_argument(
        "--class-map",
        dest="class_map",
        type=str,
        default=None,
        metavar="FILE",
        help="YAML/JSON file mapping model class names to LabelMe labels",
    )
    parser.add_argument(
        "--simplify",
        type=float,
        default=None,
        metavar="PIXELS",
        help=(
            "polygon simplification tolerance in pixels for SAM / segmentation "
            "polygons, 0 disables (default: 2.0)"
        ),
    )
    parser.add_argument(
        "--low-conf",
        dest="low_conf",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "objects below this confidence flag their image for review; "
            "must be greater than --conf (default: 0.5)"
        ),
    )
    parser.add_argument(
        "--report",
        type=str,
        default=None,
        metavar="CSV",
        help="per-image CSV report path (default: <output>/report.csv)",
    )
    parser.add_argument(
        "--queue",
        dest="review_queue",
        type=str,
        default=None,
        metavar="DIR",
        help="review queue folder for low-confidence images (default: <output>/review_queue)",
    )
    parser.add_argument(
        "--gt-dir",
        dest="gt_dir",
        type=str,
        default=None,
        metavar="DIR",
        help=(
            "folder of LabelMe ground-truth JSONs mirroring the image folder; "
            "writes precision, recall, mask IoU and failed-case reports to "
            "<output>/evaluation/"
        ),
    )
    parser.add_argument(
        "--eval-iou",
        dest="eval_iou",
        type=float,
        default=None,
        metavar="FLOAT",
        help="IoU threshold for matching predictions to ground truth, 0-1 (default: 0.5)",
    )
    parser.add_argument(
        "--mark-reviewed",
        dest="mark_reviewed",
        type=str,
        default=None,
        metavar="IMAGE",
        help=(
            "mark IMAGE as reviewed in the review queue and exit (queue is "
            "--queue or <output>/review_queue; no inference is run)"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=None,
        help="replace existing LabelMe JSON files (default: never overwrite)",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        default=None,
        help="scan sub-folders too and mirror them under the output folder",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="disable the progress bar",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {
        "images": args.images,
        "output": args.output,
        "model": args.model,
        "sam_model": args.sam_model,
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "device": args.device,
        "simplify": args.simplify,
        "low_conf": args.low_conf,
        "report": args.report,
        "review_queue": args.review_queue,
        "gt_dir": args.gt_dir,
        "eval_iou": args.eval_iou,
        "overwrite": args.overwrite,
        "recursive": args.recursive,
    }
    if args.classes is not None:
        overrides["classes"] = args.classes

    try:
        if args.class_map is not None:
            overrides["class_map"] = load_class_map_file(args.class_map)
        settings = load_settings(args.config, overrides=overrides)
    except (ConfigError, FileNotFoundError, NotADirectoryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.mark_reviewed is not None:
        try:
            queue_dir = settings.resolved_review_queue_path()
        except ConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if mark_reviewed(queue_dir, args.mark_reviewed):
            print(f"[reviewed] {args.mark_reviewed} -> {queue_dir}")
            return 0
        print(
            f"error: no unambiguous queued image {args.mark_reviewed!r} in {queue_dir}",
            file=sys.stderr,
        )
        return 2

    try:
        run = run_annotation(settings, progress=not args.no_progress)
    except (ConfigError, ModelLoadError, FileNotFoundError, NotADirectoryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(
            "\ninterrupted: finished JSON files were kept. "
            "Re-run the same command to resume.",
            file=sys.stderr,
        )
        return 130

    print(format_summary(run))
    return 1 if any(result.status == STATUS_FAILED for result in run.results) else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
