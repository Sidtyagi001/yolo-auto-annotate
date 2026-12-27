# YOLO Auto-Annotation Tool

Run Ultralytics YOLO inference on a folder of images and export **LabelMe JSON
pre-annotations** for human review — from the command line, from Python, or
end-to-end in Google Colab.

- **Detection models** (`yolo26n.pt`, custom detection `.pt`) → LabelMe
  **rectangles**.
- **Instance-segmentation models** (`yolo26n-seg.pt`, custom `-seg.pt`) →
  LabelMe **polygons**, simplified with a configurable pixel tolerance.
- **Safe by default**: existing JSON files are never overwritten unless you ask,
  so re-running the same command resumes an interrupted run. Corrupt images are
  skipped and logged instead of stopping the batch.
- **EXIF-aware**: orientation is applied before inference, so boxes/polygons
  line up with how LabelMe displays (and auto-rotates) the photo.
- **Review report**: CSV report + summary with per-class counts and the
  low-confidence images to review first.

---

## Quick start (local)

Requirements: **Python 3.10+**. The first run downloads the official weights
(`yolo26n.pt`, ~5 MB) through Ultralytics.

```bash
# from the project root
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate on macOS/Linux

pip install -r requirements.txt
pip install -e .

# try it on the 5 bundled public sample images
yolo-auto-annotate --images samples/images --output outputs/annotations
```

On Linux/macOS the console script is `.venv/bin/yolo-auto-annotate` (or use
`python -m yolo_auto_annotate` everywhere).

Typical end-of-run output:

```
Images discovered : 5
Processed         : 5
Skipped (existing): 0
Skipped (corrupt) : 0
Failed            : 0
Objects           : 19
Objects per class : horse=6, person=6, bicycle=1, bird=1, bus=1, car=1, dog=1, tie=1, truck=1
Review first      : 2 low-confidence image(s)
  1. horses.jpg  mean=0.6366  min=0.2660  low-conf objects=2/6  [horse:6]
  2. dog.jpg  mean=0.7240  min=0.3795  low-conf objects=1/4  [bicycle:1;car:1;dog:1;truck:1]
Report            : outputs/annotations/report.csv
Summary           : outputs/annotations/report_summary.csv
```

With the segmentation model:

```bash
yolo-auto-annotate --images samples/images --output outputs/annotations_seg --model yolo26n-seg.pt --simplify 2.0
```

Open the results in [LabelMe](https://github.com/wkentaro/labelme):

```bash
pip install labelme
labelme outputs/annotations          # or drag the folder / a JSON onto LabelMe
```

The JSON files are plain LabelMe files (`version` 5.8.1). `imagePath` is
relative to the JSON file, so `outputs/annotations` works next to
`samples/images` without any extra setup. If you move JSON files somewhere on
another drive, LabelMe may not find the image; keep the JSON next to (or at a
fixed relative path from) its images, or use the self-contained zip the
notebook produces.

---

## Notebook: Google Colab (or local Jupyter)

[`notebooks/auto_annotate.ipynb`](notebooks/auto_annotate.ipynb) is a
self-contained notebook: the package source is bundled inside the `.ipynb`, so
uploading that single file to Colab is enough — no `pip install` of this
project, no repo checkout.

1. Open <https://colab.research.google.com> → **File ▸ Upload notebook** →
   choose `notebooks/auto_annotate.ipynb`.
2. Run the cells top to bottom, or just **Runtime ▸ Run all**.

| Cell | What it does |
|---|---|
| Bundled package source | base64 payload of `yolo_auto_annotate/` (generated — do not edit) |
| 1. Install dependencies | installs only the packages that are missing (`ultralytics`, `Pillow`, `PyYAML`, `tqdm`, `matplotlib`) and imports the bundled package |
| 2. Mount Google Drive (optional) | in Colab calls `drive.mount("/content/drive")` (a Google permission prompt appears once); in local Jupyter it reports "skipped". Only needed if images/outputs live in Drive |
| 3. Settings | form with `IMAGE_DIR`, `OUTPUT_DIR`, `MODEL`, `CONF`, `IOU`, `IMGSZ`, `DEVICE`, `CLASSES`, `CLASS_MAP`, `SIMPLIFY`, `LOW_CONF`, `OVERWRITE`, `FETCH_SAMPLES_IF_EMPTY` |
| 4. Run annotation | on the first run with the default settings, downloads the 5 public sample images into `IMAGE_DIR` if it is empty, runs inference, writes JSON + CSV reports, prints the summary |
| 5. Preview exported annotations | re-reads the **exported JSON** and draws the shapes over the images (2×2 / 2-column matplotlib grid, `PREVIEW_COUNT` slider, default 3) |
| 6. Zip and download | builds `auto_annotate_work/<ZIP_NAME>.zip` with `annotations/` (JSON + CSV, same sub-folders as `OUTPUT_DIR`) and `images/`, then calls `files.download(...)` in Colab (browser download); locally it just saves the zip |

Notes for using the notebook:

- **After changing a setting, re-run the Settings cell before running the
  cells below** (or use `Runtime ▸ Run all`). Colab form fields only update the
  Python variables when their own cell runs; the line printed under the form
  shows the values actually in effect.
- Settings paths are relative to the runtime's working directory (`/content`
  in Colab). Defaults: `auto_annotate_work/images` →
  `auto_annotate_work/annotations`. For Google Drive, after mounting use
  absolute paths such as `/content/drive/MyDrive/my_images` and
  `/content/drive/MyDrive/my_annotations`, and untick `FETCH_SAMPLES_IF_EMPTY`
  if you do not want the sample download.
- `CLASSES` is a comma-separated list of **model** class names (`person, car`);
  blank keeps all. `CLASS_MAP` accepts inline `person: pedestrian, car: vehicle`
  or a path to a YAML/JSON mapping file.
- Re-running the Run cell skips images whose JSON already exists. Tick
  `OVERWRITE` to regenerate them.
- The zip rewrites `imagePath` **in the zipped JSON copies only** to
  `../images/<file>` so the extracted zip opens in LabelMe anywhere; the JSON
  files in `OUTPUT_DIR` are untouched.
- If a cell reports a missing package right after installation, choose
  **Runtime ▸ Restart session** and run from the install cell again.

### Regenerating the notebook after changing `src/`

The notebook embeds a deterministic zip of `src/yolo_auto_annotate/*.py`.
After editing the package run:

```bash
python scripts/build_notebook.py
pytest tests/test_notebook.py
```

`tests/test_notebook.py` fails if the notebook is stale relative to `src/`.

---

## CLI reference

```
yolo-auto-annotate [options]
```

| Option | Default | Description |
|---|---|---|
| `--config PATH` | `./config.yaml` if present | YAML config file. Unknown keys are rejected |
| `--images DIR` | `datasets/images` (from shipped `config.yaml`) | Folder of input images |
| `--output DIR` | `outputs/annotations` (from shipped `config.yaml`) | Folder for LabelMe JSON files and reports |
| `--model WEIGHTS` | `yolo26n.pt` | Ultralytics weights name (downloaded on first use) or path to custom `.pt`. Task is detected from the weights: `detect` → rectangles, `segment` → polygons; other tasks (classify/pose/obb/…) are rejected |
| `--conf FLOAT` | `0.25` | Minimum detection confidence (0–1) |
| `--iou FLOAT` | `0.7` | NMS IoU threshold (0–1] |
| `--imgsz INT` | `640` | Inference image size (≥ 32) |
| `--device DEVICE` | auto | `cpu`, `0`, `cuda:0`, `mps`, … (passed to Ultralytics) |
| `--classes NAMES` | all | Comma-separated **model** class names to keep (`person,car`); repeatable (`--classes person --classes car`); `--classes ""` keeps all |
| `--class-map FILE` | none | YAML/JSON file mapping model class names to LabelMe labels, e.g. `person: pedestrian` |
| `--simplify PIXELS` | `2.0` | Polygon simplification tolerance in pixels for segmentation models; `0` disables |
| `--low-conf FLOAT` | `0.5` | Objects below this confidence flag their image for review. Must be **strictly greater** than `--conf` |
| `--report CSV` | `<output>/report.csv` | Per-image CSV path; the summary is written next to it as `<stem>_summary.csv` |
| `--overwrite` | off | Replace existing LabelMe JSON files |
| `--recursive` | off | Scan sub-folders too and mirror the folder layout under `output` |
| `--no-progress` | off | Disable the tqdm progress bar |
| `--version`, `-h` | | Version / help |

**Settings precedence:** CLI flags > explicit `--config FILE` > `./config.yaml`
(auto-loaded when present in the current directory) > built-in defaults.
Passing `--config` replaces the automatic `./config.yaml` lookup.

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Finished; no image failed (corrupt/skipped images do not count as failed) |
| `1` | Finished, but at least one image had status `failed` |
| `2` | Configuration, model-loading or path error (nothing started, or bad flags) |
| `130` | Interrupted with Ctrl+C — finished JSON files are kept; rerun the same command to resume |

### Examples

```bash
# segmentation model, stronger polygon simplification
yolo-auto-annotate --images data/photos --output data/labels --model yolo26n-seg.pt --simplify 1.5

# only people and cars, renamed in LabelMe, from a custom config file
yolo-auto-annotate --config my_config.yaml --classes person,car --class-map classes.yaml

# mirror sub-folders, keep already-annotated images untouched (default), resume after interrupt
yolo-auto-annotate --images data/raw --output data/labels --recursive

# regenerate everything in place
yolo-auto-annotate --images data/raw --output data/labels --overwrite

# custom weights and thresholds (low_conf must stay above conf)
yolo-auto-annotate --images data/raw --output data/labels \
  --model weights/best.pt --conf 0.35 --low-conf 0.6 --device cpu
```

---

## Configuration file

`config.yaml` in the project root holds the defaults and documents every key.
Copy it, edit it, and either place it in the directory you run from or pass
`--config path/to/file.yaml`.

```yaml
images: datasets/images
output: outputs/annotations
recursive: false
report: null                     # default: <output>/report.csv
model: yolo26n.pt
conf: 0.25
iou: 0.7
imgsz: 640
device: null                     # null/auto = Ultralytics default
classes: null                    # e.g. [person, car]; null = all
class_map: {}                    # {model class name: LabelMe label}
overwrite: false
simplify: 2.0
low_conf: 0.5
```

- **`classes`** filters on the model's source class names *before* mapping.
- **`class_map`** renames classes *after* filtering. Unmapped classes keep their
  original names. `person: pedestrian` → shapes are labelled `pedestrian`.
- **`low_conf`** must be greater than `conf`; otherwise configuration fails
  with a clear error (no object could ever be flagged).
- `--classes`, `--class-map`, `--recursive`, `--overwrite` etc. given on the
  CLI override the config file.

A class-map file (`--class-map`, or the notebook's `CLASS_MAP` path form) is
just a YAML or JSON mapping:

```yaml
person: pedestrian
car: vehicle
```

---

## What gets written

### LabelMe JSON (one per image)

Default layout is flat: `<output>/<stem>.json`. With `--recursive` the input
sub-folders are mirrored under `output`. If two images in the same output
folder would map to the same JSON (for example `a.jpg` and `a.png` side by
side), the run fails **before** processing any image with a message telling
you to rename them or use `--recursive`.

```json
{
  "version": "5.8.1",
  "flags": {},
  "shapes": [
    {
      "label": "bus",
      "points": [[0.0, 230.48], [803.2, 750.7]],
      "group_id": null,
      "description": "",
      "shape_type": "rectangle",
      "flags": {}
    }
  ],
  "imagePath": "../../samples/images/bus.jpg",
  "imageData": null,
  "imageHeight": 1080,
  "imageWidth": 810
}
```

- Keys and their order match LabelMe's own format (version 5.8.1).
- **Detection** models produce `shape_type: "rectangle"` with two opposite
  corners in pixel coordinates (x1 < x2, y1 < y2), clipped to the image.
- **Segmentation** models produce `shape_type: "polygon"` with ≥ 3 vertices,
  clipped to the image, simplified with the Ramer–Douglas–Peucker algorithm on
  the closed ring (`--simplify` pixels; `0` keeps the raw mask contour).
  Polygons that collapse to fewer than 3 vertices are dropped rather than
  written as invalid shapes, and their confidence is not counted in the report.
- Coordinates are pixels in the **EXIF-rotated** image, and `imageWidth` /
  `imageHeight` are the rotated dimensions — the same frame LabelMe displays.
- `imagePath` is relative to the JSON file's own folder using `/` separators,
  so LabelMe finds the image after moving the whole tree. If image and JSON are
  on different drives (Windows), an absolute POSIX path is used instead.
- `imageData` is always `null` (LabelMe loads the image from `imagePath`).
- Files are written atomically (temp file + rename), so an interrupted run
  never leaves a half-written JSON. Existing JSON is skipped unless
  `--overwrite`.

### CSV reports

Written at the end of a completed run (including runs with skipped or failed
images); both are written atomically. `--report path.csv` moves the per-image
report and the summary becomes `path_summary.csv` next to it. If a run is
interrupted with Ctrl+C, the JSON files finished so far are kept, and the
reports are written by the next completed run.

**`report.csv`** — one row per discovered image, in scan order:

| Column | Meaning |
|---|---|
| `image` | Path relative to the image folder (POSIX separators) |
| `status` | `processed`, `skipped_existing`, `skipped_corrupt`, or `failed` |
| `width`, `height` | EXIF-rotated pixel dimensions (empty if the image could not be decoded) |
| `exif_rotated` | `yes` when EXIF orientation was not 1/absent and had to be applied |
| `num_objects` | Number of shapes written to JSON |
| `mean_confidence`, `min_confidence` | Over the exported shapes (empty when none) |
| `low_conf_objects` | Objects with confidence `< low_conf` |
| `needs_review` | `yes` if any object is below `low_conf` **or** the image's mean confidence is below `low_conf`; images with zero objects are not flagged |
| `objects` | Per-class counts, e.g. `bus:1;person:4` |
| `json_path` | JSON file written or expected |
| `error` | Message for corrupt/failed images, otherwise empty |

**`report_summary.csv`** — long format `section,key,value`:

- `run,*`: `images_discovered`, `processed`, `skipped_existing`,
  `skipped_corrupt`, `skipped_total`, `failed`, `total_objects`,
  `images_needing_review`, `model_task`.
- `class,<label>,<count>`: total exported objects per (mapped) label, highest
  count first.
- `review,<rank>. <image>,mean_conf=…; min_conf=…; low_conf_objects=…; objects=…`:
  images to inspect first, sorted by **lowest mean confidence**, then lowest
  min confidence, then name.

---

## Behaviour details

- **Supported images:** `.jpg .jpeg .png .bmp .tif .tiff .webp`. Hidden files
  and hidden folders are ignored. Files are discovered sorted by path.
- **Resume after interruption:** already-written JSON files are skipped
  (`[skip] ... already exists`) and reported as `skipped_existing`. Rerunning
  the identical command continues where it stopped. Use `--overwrite` to
  regenerate them.
- **Corrupt images** (unreadable, truncated, not actually an image, …): status
  `skipped_corrupt`, printed as `[corrupt] <image>: <reason>`, run continues and
  exits `0` if nothing else failed.
- **Per-image failures** (inference or write error): status `failed`, printed
  as `[failed] <image>: <reason>`, other images continue, exit code `1`.
- **No images found:** prints a warning, writes empty reports, exits `0`.
- The model is loaded **once** per run; an unsupported task or missing weights
  stops the run immediately with exit code `2`.

---

## Python API

```python
from yolo_auto_annotate.config import Settings
from yolo_auto_annotate.pipeline import run_annotation
from yolo_auto_annotate.report import format_summary

settings = Settings(
    images="samples/images",
    output="outputs/annotations",
    model="yolo26n.pt",
    conf=0.25,
    low_conf=0.5,
    classes=("person", "bus"),
    class_map={"person": "pedestrian"},
    overwrite=False,
)
run = run_annotation(settings, progress=True)
print(format_summary(run))
```

Helpers used by the notebook:

```python
from yolo_auto_annotate.samples import fetch_sample_images      # download the 5 public samples
from yolo_auto_annotate.bundle import build_review_zip         # annotations/ + images/ zip for LabelMe
from yolo_auto_annotate.config import parse_class_map_spec     # "person: pedestrian, ..." or a file path

fetch_sample_images("auto_annotate_work/images")
build_review_zip("auto_annotate_work/annotations", "auto_annotate_work/images",
                 "auto_annotate_work/labelme_annotations.zip")
```

---

## Project layout

```
yolo-auto-annotate/
├── config.yaml                   # documented default settings
├── pyproject.toml                # packaging, console script, pytest config
├── requirements.txt
├── notebooks/
│   └── auto_annotate.ipynb       # generated, self-contained Colab/Jupyter notebook
├── scripts/
│   └── build_notebook.py         # regenerates the notebook from src/
├── src/yolo_auto_annotate/
│   ├── labelme.py                # LabelMe format, rectangles, polygons + RDP, atomic JSON write
│   ├── images.py                 # discovery, EXIF-rotated decoding, ImageLoadError
│   ├── config.py                 # Settings validation, YAML config, class map loading
│   ├── inference.py              # Ultralytics wrapper: load model, predict, filter/rename
│   ├── pipeline.py               # run_annotation: plan, infer, export, collect stats
│   ├── report.py                 # CSV reports, summary text, review ordering
│   ├── samples.py                # download the 5 public sample images
│   ├── bundle.py                 # self-contained review zip (rewrites imagePath in zip copies)
│   ├── cli.py / __main__.py      # argparse CLI
├── samples/
│   ├── README.md                 # image sources
│   └── images/                   # 5 public sample photos
├── tests/
│   ├── test_*.py                 # unit tests (fast, no network, fake model)
│   └── integration/test_real_models.py   # real weights (marked integration)
```

---

## Testing

```bash
# unit tests: 238 tests, no network, no real model (fake model in tests/fakes.py)
python -m pytest

# notebook tests only (layout, form params, compile, bundled source freshness, standalone import)
python -m pytest tests/test_notebook.py

# real-weight integration tests (7 tests; downloads yolo26n.pt and yolo26n-seg.pt if needed;
# takes a few minutes on CPU)
python -m pytest -o addopts="" -m integration tests/integration
```

`pytest` excludes `integration` by default (see `addopts` in `pyproject.toml`),
so the plain run stays fast and offline.

### What has been run and verified

- **Unit tests:** 238 passed (LabelMe export, image/EXIF handling, config
  parsing/validation, inference wrapper, reports, pipeline resume/corrupt/fail
  behaviour, CLI, sample download, review zip, notebook freshness).
- **Integration tests (real weights):** 7 passed — `yolo26n.pt` on the 5 sample
  images (19 rectangles, all in bounds, all JSON keys/order, reports) and
  `yolo26n-seg.pt` on `bus.jpg` + `dog.jpg` (polygons, simplification reduces
  vertices without dropping objects).
- **Local CLI:** both real-model runs on `samples/images` (19 objects detection,
  18 objects segmentation), rerun skips existing JSON, deleting one JSON and
  rerunning processes only that image.
- **Notebook executed locally** with `nbconvert --execute`: all cells pass;
  preview drawn from the exported JSON shows shapes correctly placed.
- **Notebook executed in Google Colab** (Chrome/Brave via the real browser):
  upload of the single `.ipynb`, dependency install, Drive mount, default
  detection run on the 5 samples (19 rectangles), preview, resume re-run
  (5 skipped), segmentation run with `yolo26n-seg.pt` (18 polygons) and the
  polygon preview, and a real browser download of the produced zip (opened and
  re-validated: 5 JSON + 2 CSV + 5 images, `imagePath` resolves).
- **LabelMe compatibility:** the generated JSON files (local detection, local
  segmentation, and the Colab-downloaded zip) were loaded with the official
  `labelme` package (6.3.1) `LabelFile.load()`; it resolved every referenced
  image and read all shapes and labels.

Not automated here: visually checking the shapes inside the LabelMe desktop
GUI — open `outputs/annotations` or the extracted zip with LabelMe to do that.

---

## Notes and limitations

- **Weights availability:** Ultralytics downloads official weights on first
  use, so the first run needs internet access (or pre-download the `.pt` and
  pass its path). Custom detection/segmentation `.pt` files work the same way.
- **Unsupported model tasks:** classification, pose, OBB and tracking models
  are rejected with a clear message (only `detect` and `segment` are exported).
- **Segmentation output quality:** masks depend on the model; `--simplify`
  (default 2 px) trades polygon detail for easier editing. Use `--simplify 0`
  for raw contours.
- **Detection boxes are not simplified or fitted** — exactly the model's
  box, clipped to the image.
- **`low_conf` invariant:** `low_conf` must be above `conf`; if you raise
  `--conf` above 0.5 also raise `--low-conf`.
- **Empty images** (no detections above `conf`) still get a valid JSON with
  `"shapes": []` and are reported with 0 objects; they are not flagged for
  review.
- **Reports are rewritten every run** even when all JSON files are skipped;
  counts reflect that run only (e.g. a resume run shows `processed: 0`,
  `skipped_existing: N`).
- **Windows / Linux / macOS:** paths are handled with `pathlib`; JSON always
  uses `/` in `imagePath`.
