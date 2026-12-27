<h1 align="center">yolo-auto-annotate</h1>

<p align="center">
  <strong>YOLO + Segment Anything (SAM) auto-annotation → LabelMe JSON polygons, human review queue &amp; ground-truth evaluation — CLI, Python API and Google Colab.</strong>
</p>

<p align="center">
  <a href="#testing"><img alt="306 tests passing" src="https://img.shields.io/badge/tests-306%20passing-brightgreen?style=flat-square"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white">
  <img alt="Version 0.2.0" src="https://img.shields.io/badge/version-0.2.0-4F46E5?style=flat-square">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-22C55E?style=flat-square"></a>
  <a href="https://github.com/Sidtyagi001/yolo-auto-annotate/issues"><img alt="PRs welcome" src="https://img.shields.io/badge/PRs-welcome-EC4899?style=flat-square"></a>
</p>

<p align="center">
  <img alt="LabelMe JSON 5.8.1" src="https://img.shields.io/badge/LabelMe%20JSON-5.8.1-F97316?style=flat-square">
  <a href="https://github.com/ultralytics/ultralytics"><img alt="Ultralytics YOLO26" src="https://img.shields.io/badge/Ultralytics-YOLO26-0F172A?style=flat-square"></a>
  <img alt="Segment Anything SAM 2.1" src="https://img.shields.io/badge/Segment%20Anything-SAM%202.1-7C3AED?style=flat-square">
  <a href="https://colab.research.google.com/github/Sidtyagi001/yolo-auto-annotate/blob/main/notebooks/auto_annotate.ipynb"><img alt="Google Colab T4 verified" src="https://img.shields.io/badge/Colab-T4%20verified-F9AB00?style=flat-square&amp;logo=googlecolab&amp;logoColor=white"></a>
</p>

<p align="center">
  <img src="docs/images/annotated-preview.jpg" alt="yolo-auto-annotate output preview: YOLO + SAM polygons drawn on five sample photos (bus, dog, eagle, zidane, horses), with low-confidence images flagged for human review" width="100%">
</p>

<p align="center">
  <sub>Real default run on the 5 bundled samples — <code>yolo26n.pt</code> + <code>sam2.1_t.pt</code> → 19 LabelMe polygons, 2 images flagged for human review. Shapes are drawn directly from the exported JSON files.</sub>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/Sidtyagi001/yolo-auto-annotate/blob/main/notebooks/auto_annotate.ipynb"><img alt="Open yolo-auto-annotate in Google Colab" src="https://colab.research.google.com/assets/colab-badge.svg" height="32"></a>
</p>

## What is yolo-auto-annotate?

**yolo-auto-annotate** is an open-source Python tool that automatically pre-annotates image datasets for [LabelMe](https://github.com/wkentaro/labelme). It runs [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (detection or instance segmentation) on a folder of images, optionally refines every detected box with [Segment Anything (SAM 2)](https://github.com/facebookresearch/sam2) to produce pixel-accurate **polygon** masks, and writes **LabelMe-compatible JSON** annotations. Low-confidence images are routed to a persistent **human review queue**, and any run can be scored against ground-truth LabelMe files with **precision, recall, F1, mask IoU and a failed-cases report**.

It is built for computer-vision teams who want to bootstrap a LabelMe dataset quickly: annotate a folder in one command (or one Colab notebook), review only the uncertain images, measure quality against ground truth, and export LabelMe JSON that opens directly in the LabelMe desktop app. No annotation-format code required.

### Key facts

| | |
|---|---|
| **Input** | Folder of images — `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp` (optional `--recursive`) |
| **Output** | LabelMe JSON v5.8.1 (`polygon` or `rectangle`), `report.csv`, `report_summary.csv`, `review_queue/`, optional `evaluation/` |
| **Models** | YOLO detection (`yolo26n.pt` → rectangles without SAM) or segmentation (`yolo26n-seg.pt` → polygons); SAM 2.1 / SAM / MobileSAM (`sam2.1_t.pt`) box-prompt refinement |
| **Human in the loop** | Persistent review queue for low-confidence images with LabelMe-ready copies and `--mark-reviewed` sign-off |
| **Evaluation** | Precision, recall, F1, mask IoU, mask IoU over GT; per-image, per-class and failed-case CSV/JSON reports |
| **Interfaces** | Command line, Python API, self-contained Google Colab / Jupyter notebook |
| **Verified** | 306 unit tests, 8 real-weight integration tests, real CPU run, Google Colab **T4 GPU** run (5 images in 14.4 s), LabelMe package 6.3.1 + desktop app 5.4.1 |
| **Requirements** | Python 3.10+; CPU, CUDA GPU or Apple MPS (GPU strongly recommended for SAM) |
| **License** | [MIT](LICENSE) |

## Key features

- **YOLO + SAM polygon pipeline** — every kept YOLO detection box prompts SAM in one call per image; the mask contour becomes a LabelMe **polygon** simplified with a configurable pixel tolerance. Labels, confidences and boxes stay YOLO's. Without SAM, detection models export **rectangles** and `*-seg.pt` models export their own polygons.
- **Human review queue** — images with any object below `low_conf` (or a mean confidence below `low_conf`) are copied into `<output>/review_queue/` together with their JSON, ranked by confidence, and reopened/cleared automatically as predictions change. `--mark-reviewed` records a reviewer's sign-off that survives resume runs.
- **Evaluation against ground truth** — point `--gt-dir` at LabelMe ground-truth JSONs to get **precision, recall, F1, mask IoU** (matched pairs and over all GT), per-image / per-class CSVs and a **failed-cases** report (`false_positive`, `false_negative`, `missing_prediction`, `size_mismatch`, …).
- **LabelMe-native output** — JSON keys/order match LabelMe 5.8.1, coordinates are pixels in the EXIF-rotated image, `imagePath` is relative to the JSON folder, and geometry is clipped to image bounds. Generated files were loaded with the official LabelMe package (6.3.1) and opened in the LabelMe desktop app.
- **Safe, resumable batch runs** — existing JSON files are never overwritten unless `--overwrite` is passed; JSON, CSV, zip, queue and evaluation files are written atomically; corrupt images are skipped and logged; a failed image does not stop the batch; Ctrl+C keeps finished JSONs.
- **Class filtering and renaming** — keep only chosen classes (`--classes`), rename labels for LabelMe (`--class-map person: pedestrian`), applied *before* SAM so filtered-out boxes never prompt SAM.
- **One-click Google Colab notebook** — [`notebooks/auto_annotate.ipynb`](notebooks/auto_annotate.ipynb) bundles the package source, exposes form settings, previews the **exported JSON** over the images, prints review-queue / evaluation summaries and builds a zip with `annotations/`, `images/`, `review_queue/` and `evaluation/`.
- **CLI, Python API and helpers** — `yolo-auto-annotate ...`, `run_annotation(Settings(...))`, plus `evaluate_predictions`, `mark_reviewed`, `load_queue` and `build_review_zip`.

> **v2 (0.2.0)** adds the YOLO + SAM polygon pipeline, the persistent human review queue and ground-truth evaluation. The complete v1 YOLO-only pipeline is still available (`--sam-model ""`), so v1 workflows keep working unchanged.

## Screenshots

**LabelMe desktop** — a generated `bus.json` opened in the LabelMe desktop app (5.4.1): 5 polygons (1 `bus` + 4 `person`), numbered vertices and label list intact.

![LabelMe desktop app showing bus.json with bus and person polygons, numbered vertices, Label List and Polygon Labels](docs/images/labelme-desktop.png)

**CLI output** — real end-of-run summary of the default local CPU run (`yolo26n.pt` + `sam2.1_t.pt` on the 5 samples):

![Terminal card with the real CLI summary: 5 processed, 19 objects, 2 images queued for review, YOLO + SAM pipeline](docs/images/cli-output.png)

**Google Colab (T4 GPU, default settings)** — the self-contained notebook run top to bottom with **Runtime ▸ Run all** and untouched defaults (`SAM_MODEL="sam2.1_t.pt"`, `DEVICE=""`):

![Google Colab run cell output: downloads yolo26n.pt and sam2.1_t.pt, annotates 5/5 images in 14.4 s, 19 objects, 2 queued for review](docs/images/colab-run.png)

![Google Colab preview cell: polygons from the exported LabelMe JSON drawn over bus.jpg (5 shapes), dog.jpg (4 shapes) and eagle.jpg (1 shape)](docs/images/colab-preview.png)

## Table of contents

- [What is yolo-auto-annotate?](#what-is-yolo-auto-annotate)
- [Key facts](#key-facts)
- [Key features](#key-features)
- [Screenshots](#screenshots)
- [Pipeline](#pipeline)
- [Quick start (local)](#quick-start-local)
- [Notebook: Google Colab (or local Jupyter)](#notebook-google-colab-or-local-jupyter)
- [CLI reference](#cli-reference)
- [Configuration file](#configuration-file)
- [What gets written](#what-gets-written)
  - [LabelMe JSON (one per image)](#labelme-json-one-per-image)
  - [CSV reports](#csv-reports)
  - [Human review queue](#human-review-queue)
  - [Evaluation against ground truth](#evaluation-against-ground-truth)
- [Behaviour details](#behaviour-details)
- [Python API](#python-api)
- [Project layout](#project-layout)
- [Testing](#testing)
  - [What has been run and verified (v2, 0.2.0)](#what-has-been-run-and-verified-v2-020)
- [FAQ](#faq)
- [Notes and limitations](#notes-and-limitations)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Pipeline

![Pipeline diagram: input images → YOLO detection → class filter and rename → SAM prompts and simplified polygon (or rectangle / model polygon without SAM) → LabelMe JSON + CSV reports → review_queue/, evaluation/ and LabelMe](docs/images/pipeline.png)

- **Always:** one LabelMe JSON per image plus `report.csv` and `report_summary.csv` in `<output>/`.
- **SAM enabled (`--sam-model ...`)** — every kept YOLO box prompts SAM in one call per image; the mask contour becomes a simplified polygon. **SAM disabled (`--sam-model ""`)** — detection models export rectangles and `*-seg.pt` models export their own polygons.
- **Low-confidence images** — any object below `low_conf` **or** a mean confidence below `low_conf` sends a copy of the image and JSON to `<output>/review_queue/` (images with zero objects are never flagged).
- **Ground truth** — with `--gt-dir`, predictions are scored in `<output>/evaluation/` (`metrics.json`, per-class / per-image CSVs, `failed_cases.csv`).
- **Always ready** — open `<output>` (or the queue's `annotations/` folder) directly in LabelMe.

Class filtering happens **before** SAM, so filtered-out boxes never prompt SAM.

---

## Quick start (local)

Requirements: **Python 3.10+**. Ultralytics downloads the official weights on
first use (`yolo26n.pt` ~5 MB; `sam2.1_t.pt` ~75 MB).

```bash
# from the project root
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate on macOS/Linux

pip install -r requirements.txt
pip install -e .

# shipped config.yaml enables YOLO + SAM (sam2.1_t.pt): polygons
yolo-auto-annotate --images samples/images --output outputs/annotations

# YOLO only (rectangles with yolo26n.pt, polygons with yolo26n-seg.pt)
yolo-auto-annotate --images samples/images --output outputs/annotations --sam-model ""

# real GT evaluation: precision, recall, mask IoU, failed cases
yolo-auto-annotate --images samples/images --output outputs/annotations_v2 \
  --sam-model sam2.1_t.pt --gt-dir path/to/ground_truth
```

On Linux/macOS the console script is `.venv/bin/yolo-auto-annotate` (or use
`python -m yolo_auto_annotate` everywhere).

> **Speed:** SAM runs at its own resolution (1024 px) and is slow on CPU
> (roughly a minute per image in our local tests even after warm-up). On a
> Colab **T4 GPU** the 5 sample images took 14.4 s (plus ~1–2 min for the first
> install/weight download); with 5 sample images on CPU expect roughly 8
> minutes. Use a GPU (`--device 0` or `--device cuda:0`, or a Colab GPU
> runtime) when available.

Actual end-of-run output of the default YOLO + SAM run on the 5 bundled
samples (local CPU run into `outputs/local_v2_sam`; shown here with the
`outputs/annotations` folder used in the examples above):

```
[review] horses.jpg -> review queue (low_conf_objects=2/6)
[review] dog.jpg -> review queue (low_conf_objects=1/4)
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
Pipeline          : YOLO + SAM (sam2.1_t.pt)
Review queue      : 2 pending, 0 reviewed -> outputs/annotations/review_queue
Report            : outputs/annotations/report.csv
Summary           : outputs/annotations/report_summary.csv
```

With YOLO only, the pipeline line is `Pipeline          : YOLO (detect)` (or
`YOLO (segment)`). When `--gt-dir` is given, three more lines appear before
`Report` (format; the numbers depend on the model and ground truth):

```
Evaluation        : precision=0.9000 recall=0.8000 f1=0.8421 mask_iou=0.8765 (TP=18 FP=2 FN=4, IoU>=0.50)
Failed cases      : 6 (false_negative=4, false_positive=2)
Evaluation report : outputs/annotations/evaluation/metrics.json
```

Open the results in [LabelMe](https://github.com/wkentaro/labelme):

```bash
pip install labelme
labelme outputs/annotations                        # polygons / rectangles
labelme outputs/annotations/review_queue/annotations   # low-confidence images only
```

The JSON files are plain LabelMe files (`version` 5.8.1). `imagePath` is
relative to the JSON file, so `outputs/annotations` works next to
`samples/images` without any extra setup. If you move JSON files somewhere on
another drive, LabelMe may not find the image; keep the JSON next to (or at a
fixed relative path from) its images, or use the self-contained zip the
notebook produces.

---

## Notebook: Google Colab (or local Jupyter)

<p>
  <a href="https://colab.research.google.com/github/Sidtyagi001/yolo-auto-annotate/blob/main/notebooks/auto_annotate.ipynb"><img alt="Open notebooks/auto_annotate.ipynb in Google Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
</p>

[`notebooks/auto_annotate.ipynb`](notebooks/auto_annotate.ipynb) is a
self-contained notebook: the package source is bundled inside the `.ipynb`, so
uploading that single file to Colab is enough — no `pip install` of this
project, no repo checkout.

1. Click the **Open in Colab** badge above, or open
   <https://colab.research.google.com> → **File ▸ Upload notebook** → choose
   `notebooks/auto_annotate.ipynb`.
2. For SAM on the samples, pick a GPU runtime: **Runtime ▸ Change runtime
   type ▸ T4 GPU** (CPU works but each image takes about a minute).
3. Run the cells top to bottom, or just **Runtime ▸ Run all**.

| Cell | What it does |
|---|---|
| Bundled package source | base64 payload of `yolo_auto_annotate/` (generated — do not edit) |
| 1. Install dependencies | installs only the packages that are missing (`ultralytics`, `Pillow`, `PyYAML`, `tqdm`, `numpy`, `matplotlib`) and imports the bundled package |
| 2. Mount Google Drive (optional) | in Colab calls `drive.mount("/content/drive")` (a Google permission prompt appears once); in local Jupyter it reports "skipped". Only needed if images/outputs live in Drive |
| 3. Settings | form with `IMAGE_DIR`, `OUTPUT_DIR`, `MODEL`, `SAM_MODEL`, `CONF`, `IOU`, `IMGSZ`, `DEVICE`, `CLASSES`, `CLASS_MAP`, `SIMPLIFY`, `LOW_CONF`, `OVERWRITE`, `FETCH_SAMPLES_IF_EMPTY`, `QUEUE_DIR`, `GT_DIR`, `EVAL_IOU` |
| 4. Run annotation | on the first run with the default settings, downloads the 5 public sample images into `IMAGE_DIR` if it is empty, runs YOLO → SAM, writes polygon JSON + CSV reports, updates the review queue, evaluates when `GT_DIR` is set, prints the summary |
| 5. Preview exported annotations | re-reads the **exported JSON** (skipping `review_queue/` and `evaluation/`) and draws the shapes over the images; prints the review-queue counts/items and evaluation metrics when present (`PREVIEW_COUNT` slider, default 3) |
| 6. Zip and download | builds `auto_annotate_work/<ZIP_NAME>.zip` with `annotations/` (JSON + CSV), `images/`, plus `review_queue/` when non-empty and `evaluation/` when present; calls `files.download(...)` in Colab (browser download); locally it just saves the zip |

Notebook settings that differ from v1:

- `SAM_MODEL = "sam2.1_t.pt"` (default) → polygons. Set it to `""` to disable
  SAM: `yolo26n.pt` then exports rectangles and `yolo26n-seg.pt` exports its
  own polygons. Other Ultralytics SAM weights: `sam2.1_s.pt`, `sam2.1_b.pt`,
  `sam2.1_l.pt`, `sam_b.pt`, `mobile_sam.pt`, or a custom path. `DEVICE`
  applies to both YOLO and SAM.
- `QUEUE_DIR = ""` → review queue at `OUTPUT_DIR/review_queue`; set a path to
  move it.
- `GT_DIR = ""` → no evaluation. Set it to a folder of LabelMe ground-truth
  JSONs to write `OUTPUT_DIR/evaluation/`.
- `EVAL_IOU = 0.5` → mask IoU threshold for matching a prediction to a
  ground-truth object (`0 < EVAL_IOU <= 1`).

Notes for using the notebook:

- **After changing a setting, re-run the Settings cell before running the
  cells below** (or use `Runtime ▸ Run all`). Colab form fields only update the
  Python variables when their own cell runs; the lines printed under the form
  show the values actually in effect.
- Settings paths are relative to the runtime's working directory (`/content`
  in Colab). Defaults: `auto_annotate_work/images` →
  `auto_annotate_work/annotations`. For Google Drive, after mounting use
  absolute paths such as `/content/drive/MyDrive/my_images` and
  `/content/drive/MyDrive/my_annotations`, and untick `FETCH_SAMPLES_IF_EMPTY`
  if you do not want the sample download.
- To review low-confidence images in the notebook environment:
  `labelme auto_annotate_work/annotations/review_queue/annotations` (locally),
  or mark one reviewed from Python:
  `from yolo_auto_annotate.review_queue import mark_reviewed; mark_reviewed(output_dir / "review_queue", "horse.jpg")`.
- `CLASSES` is a comma-separated list of **model** class names (`person, car`);
  blank keeps all. `CLASS_MAP` accepts inline `person: pedestrian, car: vehicle`
  or a path to a YAML/JSON mapping file.
- Re-running the Run cell skips images whose JSON already exists. Tick
  `OVERWRITE` to regenerate them. The review queue keeps `reviewed` state for
  skipped images, reopens regenerated low-confidence images as `pending`, and
  removes regenerated images that are no longer flagged.
- The zip rewrites `imagePath` **in the zipped JSON copies only** to
  `../images/<file>` so the extracted zip opens in LabelMe anywhere; the JSON
  files in `OUTPUT_DIR` are untouched. Queued JSONs already point at the
  queue's own `images/` copy.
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
| `--output DIR` | `outputs/annotations` (from shipped `config.yaml`) | Folder for LabelMe JSON files, reports, `review_queue/` and `evaluation/` |
| `--model WEIGHTS` | `yolo26n.pt` | YOLO weights name (downloaded on first use) or path to custom `.pt`. Task is detected from the weights: `detect` → boxes/rectangles, `segment` → polygons; other tasks (classify/pose/obb/…) are rejected |
| `--sam-model WEIGHTS` | `null` built-in; `sam2.1_t.pt` in shipped `config.yaml` | Segment Anything weights (`sam2.1_t.pt`, `sam_b.pt`, `mobile_sam.pt`, …). When set, every YOLO box prompts SAM and every shape is a polygon. Pass `--sam-model ""` to disable a `sam_model` from config |
| `--conf FLOAT` | `0.25` | Minimum YOLO detection confidence (0–1) |
| `--iou FLOAT` | `0.7` | NMS IoU threshold (0–1] |
| `--imgsz INT` | `640` | YOLO inference image size (≥ 32); SAM uses its own resolution |
| `--device DEVICE` | auto | `cpu`, `0`, `cuda:0`, `mps`, … (passed to YOLO and SAM) |
| `--classes NAMES` | all | Comma-separated **model** class names to keep (`person,car`); repeatable (`--classes person --classes car`); `--classes ""` keeps all. Applied before SAM |
| `--class-map FILE` | none | YAML/JSON file mapping model class names to LabelMe labels, e.g. `person: pedestrian` |
| `--simplify PIXELS` | `2.0` | Polygon simplification tolerance in pixels for SAM / segmentation polygons; `0` disables |
| `--low-conf FLOAT` | `0.5` | Objects below this confidence flag their image. Must be **strictly greater** than `--conf` |
| `--queue DIR` | `<output>/review_queue` | Folder of the persistent human review queue |
| `--gt-dir DIR` | none | Folder of LabelMe ground-truth JSONs mirroring the image folder. Enables evaluation; writes `<output>/evaluation/`. Must exist before the run starts |
| `--eval-iou FLOAT` | `0.5` | Mask IoU threshold for matching a prediction to a ground-truth object (`0 < FLOAT <= 1`) |
| `--mark-reviewed IMAGE` | | Mark `IMAGE` as reviewed in the review queue and exit without running inference. `IMAGE` is the relative path as shown in `queue.csv` (case-insensitive) or a **unique** basename. Queue is `--queue`, else `<output>/review_queue`. Exit `2` if unknown/ambiguous |
| `--report CSV` | `<output>/report.csv` | Per-image CSV path; the summary is written next to it as `<stem>_summary.csv` |
| `--overwrite` | off | Replace existing LabelMe JSON files |
| `--recursive` | off | Scan sub-folders too and mirror the folder layout under `output` (also for `gt_dir` lookup and queue/evaluation paths) |
| `--no-progress` | off | Disable the tqdm progress bar |
| `--version`, `-h` | | Version / help |

**Settings precedence:** CLI flags > explicit `--config FILE` > `./config.yaml`
(auto-loaded when present in the current directory) > built-in defaults.
Passing `--config` replaces the automatic `./config.yaml` lookup.

> Because the shipped `config.yaml` sets `sam_model: sam2.1_t.pt`, running from
> the project root uses YOLO + SAM by default. The built-in default (no config
> file at all) is YOLO only (`sam_model: null`) to keep v1 behaviour.

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Finished; no image failed (corrupt/skipped images do not count as failed) |
| `1` | Finished, but at least one image had status `failed` (e.g. SAM error on that image) |
| `2` | Configuration, model-loading, path or `--mark-reviewed` error (nothing started, or bad flags) |
| `130` | Interrupted with Ctrl+C — finished JSON files are kept; rerun the same command to resume |

### Examples

```bash
# default YOLO + SAM polygons (uses sam_model from config.yaml)
yolo-auto-annotate --images data/photos --output data/labels --sam-model sam2.1_t.pt

# YOLO + SAM with evaluation against groundtruth LabelMe files
yolo-auto-annotate --images data/photos --output data/labels \
  --sam-model sam2.1_t.pt --gt-dir data/gt --eval-iou 0.5

# YOLO only: rectangles (detection) or the model's own polygons (segmentation)
yolo-auto-annotate --images data/photos --output data/labels --sam-model ""
yolo-auto-annotate --images data/photos --output data/labels --model yolo26n-seg.pt --simplify 1.5

# only people and cars, renamed in LabelMe; review queue elsewhere
yolo-auto-annotate --config my_config.yaml --classes person,car --class-map classes.yaml \
  --queue data/review_queue

# mirror sub-folders, keep already-annotated images untouched (default)
yolo-auto-annotate --images data/raw --output data/labels --recursive

# regenerate everything in place
yolo-auto-annotate --images data/raw --output data/labels --overwrite

# after a human reviewed data/labels/review_queue/annotations/horse.json
yolo-auto-annotate --mark-reviewed horse.jpg --output data/labels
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
sam_model: sam2.1_t.pt           # null/"" = YOLO only
conf: 0.25
iou: 0.7
imgsz: 640
device: null                     # null/auto = Ultralytics default
classes: null                    # e.g. [person, car]; null = all
class_map: {}                    # {model class name: LabelMe label}
overwrite: false
simplify: 2.0
low_conf: 0.5
review_queue: null               # default: <output>/review_queue
gt_dir: null                     # LabelMe GT folder -> <output>/evaluation/
eval_iou: 0.5                    # mask IoU match threshold (0, 1]
```

- **`sam_model`** — when set, every YOLO box prompts SAM and all shapes are
  polygons. `null`, `""` or an empty CLI `--sam-model ""` disables SAM.
- **`classes`** filters on the model's source class names *before* SAM and
  *before* mapping.
- **`class_map`** renames classes *after* filtering. Unmapped classes keep
  their original names. `person: pedestrian` → shapes are labelled `pedestrian`.
- **`low_conf`** must be greater than `conf`; otherwise configuration fails
  with a clear error (no object could ever be flagged).
- **`review_queue`** — blank/`null` means `<output>/review_queue`. A CLI
  `--queue` overrides it.
- **`gt_dir`** — enable evaluation. Must be an existing folder; validated
  before any inference starts. Pass `--gt-dir ""` to disable a `gt_dir` set in
  config.
- **`eval_iou`** — must satisfy `0 < eval_iou <= 1`.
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

Default layout for a completed run (flat; `--recursive` mirrors input folders
under `output`):

```
<output>/
├── <stem>.json                    LabelMe annotations (polygons with SAM, else rectangles / seg polygons)
├── report.csv                     per-image report
├── report_summary.csv             long-format summary (run / class / review / eval sections)
├── review_queue/                  persistent human review queue (always created, even when empty)
│   ├── queue.csv
│   ├── queue.json
│   ├── images/<rel image>         copies of flagged images
│   └── annotations/<rel>.json     copies with imagePath rewritten to ../images/...
└── evaluation/                    only when gt_dir / --gt-dir is set
    ├── metrics.json
    ├── per_image.csv
    ├── per_class.csv
    └── failed_cases.csv
```

### LabelMe JSON (one per image)

If two images in the same output folder would map to the same JSON (for
example `a.jpg` and `a.png` side by side), the run fails **before** processing
any image with a message telling you to rename them or use `--recursive`.

```json
{
  "version": "5.8.1",
  "flags": {},
  "shapes": [
    {
      "label": "bus",
      "points": [[3.2, 231.0], [798.4, 745.1], [802.0, 750.6], [12.5, 755.0]],
      "group_id": null,
      "description": "",
      "shape_type": "polygon",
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
- **YOLO + SAM** (or a segmentation model) produces `shape_type: "polygon"`
  with ≥ 3 vertices, clipped to the image, simplified with the
  Ramer–Douglas–Peucker algorithm on the closed ring (`--simplify` pixels; `0`
  keeps the raw mask contour). Polygons that collapse to fewer than 3 vertices
  are dropped rather than written as invalid shapes, and their confidence is
  not counted in the report.
- **Detection models without SAM** produce `shape_type: "rectangle"` with two
  opposite corners in pixel coordinates (x1 < x2, y1 < y2), clipped to the
  image.
- Coordinates are pixels in the **EXIF-rotated** image, and `imageWidth` /
  `imageHeight` are the rotated dimensions — the same frame LabelMe displays.
- `imagePath` is relative to the JSON file's own folder using `/` separators,
  so LabelMe finds the image after moving the whole tree. If image and JSON are
  on different drives (Windows), an absolute POSIX path is used instead.
- `imageData` is always `null` (LabelMe loads the image from `imagePath`).
- Files are written atomically (temp file + rename), so an interrupted run
  never leaves a half-written JSON. Existing JSON is skipped unless
  `--overwrite`.

**How SAM refines a detection**

1. YOLO predicts boxes with labels and confidences; `classes` / `class_map`
   are applied first.
2. The boxes that survive filtering are sent to SAM in **one prompt call per
   image** (`source` = the same EXIF-rotated RGB image, `bboxes` = kept boxes,
   same `device`).
3. SAM returns one mask per prompt; its contour (`masks.xy`) replaces the box
   geometry of each detection, so the exported shape is a polygon while the
   label, confidence and box in `report.csv` stay YOLO's.
4. Any SAM error or a mask/prompt count mismatch marks only that image
   `failed` (logged, batch continues, exit code `1`). Images with no surviving
   boxes are never sent to SAM and get an empty JSON with `"shapes": []`.
5. `--simplify` is applied to SAM polygons exactly as to `*-seg` polygons.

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
  `images_needing_review`, `model_task`, `pipeline` (`yolo` or `yolo_sam`);
  `sam_model` when SAM was used; `review_queue_pending`, `review_queue_reviewed`,
  `review_queue_total` when the queue was updated.
- `class,<label>,<count>`: total exported objects per (mapped) label, highest
  count first.
- `review,<rank>. <image>,mean_conf=…; min_conf=…; low_conf_objects=…; objects=…`:
  images to inspect first, sorted by **lowest mean confidence**, then lowest
  min confidence, then name.
- `eval,*` (only when evaluated): `precision`, `recall`, `f1`, `mask_iou`,
  `mask_iou_over_gt`, `tp`, `fp`, `fn`, `gt_objects`, `pred_objects`,
  `failed_cases`, `iou_threshold`. Ratios are 4-decimal strings or `n/a` when
  undefined; counts are integers.

### Human review queue

Low-confidence images are **copied** into the queue folder (default
`<output>/review_queue`, override with `--queue` / `review_queue:` /
`queue_dir=` in `build_review_zip`):

```
<queue>/
├── queue.csv                  one row per queued image, in rank order
├── queue.json                 manifest: counts + items
├── images/<rel image>         copy of the source image (same sub-folder layout)
└── annotations/<rel>.json     copy of the output JSON with imagePath rewritten to
                               ../images/<rel image> (source JSON on disk is untouched)
```

Open the queue directly in LabelMe: `labelme <queue>/annotations` — the JSONs
reference the queue's own `images/` copies, so the queue is self-contained (a
copy of it works elsewhere).

**`queue.csv` columns:** `rank, status, image, reason, num_objects,
low_conf_objects, mean_confidence, min_confidence, objects, queued_image,
queued_json, source_json`.

**`queue.json`:** `version` (1), `updated` (UTC timestamp), `counts`
(`pending`, `reviewed`, `total`), and `items` with `rank, status, image,
reason, num_objects, low_conf_objects, mean_confidence, min_confidence,
objects, queued_image, queued_json, source_json`. `reason` lists
`low_conf_objects=k/n` and/or `mean_confidence_below_low_conf`.

**Ordering:** pending items first, sorted by mean confidence (lowest first),
then min confidence, then image name; reviewed items follow sorted by image.
`rank` is 1..N over that order.

**Status lifecycle (persistent across runs):**

| What happened to the image in this run | Queue effect |
|---|---|
| skipped as existing (resume) | entry untouched — keeps `pending` / `reviewed` |
| processed and still low-confidence | (re)inserted as `pending`; a previously `reviewed` entry is reopened because the JSON was regenerated |
| processed and no longer low-confidence | removed from the queue; its queued image/JSON copies are deleted |
| not part of this run (different `images` folder) | untouched |
| image failed or corrupt | not added and existing entry untouched |

The queue folder (with `queue.json` / `queue.csv`, counts `0`) is always
created, even when nothing is flagged. Stale files under `images/` and
`annotations/` are removed after each run so the folder only holds current
queue entries.

**Marking an entry reviewed**

```bash
# exact relative path (case-insensitive) or unique basename; see queue.csv
yolo-auto-annotate --mark-reviewed horse.jpg --output outputs/annotations
yolo-auto-annotate --mark-reviewed sub/horse.jpg --queue outputs/annotations/review_queue
```

- No inference is run. Prints `[reviewed] <IMAGE> -> <queue>` and exits `0`.
- Unknown or ambiguous name (two queued images share that basename) →
  `error: ...`, exit `2`.
- Python API: `mark_reviewed(queue_dir, image, reviewed=True) -> bool`
  (`reviewed=False` moves it back to `pending`); `load_queue(queue_dir)` lists
  items.

### Evaluation against ground truth

Set `gt_dir` / `--gt-dir DIR` to enable evaluation. The folder must exist
before processing starts (otherwise the run aborts with exit code `2`), and it
mirrors the **image** folder layout using LabelMe JSON files:

```
images/a.jpg        → <gt_dir>/a.json
images/sub/b.png    → <gt_dir>/sub/b.json     (with --recursive)
```

- Supported GT / prediction shapes: `rectangle` (2 points; corner order is
  normalised) and `polygon` (≥ 3 points). Other shape types (circle, line,
  point, …) and invalid shapes (missing label, invalid points) are ignored and
  reported as `unsupported_shape` failed cases; the remaining shapes are still
  evaluated.
- Shapes are rasterized to boolean **masks at the image size** stored in the
  JSON (`imageWidth` × `imageHeight`, PIL polygon fill); rectangles and
  polygons are compared mask-to-mask.
- GT and predictions with different `imageWidth`/`imageHeight` are not
  evaluated (`size_mismatch` failed case; excluded from the denominators).
- **Matching:** per image, per label, one-to-one greedy matching: candidate
  pairs of the same label with mask `IoU >= eval_iou` are accepted from highest
  IoU down, each prediction and each GT object used at most once. Unmatched
  predictions are false positives, unmatched GT objects are false negatives.
  A perfect overlap with a differently-labelled object is reported as a
  "possible class mismatch" hint in the failed-case detail.
- **IoU** = `|pred ∩ gt| / |pred ∪ gt|` over pixels; two empty masks score `0`.

**Metrics** (overall and per label; ratios are `null` in JSON, blank in CSV,
`n/a` in the summary when the denominator is 0):

| Metric | Definition |
|---|---|
| `precision` | `TP / (TP + FP)` |
| `recall` | `TP / (TP + FN)` |
| `f1` | harmonic mean of precision and recall |
| `mask_iou` | mean IoU over **matched pairs** (`IoU sum / TP`); blank if nothing matched |
| `mask_iou_over_gt` | `IoU sum / (TP + FN)` — all GT objects in the denominator, so misses count as 0 |

**What is counted** — images of the run enter the denominators only when
evaluated:

- Image with GT file → evaluated; its GT/pred objects count toward TP/FP/FN.
- Image without a GT file → `no_gt` (not evaluated, excluded from metrics).
- GT file exists but the prediction JSON is missing → `missing_prediction`:
  every GT object counts as FN (recall 0, precision blank), failed case
  `missing_prediction`.
- Image failed or corrupt in the run → recorded once as the failed case
  `run_failed` / `corrupt_image`, excluded from precision/recall/IoU
  denominators (not double-counted as a missing prediction).
- Unreadable / malformed GT or prediction JSON → `gt_error` / `pred_error`
  failed case; the image is excluded from the metrics.
- Size mismatch → `size_mismatch` failed case; excluded from the metrics.
- GT JSON files under `gt_dir` that don't match any discovered image are only
  counted in `images.gt_without_image` (not failed cases).

**Outputs** in `<output>/evaluation/`, all written atomically:

`metrics.json` (illustrative example; real values are unrounded floats):

```json
{
  "version": 1,
  "iou_threshold": 0.5,
  "images": {
    "total": 5, "with_predictions": 5, "evaluated": 4, "without_gt": 1,
    "missing_predictions": 0, "errors": 0, "gt_without_image": 0
  },
  "overall": {
    "gt_objects": 21, "pred_objects": 20, "tp": 18, "fp": 2, "fn": 3,
    "precision": 0.9, "recall": 0.8571428571428571, "f1": 0.8780487804878049,
    "mask_iou": 0.91, "mask_iou_over_gt": 0.78, "failed_cases": 5
  },
  "per_class": {
    "person": { "gt_objects": 6, "pred_objects": 6, "tp": 5, "fp": 1, "fn": 1,
                "precision": 0.8333, "recall": 0.8333, "f1": 0.8333,
                "mask_iou": 0.9, "mask_iou_over_gt": 0.75 }
  },
  "failed_cases": { "total": 5, "counts": { "false_negative": 3, "false_positive": 2 } }
}
```

`per_image.csv` — `image, status, gt_objects, pred_objects, tp, fp, fn,
precision, recall, mask_iou, note`. `status` is `evaluated`, `no_gt`,
`missing_prediction`, `run_failed`, `corrupt_image`, `gt_error`, `pred_error`
or `size_mismatch`; non-evaluated rows leave the numbers blank and explain
why in `note`.

`per_class.csv` — `label, gt_objects, pred_objects, tp, fp, fn, precision,
recall, f1, mask_iou, mask_iou_over_gt` — one row per label that appears in any
GT or prediction document (sorted by label).

`failed_cases.csv` — `image, kind, label, best_iou, related_label, detail,
json_path`:

| `kind` | Meaning |
|---|---|
| `false_positive` | Unmatched prediction; `best_iou` is the best same-class IoU, `related_label` the best-overlapping GT label |
| `false_negative` | Unmatched GT object; `best_iou` is the best same-class IoU, `related_label` the best-overlapping prediction label |
| `missing_prediction` | GT exists, prediction JSON missing (all its GT objects are counted as FN) |
| `run_failed` | The image itself failed during inference (`detail` = error) |
| `corrupt_image` | The image could not be decoded (`detail` = error) |
| `size_mismatch` | GT and prediction JSON image sizes differ |
| `gt_error` / `pred_error` | Unreadable / malformed LabelMe JSON |
| `unsupported_shape` | Ignored shape(s) with unsupported type or invalid points |

The console echoes up to 5 failed cases as `[eval] <image>: <kind> [<label>] -
<detail>` and points to `failed_cases.csv` when there are more. `failed_cases.csv`
always contains every failed case.

---

## Behaviour details

- **Supported images:** `.jpg .jpeg .png .bmp .tif .tiff .webp`. Hidden files
  and hidden folders are ignored. Files are discovered sorted by path.
- **Resume after interruption:** already-written JSON files are skipped
  (`[skip] ... already exists`) and reported as `skipped_existing`. Rerunning
  the identical command continues where it stopped. Use `--overwrite` to
  regenerate them. Skipped files are still included in evaluation and keep
  their review-queue status.
- **Corrupt images** (unreadable, truncated, not actually an image, …): status
  `skipped_corrupt`, printed as `[corrupt] <image>: <reason>`, run continues and
  exits `0` if nothing else failed.
- **Per-image failures** (inference, SAM, or write error): status `failed`,
  printed as `[failed] <image>: <reason>`, other images continue, exit code
  `1`. An existing JSON for that image is not touched/created.
- **Model loading:** YOLO is loaded once per run, SAM once per run (only when
  `sam_model` is set). An unsupported task, missing weights or a non-segment
  SAM checkpoint stops the run immediately with exit code `2` before any image
  is processed.
- **No images found:** prints a warning, writes empty reports, exits `0`; the
  review queue folder is still created/updated and evaluation reports are
  written if `gt_dir` was set (with zero images evaluated).
- **Queue and evaluation folders inside `output`:** never scanned as images or
  annotations; the review zip and notebook preview exclude them explicitly.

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
    sam_model="sam2.1_t.pt",             # None -> YOLO only
    conf=0.25,
    low_conf=0.5,
    classes=("person", "bus"),           # applied before SAM
    class_map={"person": "pedestrian"},
    simplify=2.0,
    review_queue=None,                   # default: <output>/review_queue
    gt_dir="path/to/ground_truth",       # None -> no evaluation
    eval_iou=0.5,
    overwrite=False,
)
run = run_annotation(settings, progress=True)
print(format_summary(run))
print(run.pipeline, run.review_queue_pending, run.review_queue_reviewed)
if run.evaluation is not None:
    print(run.evaluation.metrics["overall"])
```

`run_annotation(..., model=..., sam_model=...)` also accepts pre-built model
objects for tests/advanced use.

Helpers:

```python
from yolo_auto_annotate.samples import fetch_sample_images       # download the 5 public samples
from yolo_auto_annotate.bundle import build_review_zip          # annotations/ + images/ (+ queue/eval) zip
from yolo_auto_annotate.config import parse_class_map_spec      # "person: pedestrian, ..." or a file path
from yolo_auto_annotate.review_queue import load_queue, mark_reviewed, update_review_queue
from yolo_auto_annotate.evaluate import evaluate_predictions

fetch_sample_images("auto_annotate_work/images")
build_review_zip(
    "auto_annotate_work/annotations", "auto_annotate_work/images",
    "auto_annotate_work/labelme_annotations.zip",
    queue_dir="auto_annotate_work/annotations/review_queue",   # default; or a custom --queue dir
)
mark_reviewed("outputs/annotations/review_queue", "horse.jpg")   # True if an unambiguous entry matched
items = load_queue("outputs/annotations/review_queue")
```

### Review zip layout

`build_review_zip(output_dir, image_dir, zip_path, include_images=True,
queue_dir=None)` creates:

```
annotations/   LabelMe JSON (imagePath rewritten to ../images/... in the zip copies) + CSV reports
images/        input images referenced by those JSON files
review_queue/  only when the queue has items: queue.csv, queue.json, images/, annotations/
evaluation/    only when <output>/evaluation exists: metrics.json + CSV reports
```

The queue folder (default `<output>/review_queue`, or the custom `queue_dir`)
and `<output>/evaluation` are excluded from the `annotations/` scan even when
they live inside `output_dir`. `review_queue/` is omitted when the queue has
no items; `evaluation/` is omitted when no evaluation was run. The zip is
written atomically.

---

## Project layout

```
yolo-auto-annotate/
├── config.yaml                   # documented default settings (v2: sam_model: sam2.1_t.pt)
├── LICENSE                       # MIT
├── pyproject.toml                # packaging, console script, pytest config
├── requirements.txt
├── docs/
│   └── images/                   # README screenshots (real run, LabelMe, Colab, CLI)
├── notebooks/
│   └── auto_annotate.ipynb       # generated, self-contained Colab/Jupyter notebook
├── scripts/
│   └── build_notebook.py         # regenerates the notebook from src/
├── src/yolo_auto_annotate/
│   ├── labelme.py                # LabelMe format, rectangles, polygons + RDP, atomic JSON write
│   ├── images.py                 # discovery, EXIF-rotated decoding, ImageLoadError
│   ├── config.py                 # Settings validation, YAML config, class map loading
│   ├── inference.py              # Ultralytics wrapper: YOLO + SAM loading/prediction, filter/rename
│   ├── pipeline.py               # run_annotation: plan, YOLO, SAM refinement, export, queue, evaluation
│   ├── review_queue.py           # persistent low-confidence human review queue + mark_reviewed
│   ├── evaluate.py               # GT mask IoU matching, precision/recall/F1, failed cases
│   ├── report.py                 # CSV reports, summary text, review ordering
│   ├── samples.py                # download the 5 public sample images
│   ├── bundle.py                 # self-contained review zip (rewrites imagePath in zip copies)
│   ├── cli.py / __main__.py      # argparse CLI
├── samples/
│   ├── README.md                 # image sources
│   └── images/                   # 5 public sample photos
├── tests/
│   ├── test_*.py                 # unit tests (fast, no network, fake YOLO + fake SAM)
│   └── integration/test_real_models.py   # real weights (marked integration)
```

---

## Testing

```bash
# unit tests: no network, no real weights (fake YOLO + SAM in tests/fakes.py)
python -m pytest

# notebook tests only (layout, form params, compile, bundled source freshness, standalone import)
python -m pytest tests/test_notebook.py

# real-weight integration tests (v1 YOLO + v2 YOLO+SAM; takes several minutes on CPU,
# downloads yolo26n.pt / yolo26n-seg.pt / sam2.1_t.pt if missing)
python -m pytest -o addopts="" -m integration tests/integration
```

`pytest` excludes `integration` by default (see `addopts` in `pyproject.toml`),
so the plain run stays fast and offline.

### What has been run and verified (v2, 0.2.0)

- **Unit tests:** **306 passed** (`python -m pytest -q`; offline, fake YOLO +
  fake SAM from `tests/fakes.py`). New v2 test files/modules cover evaluation
  (`tests/test_evaluate.py`, 11 tests: rasterization/IoU, greedy same-label
  matching, precision/recall/F1/mask IoU, thresholds, missing predictions, no-GT
  images, size mismatch, unreadable GT/pred JSON, unsupported shapes, run
  failures excluded from denominators, validation, atomic outputs), the review
  queue (`tests/test_review_queue.py`, 6 tests: manifest/CSV/rewritten JSON,
  ranking, persistence of `reviewed`, reopen/clear, path/basename matching,
  corrupt manifests), plus expanded tests for config, inference/SAM wrapper,
  pipeline, CLI, reports, bundle and notebook.
- **Integration tests (real weights):** **8 passed** in 202 s
  (`pytest -o addopts="" -m integration tests/integration`): the 7 v1 YOLO
  tests still pass, and the new
  `test_yolo_sam_pipeline_review_queue_and_evaluation` ran `yolo26n.pt` +
  `sam2.1_t.pt` on `bus.jpg` (CPU): all exported shapes were simplified SAM
  polygons in bounds, the low-confidence image was queued with its rewritten
  annotation copy, and a second run that skipped the existing JSON and reused
  it as ground truth reported precision = recall = F1 = mask IoU = 1.0 with
  0 false positives, 0 false negatives and 0 failed cases.
- **Local CLI, real default v2 run:** `python -X utf8 -m yolo_auto_annotate
  --images samples/images --output outputs/local_v2_sam --no-progress` (uses
  the shipped `config.yaml`: `yolo26n.pt` + `sam2.1_t.pt`) → exit 0, 5/5
  processed, 19 polygon shapes (all `shape_type: "polygon"`, 1320 vertices in
  total, all in bounds), 2 images queued (`horses.jpg`, `dog.jpg`) with copies
  and functioning `imagePath`, `report_summary.csv` `pipeline: yolo_sam` /
  `sam_model: sam2.1_t.pt` / queue counts. On CPU this took roughly 8 minutes.
- **LabelMe compatibility (v2 polygons):** the official `labelme` package
  (6.3.1) loaded all 7 generated v2 JSON files (5 annotations + 2 queued
  copies): every shape a polygon with labels, every referenced image resolved.
  The LabelMe **desktop app (5.4.1)** was also opened on
  `outputs/local_v2_sam/bus.json` (screenshot above): it displayed the 1 `bus`
  + 4 `person` polygons with their vertices, the Label List and the Polygon
  Labels list.
- **Notebook executed locally** with `nbconvert --execute` (0 error outputs):
  a copy of the generated notebook with `SAM_MODEL=""` and `GT_DIR` pointing at
  a subset of the SAM run's outputs (to exercise the evaluation path without a
  second CPU SAM run) ran every cell: bundled package import, settings, YOLO
  run (19 shapes), review queue (2 pending), evaluation vs 2 GT files
  (precision/recall 0.6667, 6 failed cases), preview with queue + evaluation
  summaries, and a zip containing `annotations/`, `images/`, `review_queue/`
  (6 files) and `evaluation/` (4 files).
- **Notebook executed in Google Colab (v2, default settings), T4 GPU:** the
  generated notebook was uploaded to Colab and run top to bottom with
  **Runtime ▸ Run all** and the untouched defaults (`SAM_MODEL="sam2.1_t.pt"`,
  `DEVICE=""`). Outputs: install cell downloaded `ultralytics>=8.4.0` and
  imported the bundled `yolo_auto_annotate 0.2.0` (`Running in Colab: True`);
  Drive mounted (`DRIVE_MOUNTED = True`, after the user granted Drive access);
  the annotation cell downloaded `yolo26n.pt` and `sam2.1_t.pt` and finished
  the 5 samples in **14.4 s** — 5 processed, 19 polygon objects, 2 queued
  (`horses.jpg`, `dog.jpg`), `Pipeline : YOLO + SAM (sam2.1_t.pt)`; the
  preview cell showed 3 annotated images (bus, dog, eagle) and printed the
  queue summary (2 pending) and `Evaluation: no metrics.json`; the zip cell
  wrote a 898.0 KB zip (`annotations/` 7 files, `images/` 5 files,
  `review_queue/` 6 files, no `evaluation/`), and the browser download of that
  zip was checked locally: 18 entries, valid JPEGs, all 7 JSONs are polygons
  in bounds with `imagePath` rewritten to `../images/...`, `queue.json`
  counts `{pending: 2, reviewed: 0, total: 2}`, and LabelMe 6.3.1 loaded all 7.
  The saved Drive notebook reopened with every cell output and preview image
  intact.
- **Not manually inspected:** the remaining generated JSONs (`dog.json`,
  `eagle.json`, `horses.json`, `zidane.json`, the queue copies and the extracted
  zip copy) were loaded with the official LabelMe package but were not each
  opened by hand in the desktop app; only `bus.json` was visually checked
  there. The generated `colab-run.png` / `colab-preview.png` screenshots come
  from the executed Drive notebook (before the notebook was copied into the
  public repo); the CLI card comes from the real local CPU run.

---

## Notes and limitations

- **Weights availability:** Ultralytics downloads official weights on first
  use, so the first run of a given model needs internet access (or
  pre-download the `.pt` and pass its path). Custom YOLO and SAM `.pt` files
  work the same way.
- **SAM speed:** on CPU SAM takes roughly a minute per image in our tests; a
  Colab T4 GPU ran the 5 samples in 14.4 s. Use a GPU runtime/machine for real
  folders. YOLO-only runs (`--sam-model ""`) are much faster.
- **SAM quality:** SAM masks follow the prompt boxes from YOLO — a wrong or
  loose box gives a wrong/loose polygon. Detections without a usable clipped
  box are skipped; labels and confidences are never produced or changed by SAM.
- **Unsupported YOLO tasks:** classification, pose, OBB and tracking models
  are rejected with a clear message (only `detect` and `segment` are exported).
- **Segmentation output quality:** masks depend on the model; `--simplify`
  (default 2 px) trades polygon detail for easier editing. Use `--simplify 0`
  for raw contours.
- **Detection boxes without SAM are not simplified or fitted** — exactly the
  model's box, clipped to the image.
- **`low_conf` invariant:** `low_conf` must be above `conf`; if you raise
  `--conf` above 0.5 also raise `--low-conf`.
- **Empty images** (no detections above `conf`) still get a valid JSON with
  `"shapes": []` and are reported with 0 objects; they are not flagged for
  review or queued.
- **Reports are rewritten every run** even when all JSON files are skipped;
  per-image counts reflect that run only (e.g. a resume run shows
  `processed: 0`, `skipped_existing: N`). Evaluation and the review queue still
  cover skipped images (evaluation uses their existing JSON).
- **Interrupted runs and the queue:** on Ctrl+C the finished JSON files are
  kept, but the review queue is only updated at the end of a run. Images that
  were already written before the interrupt are skipped on the next run, so
  they do not enter the queue from that resume; rerun with `--overwrite` (or
  annotate them in a fresh output folder) if you need them queued. The same
  applies to images annotated by an older version before the queue existed.
- **Evaluation caveats:** rectangles and polygons are compared as rasterized
  masks (not exact coordinates); only same-label matches count; matching is
  greedy per image; shapes with unsupported types are ignored with an
  `unsupported_shape` failed-case row. Evaluation uses the existing JSON of
  skipped images, so a stale/mismatched JSON will show up as a size mismatch or
  in the metrics.
- **Review queue is keyed by the image's relative path** under `images`.
  Changing `images` or `--recursive` changes the keys; old entries stay until
  replaced/cleared for the same key.
- **Windows / Linux / macOS:** developed and tested on Windows with Python
  3.11; paths are handled with `pathlib` and JSON always uses `/` in
  `imagePath`, so Linux and macOS are expected to work but are not covered by
  the test runs yet.

---

## FAQ

### What does yolo-auto-annotate do?
yolo-auto-annotate turns a folder of images into LabelMe-ready pre-annotations. Ultralytics YOLO detects objects, Segment Anything (SAM) turns each kept detection box into a polygon mask, and the result is written as LabelMe JSON (v5.8.1) together with CSV reports, a human review queue for low-confidence images, and optional precision / recall / mask IoU evaluation against ground truth. It runs from the CLI, from Python, or as a self-contained Google Colab notebook.

### Is it free and open source?
Yes. The project is released under the [MIT License](LICENSE). The model weights it uses are downloaded separately from their upstream projects and keep their own licenses — Ultralytics YOLO is AGPL-3.0 (commercial licenses are available from Ultralytics) and SAM 2 is Apache-2.0. Review those licenses before commercial use.

### Do I need a GPU to run it?
No, but a GPU helps a lot when SAM is enabled. SAM runs at 1024 px and took roughly a minute per image on CPU in our tests; a free Google Colab **T4 GPU** annotated the 5 sample images in 14.4 s. On CPU-only machines, use YOLO without SAM (`--sam-model ""`) for a much faster run. On a local NVIDIA GPU pass `--device 0` (or `cuda:0`); on Apple Silicon pass `--device mps`.

### Can I use YOLO without SAM?
Yes. Set `--sam-model ""` (or `sam_model: null` in `config.yaml`, or `SAM_MODEL = ""` in the notebook). Detection models such as `yolo26n.pt` then export LabelMe rectangles, and instance-segmentation models such as `yolo26n-seg.pt` export their own polygons. Everything else — review queue, reports, evaluation — works the same way.

### Which models are supported?
- YOLO **detect** weights (`yolo26n.pt`, `yolo26s.pt`, custom `best.pt`, …) — rectangles, or polygon masks when refined by SAM.
- YOLO **segment** weights (`yolo26n-seg.pt`, …) — polygons, optionally refined by SAM.
- **SAM** weights via Ultralytics (`sam2.1_t.pt` shipped default, `sam2.1_s.pt`, `sam2.1_b.pt`, `sam2.1_l.pt`, `sam_b.pt`, `mobile_sam.pt`, or a custom path).

Classification, pose, OBB and tracking models are rejected with a clear error. Weights are downloaded on first use, or pass a local `.pt` path.

### Which LabelMe format is exported?
LabelMe JSON **version 5.8.1** with `rectangle` (2 points) or `polygon` (3+ points) shapes, keys in LabelMe's own order, `imageData: null`, pixel coordinates in the EXIF-rotated image, and `imagePath` relative to the JSON file. Generated files were loaded with the official `labelme` 6.3.1 package and opened in the LabelMe desktop app.

### How does the human review queue work?
An image is queued when any exported object has confidence below `low_conf` **or** its mean confidence is below `low_conf`. Queued images are copied with their LabelMe JSON into `<output>/review_queue/` (or `--queue DIR`): `queue.csv`, `queue.json`, `images/` and `annotations/`. JSON copies point at the queue's own `images/` folder, so `labelme <queue>/annotations` works on its own. Pending entries are ranked by lowest mean confidence; `--mark-reviewed <image>` (or `mark_reviewed()` in Python) records sign-off, and regenerating an image that is still low-confidence reopens it as `pending`.

### How do I evaluate accuracy against my own annotations?
Put LabelMe JSON ground-truth files in a folder that mirrors the image folder layout (`images/sub/a.jpg` → `<gt_dir>/sub/a.json`) and pass `--gt-dir path/to/gt` (or set `GT_DIR` in the notebook). The run writes `<output>/evaluation/` with `metrics.json`, `per_image.csv`, `per_class.csv` and `failed_cases.csv`: **precision, recall, F1, mask IoU** over matched pairs, **mask IoU over all GT**, and every false positive, false negative, missing prediction, corrupt/failed image, size mismatch and unsupported shape. Matching is one-to-one, same-label, greedy by mask IoU ≥ `--eval-iou` (default 0.5).

### Does it upload my images anywhere?
No. Inference, export, queue and evaluation all run locally on your machine (or inside your own Colab runtime). The only network access is downloading model weights and the 5 public sample images on first use. Nothing is sent to us or any annotation service.

### Will it overwrite my existing annotations?
No. Existing LabelMe JSON files are skipped unless you pass `--overwrite`, which also makes rerunning the same command a safe resume after Ctrl+C. Corrupt images are skipped and logged, and a per-image failure does not stop the batch. Note that `report.csv` / `report_summary.csv` describe the current run and are rewritten each time.

### Can I run it in Google Colab without installing anything locally?
Yes. The notebook is self-contained (the package source is bundled inside the `.ipynb`). Click the **Open in Colab** badge above, pick **Runtime ▸ Change runtime type ▸ T4 GPU**, and use **Runtime ▸ Run all**; default settings annotate the 5 bundled samples, preview the exported JSON, and build a downloadable zip. This exact flow was verified on a T4 GPU: 5 images in 14.4 s, 19 polygons, 2 images queued.

### Can I filter classes or rename labels for LabelMe?
Yes. `--classes person,car` keeps only those model class names; `--class-map classes.yaml` (or inline `person: pedestrian, car: vehicle`) renames labels in the exported JSON. Filtering happens before SAM, so removed boxes never prompt SAM. In the notebook use the `CLASSES` and `CLASS_MAP` form fields.

### How do I open the results in LabelMe?
```bash
pip install labelme
labelme outputs/annotations                              # all annotations
labelme outputs/annotations/review_queue/annotations     # queued images only
```
The review zip adds `annotations/` and `images/` at matching relative paths and rewrites `imagePath` to `../images/<file>` **in the zip copies only**, so it opens in LabelMe after extraction anywhere. The JSON files in your output folder are untouched.

### Which Python versions and operating systems are supported?
Python **3.10+**. Development and all test runs happened on Windows with Python 3.11. The code uses `pathlib` and writes `/` in `imagePath`, so Linux and macOS are expected to work but were not covered by the test runs yet.

### How do I regenerate the notebook after changing the source?
The notebook embeds a deterministic zip of `src/yolo_auto_annotate/*.py`. After editing the package run `python scripts/build_notebook.py`, then `python -m pytest tests/test_notebook.py` (it fails if the notebook is stale).

---

## Contributing

Issues and pull requests are welcome in the [GitHub repository](https://github.com/Sidtyagi001/yolo-auto-annotate).

1. Fork the repo and create a feature branch.
2. Install in editable mode: `pip install -r requirements.txt` and `pip install -e .`.
3. Add or update tests under `tests/` (unit tests use fake YOLO/SAM models and need no network).
4. Run `python -m pytest` and, if you changed the package source, `python scripts/build_notebook.py`.
5. Open a pull request describing what changed and how you tested it. Please never attach private images or datasets.

---

## License

Released under the [MIT License](LICENSE) © 2026 Siddharth Tyagi and yolo-auto-annotate contributors.

The models this tool downloads remain under their own licenses: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) is AGPL-3.0 (commercial licenses are available from Ultralytics), and [SAM 2](https://github.com/facebookresearch/sam2) is Apache-2.0. The five sample photos are from the public Ultralytics and Darknet repositories (see [`samples/README.md`](samples/README.md)).

---

## Acknowledgements

- [LabelMe](https://github.com/wkentaro/labelme) by Kentaro Wada — the annotation format and desktop review tool this project targets.
- [Ultralytics](https://github.com/ultralytics/ultralytics) — YOLO models and the `ultralytics` package (YOLO + SAM inference).
- [Segment Anything 2](https://github.com/facebookresearch/sam2) (Meta AI) — promptable segmentation models used via Ultralytics.
- [Google Colab](https://colab.research.google.com/) — free T4 GPU runtime used to verify the notebook.
