"""Tests for the generated notebook: structure, freshness, and bundled source."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "auto_annotate.ipynb"
SRC_DIR = PROJECT_ROOT / "src" / "yolo_auto_annotate"


def _load_builder():
    spec = importlib.util.spec_from_file_location(
        "build_notebook", PROJECT_ROOT / "scripts" / "build_notebook.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _source(cell: dict) -> str:
    return "".join(cell["source"])


def _payload_b64(notebook: dict) -> str:
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            match = re.search(r'_PACKAGE_ZIP_B64 = """\n(.*?)\n"""', _source(cell), re.DOTALL)
            if match:
                return match.group(1)
    raise AssertionError("no bundled payload cell found")


def test_notebook_is_valid_json_and_up_to_date_with_source():
    builder = _load_builder()
    assert NOTEBOOK_PATH.is_file()
    raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert raw == builder.render_notebook(), (
        "notebooks/auto_annotate.ipynb is stale: run `python scripts/build_notebook.py`"
    )
    notebook = json.loads(raw)
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"


def test_notebook_cell_layout():
    notebook = _load_notebook()
    kinds = [cell["cell_type"] for cell in notebook["cells"]]
    assert kinds == ["markdown", "code", "code", "code", "markdown", "code", "code", "markdown", "code", "markdown", "code", "markdown"]

    code_sources = [_source(cell) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    titles = [next((line for line in src.splitlines() if line.startswith("#@title")), "") for src in code_sources]
    assert titles[0].startswith("#@title Bundled package source")
    for expected in (
        "1. Install dependencies",
        "2. Mount Google Drive",
        "3. Settings",
        "4. Run annotation",
        "5. Preview exported annotations",
        "6. Zip and download",
    ):
        assert any(expected in title for title in titles), f"missing cell: {expected}"


def test_all_code_cells_compile():
    notebook = _load_notebook()
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) == 7
    for index, cell in enumerate(code_cells):
        compile(_source(cell), f"<notebook cell {index}>", "exec")


def test_form_parameters_present():
    notebook = _load_notebook()
    code_sources = [_source(cell) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    settings_cell = next(src for src in code_sources if "#@title 3. Settings" in src)
    for name in (
        "IMAGE_DIR", "OUTPUT_DIR", "MODEL", "SAM_MODEL", "CONF", "IOU", "IMGSZ", "DEVICE",
        "CLASSES", "CLASS_MAP", "SIMPLIFY", "LOW_CONF", "OVERWRITE", "FETCH_SAMPLES_IF_EMPTY",
        "QUEUE_DIR", "GT_DIR", "EVAL_IOU",
    ):
        assert re.search(rf"^{name} = .*#@param", settings_cell, re.MULTILINE), name

    preview_cell = next(src for src in code_sources if "#@title 5. Preview" in src)
    assert re.search(r"^PREVIEW_COUNT = .*#@param", preview_cell, re.MULTILINE)
    zip_cell = next(src for src in code_sources if "#@title 6. Zip" in src)
    assert re.search(r"^ZIP_NAME = .*#@param", zip_cell, re.MULTILINE)
    assert re.search(r"^INCLUDE_IMAGES = .*#@param", zip_cell, re.MULTILINE)

    # Colab form cells require the #@title directive on the first line.
    for src in code_sources:
        assert src.startswith("#@title ")


def test_bundled_payload_matches_current_source_exactly():
    notebook = _load_notebook()
    payload = base64.b64decode(_payload_b64(notebook))
    expected = {f"yolo_auto_annotate/{p.name}": p.read_bytes() for p in sorted(SRC_DIR.glob("*.py"))}

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = sorted(archive.namelist())
        assert names == sorted(expected)
        for name in names:
            assert archive.read(name) == expected[name], f"bundled {name} is stale"


def test_bundled_package_imports_standalone(tmp_path: Path):
    notebook = _load_notebook()
    payload = base64.b64decode(_payload_b64(notebook))
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(tmp_path)

    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "import yolo_auto_annotate\n"
        "from yolo_auto_annotate.pipeline import run_annotation\n"
        "from yolo_auto_annotate.bundle import build_review_zip\n"
        "from yolo_auto_annotate.samples import SAMPLE_NAMES, fetch_sample_images\n"
        "from yolo_auto_annotate.config import Settings, parse_class_map_spec\n"
        "from yolo_auto_annotate.review_queue import mark_reviewed, update_review_queue\n"
        "from yolo_auto_annotate.evaluate import evaluate_predictions\n"
        "from yolo_auto_annotate.inference import load_sam, refine_with_sam\n"
        "from pathlib import Path\n"
        "assert Path(yolo_auto_annotate.__file__).resolve().is_relative_to(Path(sys.path[0]).resolve())\n"
        "print(yolo_auto_annotate.__version__, len(SAMPLE_NAMES))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, cwd=tmp_path, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().split()[-1] == "5"


def test_notebook_has_no_machine_specific_paths():
    raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
    for marker in ("C:\\\\Users", "C:/Users", "Tyagi", "AppData"):
        assert marker not in raw, f"machine-specific path leaked into notebook: {marker}"


def test_notebook_covers_required_features():
    notebook = _load_notebook()
    text = "\n".join(_source(cell) for cell in notebook["cells"])
    # install / drive / settings / run / preview / zip+download
    assert "pip\", \"install" in text or '"-m", "pip", "install"' in text
    assert 'drive.mount("/content/drive")' in text
    assert "run_annotation(settings" in text
    assert "plt.show()" in text and "shape_type" in text
    assert "files.download(str(zip_path))" in text
    assert "build_review_zip(" in text
    # v2: YOLO + SAM pipeline, human review queue, evaluation
    assert 'SAM_MODEL = "sam2.1_t.pt"' in text
    assert "sam_model=SAM_MODEL.strip() or None" in text
    assert "review_queue=queue_dir" in text
    assert "gt_dir=gt_dir" in text
    assert "eval_iou=float(EVAL_IOU)" in text
    assert "review_queue" in text and "queue.json" in text
    assert "metrics.json" in text and "failed_cases.csv" in text
    assert "mark_reviewed" in text
    # Preview and zip cells ignore the queue/evaluation folders when scanning annotations.
    assert "skip_dirs" in text
    assert "queue_dir=queue_dir" in text
