"""Tests for settings loading, coercion, and YAML config files."""

from __future__ import annotations

from pathlib import Path

import pytest

from yolo_auto_annotate.config import (
    DEFAULT_MODEL,
    ConfigError,
    Settings,
    load_class_map_file,
    load_config_file,
    load_settings,
    parse_class_map_spec,
)


# ---------------------------------------------------------------------------
# Settings defaults / coercion
# ---------------------------------------------------------------------------


def test_defaults_match_documented_values():
    s = Settings()
    assert s.images is None and s.output is None and s.report is None
    assert s.model == DEFAULT_MODEL == "yolo26n.pt"
    assert s.conf == 0.25
    assert s.iou == 0.7
    assert s.imgsz == 640
    assert s.device is None
    assert s.classes is None
    assert dict(s.class_map) == {}
    assert s.overwrite is False
    assert s.recursive is False
    assert s.simplify == 2.0
    assert s.low_conf == 0.5
    # v2 defaults keep the YOLO-only pipeline unless SAM is requested.
    assert s.sam_model is None
    assert s.review_queue is None
    assert s.gt_dir is None
    assert s.eval_iou == 0.5
    assert s.pipeline_name == "yolo"


def test_settings_coerces_paths_and_containers():
    s = Settings(
        images="imgs",
        output="out",
        report="rep/r.csv",
        classes="person, car,person",
        class_map={" person ": " pedestrian "},
        device=0,
        imgsz=800,
        conf=0,
        low_conf=1,
    )
    assert s.images == Path("imgs")
    assert s.output == Path("out")
    assert s.report == Path("rep/r.csv")
    assert s.classes == ("person", "car")
    assert dict(s.class_map) == {"person": "pedestrian"}
    assert s.device == "0"
    assert s.imgsz == 800
    assert s.conf == 0.0 and s.low_conf == 1.0


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("person,car", ("person", "car")),
        (["person,car", "dog", "person", " "], ("person", "car", "dog")),
        ("", None),
        ([], None),
        (["", "  "], None),
        (None, None),
    ],
)
def test_classes_coercion(value, expected):
    assert Settings(classes=value).classes == expected


@pytest.mark.parametrize("value", [None, "", "auto", " AUTO ", None])
def test_device_auto_becomes_none(value):
    assert Settings(device=value).device is None


def test_device_strings_pass_through():
    assert Settings(device="cpu").device == "cpu"
    assert Settings(device="cuda:0").device == "cuda:0"
    assert Settings(device=" 0 ").device == "0"


def test_model_is_stripped():
    assert Settings(model="  yolo11n.pt ").model == "yolo11n.pt"


def test_flags_must_be_real_booleans():
    with pytest.raises(ConfigError):
        Settings(overwrite="yes")  # YAML "yes"/"on" that was not quoted
    with pytest.raises(ConfigError):
        Settings(recursive=1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"images": 123},
        {"output": ["out"]},
        {"report": 5},
        {"model": ""},
        {"model": "   "},
        {"conf": -0.01},
        {"conf": 1.5},
        {"conf": float("nan")},
        {"conf": "0.25"},
        {"conf": True},
        {"iou": 0.0},
        {"iou": 1.01},
        {"imgsz": 31},
        {"imgsz": 640.0},
        {"imgsz": "640"},
        {"imgsz": True},
        {"simplify": -0.5},
        {"simplify": float("inf")},
        {"low_conf": -0.1},
        {"low_conf": 1.2},
        {"low_conf": 0.25, "conf": 0.25},   # must be strictly greater than conf
        {"low_conf": 0.4, "conf": 0.45},
        {"low_conf": 0.5, "conf": 0.6},
        {"classes": [1, 2]},
        {"classes": 5},
        {"class_map": ["person"]},
        {"class_map": {"person": ""}},
        {"class_map": {"person": 3}},
        {"class_map": {"": "x"}},
        {"class_map": {1: "x"}},
        {"device": []},
        {"device": True},
        {"sam_model": 5},
        {"sam_model": ["sam2.1_t.pt"]},
        {"review_queue": 5},
        {"gt_dir": ["gt"]},
        {"eval_iou": 0.0},
        {"eval_iou": -0.5},
        {"eval_iou": 1.01},
        {"eval_iou": float("nan")},
        {"eval_iou": "0.5"},
        {"eval_iou": True},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ConfigError):
        Settings(**kwargs)


def test_require_paths_and_report_resolution():
    with pytest.raises(ConfigError, match="image folder"):
        Settings(output="out").require_paths()
    with pytest.raises(ConfigError, match="output folder"):
        Settings(images="imgs").require_paths()

    s = Settings(images="imgs", output="out")
    assert s.require_paths() == (Path("imgs"), Path("out"))
    assert s.resolved_report_path() == Path("out") / "report.csv"
    assert Settings(images="i", output="o", report="r/custom.csv").resolved_report_path() == Path("r/custom.csv")


def test_v2_settings_coercion_and_queue_resolution():
    s = Settings(
        images="i",
        output="o",
        sam_model="  sam2.1_t.pt ",
        review_queue="custom_queue",
        gt_dir=" gt_labels ",
        eval_iou=0.75,
    )
    assert s.sam_model == "sam2.1_t.pt"
    assert s.pipeline_name == "yolo_sam"
    assert s.review_queue == Path("custom_queue")
    assert s.gt_dir == Path("gt_labels")
    assert s.eval_iou == 0.75
    assert s.resolved_review_queue_path() == Path("custom_queue")

    assert Settings(sam_model="   ").sam_model is None
    assert Settings(sam_model="").pipeline_name == "yolo"
    assert Settings(sam_model="sam_b.pt", eval_iou=1).eval_iou == 1.0
    assert Settings(images="i", output="o").resolved_review_queue_path() == Path("o") / "review_queue"
    # An explicit queue path does not need an output folder (used by --mark-reviewed).
    assert Settings(review_queue="only_queue").resolved_review_queue_path() == Path("only_queue")
    with pytest.raises(ConfigError, match="review queue"):
        Settings(sam_model="sam_b.pt").resolved_review_queue_path()


def test_v2_settings_in_yaml_config(tmp_path: Path):
    cfg = tmp_path / "v2.yaml"
    cfg.write_text(
        "images: imgs\n"
        "output: out\n"
        "model: yolo26n.pt\n"
        "sam_model: sam2.1_t.pt\n"
        "review_queue: queue_dir\n"
        "gt_dir: gt_labels\n"
        "eval_iou: 0.6\n",
        encoding="utf-8",
    )
    s = load_settings(cfg)
    assert s.sam_model == "sam2.1_t.pt" and s.pipeline_name == "yolo_sam"
    assert s.review_queue == Path("queue_dir")
    assert s.gt_dir == Path("gt_labels")
    assert s.eval_iou == 0.6

    # An empty / null CLI override disables SAM again.
    assert load_settings(cfg, overrides={"sam_model": ""}).sam_model is None
    assert load_settings(cfg, overrides={"sam_model": None}).sam_model == "sam2.1_t.pt"
    assert load_settings(cfg, overrides={"gt_dir": ""}).gt_dir is None


# ---------------------------------------------------------------------------
# Config files
# ---------------------------------------------------------------------------


def test_load_config_file_valid(tmp_path: Path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "images: data/imgs\n"
        "output: data/out\n"
        "model: yolo26n-seg.pt\n"
        "conf: 0.3\n"
        "iou: 0.6\n"
        "imgsz: 960\n"
        "device: cpu\n"
        "classes: [person, car]\n"
        "class_map: {person: pedestrian}\n"
        "overwrite: true\n"
        "recursive: true\n"
        "simplify: 1.5\n"
        "low_conf: 0.6\n"
        "report: reports/run.csv\n",
        encoding="utf-8",
    )
    s = load_settings(cfg)
    assert s.images == Path("data/imgs")
    assert s.output == Path("data/out")
    assert s.model == "yolo26n-seg.pt"
    assert s.conf == 0.3 and s.iou == 0.6 and s.imgsz == 960
    assert s.device == "cpu"
    assert s.classes == ("person", "car")
    assert dict(s.class_map) == {"person": "pedestrian"}
    assert s.overwrite is True and s.recursive is True
    assert s.simplify == 1.5 and s.low_conf == 0.6
    assert s.report == Path("reports/run.csv")


def test_load_config_file_empty_and_null(tmp_path: Path):
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert load_config_file(empty) == {}
    nulls = tmp_path / "nulls.yaml"
    nulls.write_text("images: null\nclasses: null\nclass_map: null\ndevice: null\n", encoding="utf-8")
    s = load_settings(nulls)
    assert s.images is None and s.classes is None and dict(s.class_map) == {} and s.device is None


def test_unknown_config_key_is_rejected(tmp_path: Path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("images: imgs\nconfidance: 0.5\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="confidance"):
        load_settings(cfg)


def test_config_file_must_be_mapping(tmp_path: Path):
    cfg = tmp_path / "list.yaml"
    cfg.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config_file(cfg)


def test_invalid_yaml_is_config_error(tmp_path: Path):
    cfg = tmp_path / "broken.yaml"
    cfg.write_text("images: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config_file(cfg)


def test_missing_config_is_config_error(tmp_path: Path):
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "missing.yaml")


def test_shipped_config_yaml_loads_and_is_valid():
    project_root = Path(__file__).resolve().parents[1]
    s = load_settings(project_root / "config.yaml")
    assert s.model == "yolo26n.pt"
    assert s.classes is None
    assert s.overwrite is False
    assert s.low_conf > s.conf
    # v2 is the shipped project default: YOLO detector + SAM 2.1 tiny -> polygons.
    assert s.sam_model == "sam2.1_t.pt"
    assert s.pipeline_name == "yolo_sam"
    assert s.review_queue is None and s.gt_dir is None and s.eval_iou == 0.5


# ---------------------------------------------------------------------------
# Precedence: overrides > explicit config > ./config.yaml > defaults
# ---------------------------------------------------------------------------


def test_overrides_win_and_none_is_ignored(tmp_path: Path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("model: from-config.pt\nconf: 0.3\nlow_conf: 0.6\nclasses: [person]\n", encoding="utf-8")
    s = load_settings(cfg, overrides={"model": None, "conf": 0.4, "classes": ["car"]})
    assert s.model == "from-config.pt"  # None override ignored
    assert s.conf == 0.4               # override wins
    assert s.low_conf == 0.6           # untouched
    assert s.classes == ("car",)


def test_default_config_yaml_in_cwd_is_used(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("model: cwd-model.pt\nconf: 0.1\n", encoding="utf-8")
    assert load_settings().model == "cwd-model.pt"
    assert load_settings(use_default_config=False).model == DEFAULT_MODEL


def test_explicit_config_wins_over_cwd_config(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("model: cwd-model.pt\nconf: 0.1\n", encoding="utf-8")
    explicit = tmp_path / "explicit.yaml"
    explicit.write_text("model: explicit-model.pt\nconf: 0.2\n", encoding="utf-8")
    s = load_settings(explicit)
    assert s.model == "explicit-model.pt"
    assert s.conf == 0.2


def test_unknown_override_key_is_rejected():
    with pytest.raises(ConfigError, match="unknown setting override"):
        load_settings(overrides={"nope": 1})


def test_hidden_config_with_conflicting_low_conf_is_rejected(tmp_path: Path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("conf: 0.6\n", encoding="utf-8")  # default low_conf 0.5 <= conf
    with pytest.raises(ConfigError, match="low_conf"):
        load_settings(cfg)


# ---------------------------------------------------------------------------
# Class map files
# ---------------------------------------------------------------------------


def test_load_class_map_yaml_and_json(tmp_path: Path):
    yaml_map = tmp_path / "map.yaml"
    yaml_map.write_text("person: pedestrian\ncar: vehicle\n", encoding="utf-8")
    assert load_class_map_file(yaml_map) == {"person": "pedestrian", "car": "vehicle"}

    json_map = tmp_path / "map.json"
    json_map.write_text('{"dog": "puppy"}', encoding="utf-8")
    assert load_class_map_file(json_map) == {"dog": "puppy"}


def test_load_class_map_empty_file(tmp_path: Path):
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert load_class_map_file(empty) == {}


@pytest.mark.parametrize(
    "content",
    [
        "- person\n- car\n",
        "person: ''\n",
        "person:\n  nested: label\n",
        "person: 3\n",
        "just a string\n",
    ],
)
def test_load_class_map_rejects_bad_content(tmp_path: Path, content: str):
    path = tmp_path / "bad.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_class_map_file(path)


def test_load_class_map_missing_file(tmp_path: Path):
    with pytest.raises(ConfigError, match="not found"):
        load_class_map_file(tmp_path / "missing.yaml")


def test_parse_class_map_spec_inline(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert parse_class_map_spec("") == {}
    assert parse_class_map_spec("   ") == {}
    assert parse_class_map_spec("person: pedestrian, car: vehicle") == {
        "person": "pedestrian",
        "car": "vehicle",
    }
    assert parse_class_map_spec("person:human,") == {"person": "human"}


def test_parse_class_map_spec_from_file(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "map.yaml").write_text("dog: puppy\n", encoding="utf-8")
    assert parse_class_map_spec("map.yaml") == {"dog": "puppy"}
    assert parse_class_map_spec(str(tmp_path / "map.yaml")) == {"dog": "puppy"}


@pytest.mark.parametrize("spec", ["person", "person: human, car", "person:", ": human"])
def test_parse_class_map_spec_rejects_bad_entries(spec: str, tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError):
        parse_class_map_spec(spec)


def test_class_map_via_override_replaces_config_map(tmp_path: Path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("class_map: {person: human}\n", encoding="utf-8")
    s = load_settings(cfg, overrides={"class_map": {"car": "vehicle"}})
    assert dict(s.class_map) == {"car": "vehicle"}
