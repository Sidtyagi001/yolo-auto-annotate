"""CLI tests: argument parsing, precedence, exit codes (model is faked)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import yolo_auto_annotate.pipeline as pipeline
from fakes import FakeModel, make_result
from yolo_auto_annotate import __version__
from yolo_auto_annotate.cli import main
from yolo_auto_annotate.inference import ModelLoadError
from yolo_auto_annotate.labelme import load_labelme_json


@pytest.fixture
def cwd(tmp_path: Path, monkeypatch):
    """Run each CLI test inside an empty temp directory (no repo config.yaml)."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _install_fake(monkeypatch, handler=None, task: str = "detect"):
    fake = FakeModel(handler=handler, task=task)
    loaded: list[str] = []

    def fake_loader(name: str):
        loaded.append(name)
        return fake

    monkeypatch.setattr(pipeline, "load_model", fake_loader)
    fake.loaded_with = loaded  # type: ignore[attr-defined]
    return fake


PERSON_CAR = lambda kw: [make_result([(10, 10, 50, 50, 0.9, 0), (20, 20, 60, 60, 0.8, 1)])]


def test_cli_runs_from_flags_and_prints_summary(monkeypatch, capsys, write_image, cwd):
    write_image("images/a.jpg", size=(100, 80))
    fake = _install_fake(monkeypatch, PERSON_CAR)

    rc = main(["--images", "images", "--output", "out", "--no-progress"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "Images discovered : 1" in out
    assert "Processed         : 1" in out
    assert "Failed            : 0" in out
    assert "Objects           : 2" in out
    assert "Objects per class : car=1, person=1" in out
    assert "Review first      : none flagged as low-confidence" in out
    assert "report.csv" in out

    data = load_labelme_json(cwd / "out" / "a.json")
    assert [s["label"] for s in data["shapes"]] == ["person", "car"]
    assert (cwd / "out" / "report.csv").is_file()
    assert (cwd / "out" / "report_summary.csv").is_file()

    assert fake.loaded_with == ["yolo26n.pt"]
    call = fake.calls[0]
    assert (call["conf"], call["iou"], call["imgsz"]) == (0.25, 0.7, 640)
    assert "device" not in call


def test_cli_default_config_yaml_is_used_and_flags_override_it(monkeypatch, capsys, write_image, cwd):
    (cwd / "config.yaml").write_text(
        "images: cfg_images\n"
        "output: cfg_out\n"
        "model: cfg-model.pt\n"
        "conf: 0.3\n"
        "low_conf: 0.6\n"
        "classes: [person]\n"
        "class_map: {person: human}\n",
        encoding="utf-8",
    )
    write_image("cfg_images/x.jpg", size=(100, 80))
    fake = _install_fake(
        monkeypatch,
        lambda kw: [make_result([(10, 10, 50, 50, 0.45, 0), (20, 20, 60, 60, 0.8, 1)])],
    )

    rc = main(["--no-progress", "--classes", "car"])  # CLI class filter replaces config's [person]

    assert rc == 0
    assert fake.loaded_with == ["cfg-model.pt"]
    assert fake.calls[0]["conf"] == 0.3
    data = load_labelme_json(cwd / "cfg_out" / "x.json")
    assert [s["label"] for s in data["shapes"]] == ["car"]
    out = capsys.readouterr().out
    assert "Objects per class : car=1" in out


def test_cli_config_mapping_still_applies_to_config_classes(monkeypatch, capsys, write_image, cwd):
    (cwd / "config.yaml").write_text(
        "images: imgs\noutput: out\nclasses: [person]\nclass_map: {person: human}\n",
        encoding="utf-8",
    )
    write_image("imgs/x.jpg", size=(100, 80))
    _install_fake(monkeypatch, PERSON_CAR)

    assert main(["--no-progress"]) == 0
    data = load_labelme_json(cwd / "out" / "x.json")
    assert [s["label"] for s in data["shapes"]] == ["human"]


def test_cli_explicit_config_and_numeric_overrides(monkeypatch, capsys, write_image, cwd):
    (cwd / "alt.yaml").write_text(
        "images: alt_imgs\noutput: alt_out\nconf: 0.2\nlow_conf: 0.7\nsimplify: 0.5\n",
        encoding="utf-8",
    )
    write_image("alt_imgs/x.jpg", size=(100, 80))
    fake = _install_fake(monkeypatch, lambda kw: [make_result([(10, 10, 50, 50, 0.6, 0)])])

    rc = main(
        [
            "--config", "alt.yaml", "--conf", "0.5", "--low-conf", "0.8",
            "--iou", "0.55", "--imgsz", "960", "--device", "cpu",
            "--simplify", "3.0", "--report", "custom/rep.csv", "--no-progress",
        ]
    )

    assert rc == 0
    call = fake.calls[0]
    assert call["conf"] == 0.5 and call["iou"] == 0.55 and call["imgsz"] == 960
    assert call["device"] == "cpu"
    assert (cwd / "custom" / "rep.csv").is_file()
    assert (cwd / "custom" / "rep_summary.csv").is_file()
    # conf 0.6 < low_conf 0.8 -> flagged for review
    assert "Review first      : 1 low-confidence image(s)" in capsys.readouterr().out


def test_cli_class_and_class_map_file_flags(monkeypatch, capsys, write_image, cwd):
    write_image("images/x.jpg", size=(100, 80))
    (cwd / "map.yaml").write_text("person: human\ndog: puppy\n", encoding="utf-8")
    _install_fake(
        monkeypatch,
        lambda kw: [
            make_result(
                [(10, 10, 50, 50, 0.9, 0), (20, 20, 60, 60, 0.8, 1), (30, 30, 70, 70, 0.7, 2)]
            )
        ],
    )

    rc = main(
        [
            "--images", "images", "--output", "out", "--classes", "person,dog",
            "--classes", "dog", "--class-map", "map.yaml", "--no-progress",
        ]
    )

    assert rc == 0
    data = load_labelme_json(cwd / "out" / "x.json")
    assert [s["label"] for s in data["shapes"]] == ["human", "puppy"]


def test_cli_empty_classes_string_keeps_all_classes(monkeypatch, write_image, cwd):
    (cwd / "config.yaml").write_text(
        "images: images\noutput: out\nclasses: [person]\n", encoding="utf-8"
    )
    write_image("images/x.jpg", size=(100, 80))
    _install_fake(monkeypatch, PERSON_CAR)

    assert main(["--classes", "", "--no-progress"]) == 0
    data = load_labelme_json(cwd / "out" / "x.json")
    assert [s["label"] for s in data["shapes"]] == ["person", "car"]


def test_cli_recursive_flag(monkeypatch, capsys, write_image, cwd):
    write_image("images/sub/deep/a.jpg", size=(100, 80))
    _install_fake(monkeypatch, lambda kw: [make_result([(1, 2, 30, 40, 0.9, 0)])])

    assert main(["--images", "images", "--output", "out", "--no-progress"]) == 0
    assert "Processed         : 0" in capsys.readouterr().out
    assert not (cwd / "out" / "sub").exists()

    assert main(["--images", "images", "--output", "out2", "--recursive", "--no-progress"]) == 0
    assert (cwd / "out2" / "sub" / "deep" / "a.json").is_file()
    assert load_labelme_json(cwd / "out2" / "sub" / "deep" / "a.json")["imagePath"] == (
        "../../../images/sub/deep/a.jpg"
    )


def test_cli_overwrite_flag(monkeypatch, capsys, write_image, cwd):
    write_image("images/a.jpg", size=(100, 80))
    _install_fake(monkeypatch, lambda kw: [make_result([(1, 2, 30, 40, 0.9, 0)])])
    (cwd / "out").mkdir()
    target = cwd / "out" / "a.json"
    target.write_text('{"stale": true}', encoding="utf-8")

    assert main(["--images", "images", "--output", "out", "--no-progress"]) == 0
    assert target.read_text(encoding="utf-8") == '{"stale": true}'
    assert "Skipped (existing): 1" in capsys.readouterr().out

    assert main(["--images", "images", "--output", "out", "--overwrite", "--no-progress"]) == 0
    assert "Processed         : 1" in capsys.readouterr().out
    assert "shapes" in load_labelme_json(target)


def test_cli_reports_corrupt_images_and_continues(monkeypatch, capsys, write_image, cwd):
    write_image("images/good.jpg", size=(100, 80))
    (cwd / "images" / "bad.jpg").write_bytes(b"garbage")
    _install_fake(monkeypatch, lambda kw: [make_result([(1, 2, 30, 40, 0.9, 0)])])

    rc = main(["--images", "images", "--output", "out", "--no-progress"])

    assert rc == 0
    captured = capsys.readouterr()
    assert "[corrupt] bad.jpg" in captured.out
    assert "Processed         : 1" in captured.out
    assert "Skipped (corrupt) : 1" in captured.out
    assert "Failed            : 0" in captured.out


def test_cli_failed_image_returns_exit_code_1(monkeypatch, capsys, write_image, cwd):
    write_image("images/a.jpg", size=(100, 80))
    _install_fake(monkeypatch, lambda kw: (_ for _ in ()).throw(RuntimeError("kaboom")))

    rc = main(["--images", "images", "--output", "out", "--no-progress"])

    assert rc == 1
    out = capsys.readouterr().out
    assert "[failed] a.jpg" in out
    assert "Failed            : 1" in out
    assert "kaboom" in (cwd / "out" / "report.csv").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Error handling / exit code 2
# ---------------------------------------------------------------------------


def test_cli_without_images_is_an_error(capsys, cwd):
    assert main(["--no-progress"]) == 2
    assert "image folder is required" in capsys.readouterr().err


def test_cli_missing_config_file(capsys, cwd):
    assert main(["--config", "nope.yaml"]) == 2
    assert "not found" in capsys.readouterr().err


def test_cli_missing_image_folder(monkeypatch, capsys, cwd):
    _install_fake(monkeypatch)
    assert main(["--images", "missing", "--output", "out", "--no-progress"]) == 2
    assert "does not exist" in capsys.readouterr().err


def test_cli_invalid_config_values(monkeypatch, capsys, cwd):
    _install_fake(monkeypatch)
    assert main(["--images", "images", "--output", "out", "--conf", "1.5"]) == 2
    assert "conf must be between 0 and 1" in capsys.readouterr().err

    assert main(["--images", "images", "--output", "out", "--conf", "0.6"]) == 2
    assert "low_conf" in capsys.readouterr().err

    assert main(["--images", "images", "--output", "out", "--imgsz", "10"]) == 2
    assert "imgsz" in capsys.readouterr().err

    assert main(["--images", "images", "--output", "out", "--classes", "person",
                 "--class-map", "missing-map.yaml"]) == 2
    assert "not found" in capsys.readouterr().err


def test_cli_unknown_config_key_is_reported(monkeypatch, capsys, cwd):
    (cwd / "bad.yaml").write_text("images: imgs\nbogus: 1\n", encoding="utf-8")
    _install_fake(monkeypatch)
    assert main(["--config", "bad.yaml", "--no-progress"]) == 2
    assert "bogus" in capsys.readouterr().err


def test_cli_model_load_failure_is_reported(monkeypatch, capsys, write_image, cwd, tmp_path):
    write_image("images/a.jpg", size=(100, 80))

    def failing_loader(name: str):
        raise ModelLoadError("weights not found")

    monkeypatch.setattr(pipeline, "load_model", failing_loader)
    assert main(["--images", "images", "--output", "out", "--no-progress"]) == 2
    err = capsys.readouterr().err
    assert "error:" in err and "weights not found" in err


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def test_cli_version_and_help_exit_zero(capsys, cwd):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for flag in ("--images", "--output", "--model", "--conf", "--iou", "--imgsz", "--device",
                 "--classes", "--class-map", "--simplify", "--overwrite", "--low-conf",
                 "--report", "--recursive", "--config"):
        assert flag in help_text


def test_python_dash_m_entrypoint_prints_version(cwd):
    result = subprocess.run(
        [sys.executable, "-m", "yolo_auto_annotate", "--version"],
        capture_output=True, text=True, cwd=cwd, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert __version__ in result.stdout


def test_installed_console_script_prints_version(cwd):
    script = Path(sys.executable).with_name(
        "yolo-auto-annotate.exe" if sys.platform == "win32" else "yolo-auto-annotate"
    )
    if not script.exists():
        pytest.skip("console script not installed in this interpreter environment")
    result = subprocess.run(
        [str(script), "--version"], capture_output=True, text=True, cwd=cwd, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert __version__ in result.stdout
