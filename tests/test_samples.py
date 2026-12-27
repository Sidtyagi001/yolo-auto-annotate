"""Tests for downloading the public sample images (network mocked / file URLs)."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

import yolo_auto_annotate.samples as samples
from yolo_auto_annotate.samples import (
    SAMPLE_IMAGES,
    SAMPLE_NAMES,
    SampleDownloadError,
    fetch_sample_images,
)


class _FakeResponse:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _make_source(tmp_path: Path) -> dict[str, str]:
    src = tmp_path / "src"
    src.mkdir()
    Image.new("RGB", (32, 24), (200, 10, 10)).save(src / "one.jpg")
    Image.new("RGB", (20, 40), (10, 10, 200)).save(src / "two.png")
    return {"one.jpg": (src / "one.jpg").as_uri(), "two.png": (src / "two.png").as_uri()}


def test_project_samples_match_catalogue():
    assert len(SAMPLE_IMAGES) == 5 == len(SAMPLE_NAMES)
    assert SAMPLE_NAMES == ("bus.jpg", "zidane.jpg", "dog.jpg", "horses.jpg", "eagle.jpg")
    assert all(url.startswith("https://") for url in SAMPLE_IMAGES.values())
    project_root = Path(__file__).resolve().parents[1]
    for name in SAMPLE_NAMES:
        assert (project_root / "samples" / "images" / name).is_file()


def test_fetch_downloads_and_decodes_images(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(samples, "SAMPLE_IMAGES", _make_source(tmp_path))
    dest = tmp_path / "dest" / "nested"

    paths = fetch_sample_images(dest)

    assert [p.name for p in paths] == ["one.jpg", "two.png"]
    assert all(p.parent == dest and p.is_file() for p in paths)
    assert Image.open(dest / "one.jpg").size == (32, 24)
    assert Image.open(dest / "two.png").size == (20, 40)


def test_fetch_keeps_existing_files_unless_overwrite(tmp_path: Path, monkeypatch):
    sources = _make_source(tmp_path)
    monkeypatch.setattr(samples, "SAMPLE_IMAGES", sources)
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "one.jpg").write_bytes(b"already here")

    fetch_sample_images(dest)
    assert (dest / "one.jpg").read_bytes() == b"already here"
    assert (dest / "two.png").is_file()

    fetch_sample_images(dest, overwrite=True)
    assert Image.open(dest / "one.jpg").size == (32, 24)


def test_fetch_only_requested_names(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(samples, "SAMPLE_IMAGES", _make_source(tmp_path))
    paths = fetch_sample_images(tmp_path / "dest", names=["two.png"])
    assert [p.name for p in paths] == ["two.png"]
    assert not (tmp_path / "dest" / "one.jpg").exists()


def test_fetch_unknown_name_raises(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(samples, "SAMPLE_IMAGES", _make_source(tmp_path))
    with pytest.raises(SampleDownloadError, match="unknown sample image"):
        fetch_sample_images(tmp_path / "dest", names=["nope.jpg"])


def test_fetch_wraps_network_errors(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(samples, "SAMPLE_IMAGES", {"one.jpg": "https://example.invalid/one.jpg"})

    def boom(request, timeout=None):
        raise OSError("network unreachable")

    monkeypatch.setattr(samples.urllib.request, "urlopen", boom)
    with pytest.raises(SampleDownloadError, match="one.jpg"):
        fetch_sample_images(tmp_path / "dest")
    assert not (tmp_path / "dest" / "one.jpg").exists()


def test_fetch_rejects_non_image_content_and_removes_it(tmp_path: Path, monkeypatch):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"this is not an image")
    monkeypatch.setattr(samples, "SAMPLE_IMAGES", {"bad.jpg": bad.as_uri()})

    with pytest.raises(SampleDownloadError, match="not a valid image"):
        fetch_sample_images(tmp_path / "dest")
    assert not (tmp_path / "dest" / "bad.jpg").exists()


def test_fetch_rejects_empty_download(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(samples, "SAMPLE_IMAGES", {"empty.jpg": "https://example.invalid/empty.jpg"})
    monkeypatch.setattr(
        samples.urllib.request, "urlopen", lambda request, timeout=None: _FakeResponse(b"")
    )
    with pytest.raises(SampleDownloadError, match="empty"):
        fetch_sample_images(tmp_path / "dest")
