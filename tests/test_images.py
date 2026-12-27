"""Tests for image discovery and EXIF-safe loading."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from yolo_auto_annotate.images import (
    ImageLoadError,
    discover_images,
    load_image_rgb,
)


# ---------------------------------------------------------------------------
# discover_images
# ---------------------------------------------------------------------------


def test_discover_images_finds_supported_files_sorted_and_skips_junk(tmp_path: Path, write_image):
    write_image("b.png")
    write_image("A.JPG")
    write_image("c.webp")
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    write_image("sub/nested.jpg")
    write_image(".hidden.jpg")
    (tmp_path / ".ipynb_checkpoints").mkdir()
    write_image(".ipynb_checkpoints/x.jpg")
    (tmp_path / "folder.jpg").mkdir()  # a directory with an image-like name

    found = discover_images(tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in found] == ["A.JPG", "b.png", "c.webp"]


def test_discover_images_recursive_mirrors_tree_order(tmp_path: Path, write_image):
    write_image("z.png")
    write_image("a/2.jpg")
    write_image("a/1.jpg")
    write_image("b/c/3.png")

    found = discover_images(tmp_path, recursive=True)
    rels = [p.relative_to(tmp_path).as_posix() for p in found]
    assert rels == ["a/1.jpg", "a/2.jpg", "b/c/3.png", "z.png"]


def test_discover_images_empty_folder(tmp_path: Path):
    assert discover_images(tmp_path) == []


def test_discover_images_missing_folder_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        discover_images(tmp_path / "nope")


def test_discover_images_file_instead_of_folder_raises(tmp_path: Path):
    file_path = tmp_path / "file.txt"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        discover_images(file_path)


# ---------------------------------------------------------------------------
# load_image_rgb
# ---------------------------------------------------------------------------


def test_load_png_returns_rgb_with_dimensions(tmp_path: Path):
    path = tmp_path / "img.png"
    Image.new("RGBA", (37, 21), (10, 20, 30, 128)).save(path)

    loaded = load_image_rgb(path)
    assert (loaded.width, loaded.height) == (37, 21)
    assert loaded.rgb.mode == "RGB"
    assert loaded.rgb.size == (37, 21)
    assert loaded.exif_transposed is False
    assert loaded.path == path


def test_load_grayscale_becomes_rgb(tmp_path: Path):
    path = tmp_path / "gray.png"
    Image.new("L", (16, 9), 128).save(path)
    loaded = load_image_rgb(path)
    assert loaded.rgb.mode == "RGB"
    assert (loaded.width, loaded.height) == (16, 9)


def test_load_jpeg_without_exif(tmp_path: Path):
    path = tmp_path / "plain.jpg"
    Image.new("RGB", (60, 40), (255, 0, 0)).save(path, quality=95)
    loaded = load_image_rgb(path)
    assert (loaded.width, loaded.height) == (60, 40)
    assert loaded.exif_transposed is False


def test_exif_orientation_6_is_applied_and_dimensions_swap(tmp_path: Path):
    # Stored 60x40 landscape image, EXIF orientation 6 -> displayed 40x60 portrait.
    stored = Image.new("RGB", (60, 40), (0, 0, 255))
    red_block = Image.new("RGB", (30, 20), (255, 0, 0))
    stored.paste(red_block, (0, 0))  # stored top-left quadrant is red
    exif = Image.Exif()
    exif[0x0112] = 6
    path = tmp_path / "rotated6.jpg"
    stored.save(path, exif=exif, quality=95)

    loaded = load_image_rgb(path)
    assert (loaded.width, loaded.height) == (40, 60)
    assert loaded.rgb.size == (40, 60)
    assert loaded.exif_transposed is True
    # Rotating 90 deg clockwise moves the stored top-left quadrant to the top-right.
    r, g, b = loaded.rgb.getpixel((35, 5))
    assert r > 200 and b < 60 and g < 60
    r, g, b = loaded.rgb.getpixel((5, 50))
    assert b > 200 and r < 60


def test_exif_orientation_3_is_applied_without_size_change(tmp_path: Path):
    stored = Image.new("RGB", (60, 40), (0, 0, 255))
    stored.paste(Image.new("RGB", (30, 20), (255, 0, 0)), (0, 0))
    exif = Image.Exif()
    exif[0x0112] = 3  # 180 degrees
    path = tmp_path / "rotated3.jpg"
    stored.save(path, exif=exif, quality=95)

    loaded = load_image_rgb(path)
    assert (loaded.width, loaded.height) == (60, 40)
    assert loaded.exif_transposed is True
    r, g, b = loaded.rgb.getpixel((55, 35))  # stored top-left -> bottom-right
    assert r > 200 and b < 60


def test_exif_orientation_1_is_not_flagged(tmp_path: Path):
    exif = Image.Exif()
    exif[0x0112] = 1
    path = tmp_path / "upright.jpg"
    Image.new("RGB", (30, 20), (10, 200, 10)).save(path, exif=exif, quality=95)
    loaded = load_image_rgb(path)
    assert loaded.exif_transposed is False
    assert (loaded.width, loaded.height) == (30, 20)


# ---------------------------------------------------------------------------
# Corrupt files
# ---------------------------------------------------------------------------


def test_text_file_with_image_extension_is_corrupt(tmp_path: Path):
    path = tmp_path / "fake.jpg"
    path.write_text("this is not a jpeg", encoding="utf-8")
    with pytest.raises(ImageLoadError):
        load_image_rgb(path)


def test_empty_file_is_corrupt(tmp_path: Path):
    path = tmp_path / "empty.png"
    path.write_bytes(b"")
    with pytest.raises(ImageLoadError):
        load_image_rgb(path)


def test_truncated_jpeg_is_corrupt(tmp_path: Path):
    path = tmp_path / "truncated.jpg"
    Image.new("RGB", (200, 200), (120, 120, 220)).save(path, quality=95)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 3])
    with pytest.raises(ImageLoadError):
        load_image_rgb(path)


def test_missing_file_raises_file_not_found(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_image_rgb(tmp_path / "missing.jpg")
