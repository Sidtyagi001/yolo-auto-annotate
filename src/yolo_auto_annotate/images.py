"""Image discovery and EXIF-safe loading.

YOLO (and LabelMe) should agree on pixel coordinates. Phone photos often
carry an EXIF orientation tag; Pillow's ``ImageOps.exif_transpose`` bakes
that rotation into the pixels, so inference and the exported
width/height describe the image the way LabelMe displays it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})

_EXIF_ORIENTATION_TAG = 0x0112


class ImageLoadError(RuntimeError):
    """Raised when an image cannot be opened or decoded."""


@dataclass(frozen=True)
class LoadedImage:
    """A fully decoded, EXIF-transposed RGB image."""

    path: Path
    width: int
    height: int
    rgb: Image.Image
    exif_transposed: bool


def _is_hidden(relative: Path) -> bool:
    return any(part.startswith(".") for part in relative.parts)


def discover_images(image_dir: str | Path, *, recursive: bool = False) -> list[Path]:
    """Return supported image files in ``image_dir``, sorted deterministically.

    Hidden files and folders (names starting with ``.``, e.g.
    ``.ipynb_checkpoints``) are ignored.
    """
    root = Path(image_dir)
    if not root.exists():
        raise FileNotFoundError(f"image folder does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"image path is not a folder: {root}")

    candidates: Iterable[Path] = root.rglob("*") if recursive else root.iterdir()
    found: list[Path] = []
    for path in candidates:
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if _is_hidden(path.relative_to(root)):
            continue
        found.append(path)
    found.sort(key=lambda p: p.relative_to(root).as_posix().lower())
    return found


def load_image_rgb(path: str | Path) -> LoadedImage:
    """Fully decode an image, apply EXIF rotation, and convert it to RGB.

    Raises :class:`ImageLoadError` for unreadable or corrupt files (and
    ``FileNotFoundError`` if the file vanished).
    """
    image_path = Path(path)
    try:
        with Image.open(image_path) as img:
            img.load()  # force full decode so truncated files fail here
            original_size = img.size
            orientation = 1
            try:
                orientation = img.getexif().get(_EXIF_ORIENTATION_TAG, 1)
            except Exception:
                orientation = 1
            transposed = ImageOps.exif_transpose(img)
            transposed.load()
            rgb = transposed.convert("RGB")
            rgb.load()
            width, height = rgb.size
            exif_transposed = orientation not in (1, None) or rgb.size != original_size
            return LoadedImage(
                path=image_path,
                width=width,
                height=height,
                rgb=rgb,
                exif_transposed=bool(exif_transposed),
            )
    except FileNotFoundError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise ImageLoadError(f"cannot decode image ({type(exc).__name__}: {exc})") from exc
