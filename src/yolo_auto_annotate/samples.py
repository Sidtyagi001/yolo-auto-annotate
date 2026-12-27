"""Public sample images (used by the notebook and documented in samples/README.md)."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Iterable

from PIL import Image

SAMPLE_IMAGES: dict[str, str] = {
    "bus.jpg": "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg",
    "zidane.jpg": "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/zidane.jpg",
    "dog.jpg": "https://raw.githubusercontent.com/pjreddie/darknet/master/data/dog.jpg",
    "horses.jpg": "https://raw.githubusercontent.com/pjreddie/darknet/master/data/horses.jpg",
    "eagle.jpg": "https://raw.githubusercontent.com/pjreddie/darknet/master/data/eagle.jpg",
}
SAMPLE_NAMES = tuple(SAMPLE_IMAGES)


class SampleDownloadError(RuntimeError):
    """A sample image could not be downloaded or decoded."""


def fetch_sample_images(
    dest_dir: str | Path,
    *,
    names: Iterable[str] | None = None,
    overwrite: bool = False,
    timeout: float = 60.0,
) -> list[Path]:
    """Download the public sample images into ``dest_dir``.

    Existing files are kept unless ``overwrite=True``. Each download is
    verified to decode as an image before it is kept. Raises
    :class:`SampleDownloadError` on network or decode failure.
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    wanted = list(names) if names is not None else list(SAMPLE_IMAGES)

    result: list[Path] = []
    for name in wanted:
        if name not in SAMPLE_IMAGES:
            raise SampleDownloadError(f"unknown sample image: {name!r}")
        target = dest / name
        if target.is_file() and not overwrite:
            result.append(target)
            continue
        request = urllib.request.Request(
            SAMPLE_IMAGES[name], headers={"User-Agent": "yolo-auto-annotate/0.1"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read()
        except Exception as exc:  # noqa: BLE001 - surface any network error uniformly
            raise SampleDownloadError(f"could not download sample image {name}: {exc}") from exc
        if not data:
            raise SampleDownloadError(f"downloaded empty file for sample image {name}")
        target.write_bytes(data)
        try:
            with Image.open(target) as img:
                img.verify()
        except Exception as exc:  # noqa: BLE001
            target.unlink(missing_ok=True)
            raise SampleDownloadError(
                f"downloaded file for {name} is not a valid image: {exc}"
            ) from exc
        result.append(target)
    return result
