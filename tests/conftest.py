from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def write_image(tmp_path: Path):
    """Write a solid RGB image inside ``tmp_path`` and return its path."""

    def _write(rel: str, size: tuple[int, int] = (100, 80), color=(200, 30, 30)) -> Path:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, color).save(path)
        return path

    return _write
