"""Lightweight fakes for pipeline / CLI / inference tests (no ultralytics needed)."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Sequence

DEFAULT_NAMES = {0: "person", 1: "car", 2: "dog"}


def make_result(
    boxes: Iterable[Sequence[float]] = (),
    polygons: Sequence[Sequence[Sequence[float]] | None] | None = None,
    names: dict[int, str] | None = None,
) -> SimpleNamespace:
    """Build a fake Ultralytics result.

    ``boxes`` rows are ``(x1, y1, x2, y2, confidence, class_id)``.
    ``polygons`` (for segment models) is a list of point lists (or ``None``).
    """
    name_map = dict(DEFAULT_NAMES if names is None else names)
    rows = list(boxes)
    result = SimpleNamespace(
        names=name_map,
        boxes=SimpleNamespace(
            xyxy=[[float(b[0]), float(b[1]), float(b[2]), float(b[3])] for b in rows],
            conf=[float(b[4]) for b in rows],
            cls=[float(b[5]) for b in rows],
        ),
    )
    if polygons is not None:
        result.masks = SimpleNamespace(
            xy=[
                None if poly is None else [[float(x), float(y)] for x, y in poly]
                for poly in polygons
            ]
        )
    else:
        result.masks = None
    return result


def make_boxless_result(names: dict[int, str] | None = None) -> SimpleNamespace:
    """A result where ``boxes`` is None (nothing detected)."""
    return SimpleNamespace(
        names=dict(DEFAULT_NAMES if names is None else names),
        boxes=None,
        masks=None,
    )


class FakeModel:
    """Stands in for ``ultralytics.YOLO``: records calls, returns scripted results."""

    def __init__(
        self,
        handler: Callable[[dict[str, Any]], Any] | None = None,
        *,
        task: str = "detect",
        names: dict[int, str] | None = None,
    ) -> None:
        self.task = task
        self.names = dict(DEFAULT_NAMES if names is None else names)
        self.handler = handler if handler is not None else (lambda kwargs: [make_result(names=self.names)])
        self.calls: list[dict[str, Any]] = []

    def predict(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.handler(kwargs)
        if outcome is None:
            return []
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, (list, tuple)) or inspect.isgenerator(outcome):
            return outcome
        return [outcome]

    @property
    def sources(self) -> list[tuple[int, int]]:
        """``(width, height)`` of every image passed to predict."""
        return [tuple(kwargs["source"].size) for kwargs in self.calls]


def make_sam_result(polygons: Sequence[Sequence[Sequence[float]] | None] | None = None) -> SimpleNamespace:
    """Build a fake Ultralytics SAM result with ``masks.xy`` polygons."""
    return SimpleNamespace(
        masks=SimpleNamespace(
            xy=[
                None if poly is None else [[float(x), float(y)] for x, y in poly]
                for poly in (polygons or [])
            ]
        )
    )


def make_sam_result_without_masks() -> SimpleNamespace:
    return SimpleNamespace(masks=None)


class FakeSamModel:
    """Stands in for ``ultralytics.SAM``: records prompts, returns scripted masks."""

    def __init__(
        self,
        polygons: Sequence[Sequence[Sequence[float]] | None] | None = None,
        handler: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.task = "segment"
        self.polygons = list(polygons or [])
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def predict(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.handler is not None:
            outcome = self.handler(kwargs)
        else:
            count = len(kwargs.get("bboxes") or [])
            if self.polygons:
                polys = [self.polygons[i % len(self.polygons)] for i in range(count)]
            else:
                polys = [None] * count
            outcome = [make_sam_result(polys)]
        if outcome is None:
            return []
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, (list, tuple)):
            return outcome
        return [outcome]

    @property
    def prompts(self) -> list[list[list[float]]]:
        return [list(kwargs.get("bboxes") or []) for kwargs in self.calls]
