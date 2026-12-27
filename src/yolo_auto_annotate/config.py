"""Settings loading and validation (defaults < config.yaml < CLI overrides)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

from .review_queue import REVIEW_QUEUE_DIRNAME

DEFAULT_MODEL = "yolo26n.pt"
DEFAULT_CONFIG_FILE = "config.yaml"
DEFAULT_EVAL_IOU = 0.5

_SETTING_NAMES = (
    "images",
    "output",
    "model",
    "sam_model",
    "conf",
    "iou",
    "imgsz",
    "device",
    "classes",
    "class_map",
    "overwrite",
    "recursive",
    "simplify",
    "low_conf",
    "report",
    "review_queue",
    "gt_dir",
    "eval_iou",
)


class ConfigError(ValueError):
    """Invalid or missing configuration."""


def _coerce_optional_path(value: Any, name: str) -> Path | None:
    if value is None:
        return None
    if isinstance(value, Path):
        return value
    if isinstance(value, str):
        text = value.strip()
        return Path(text) if text else None
    raise ConfigError(f"{name} must be a path, got {type(value).__name__}")


def _coerce_optional_string(value: Any, name: str) -> str | None:
    """``None`` / blank -> ``None``; otherwise a stripped non-empty string."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ConfigError(f"{name} must be a string or null, got {value!r}")
    text = value.strip()
    return text or None


def _coerce_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{name} must be a finite number, got {value!r}")
    return number


def _coerce_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    return value


def _coerce_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be true or false, got {value!r}")
    return value


def _coerce_device(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ConfigError(f"device must be a string, int or null, got {value!r}")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() == "auto":
            return None
        return text
    raise ConfigError(f"device must be a string, int or null, got {value!r}")


def _coerce_classes(value: Any) -> tuple[str, ...] | None:
    """Accept ``None``, a comma-separated string, or a list of names."""
    if value is None:
        return None
    if isinstance(value, str):
        raw: list[Any] = [value]
    elif isinstance(value, (list, tuple, set)):
        raw = list(value)
    else:
        raise ConfigError(
            f"classes must be a list of model class names or a comma-separated string, got {value!r}"
        )
    names: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ConfigError(f"classes entries must be strings (model class names), got {item!r}")
        for part in item.split(","):
            name = part.strip()
            if name and name not in names:
                names.append(name)
    return tuple(names) if names else None


def _coerce_class_map(value: Any) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(
            "class_map must be a mapping of {model class name: new LabelMe label}, "
            f"got {type(value).__name__}"
        )
    mapping: dict[str, str] = {}
    for source, target in value.items():
        if not isinstance(source, str) or not source.strip():
            raise ConfigError(f"class_map keys must be non-empty strings, got {source!r}")
        if not isinstance(target, str) or not target.strip():
            raise ConfigError(
                f"class_map value for {source!r} must be a non-empty string, got {target!r}"
            )
        mapping[source.strip()] = target.strip()
    return mapping


@dataclass(frozen=True)
class Settings:
    """Validated run settings."""

    images: Path | None = None
    output: Path | None = None
    model: str = DEFAULT_MODEL
    conf: float = 0.25
    iou: float = 0.7
    imgsz: int = 640
    device: str | None = None
    classes: tuple[str, ...] | None = None
    class_map: Mapping[str, str] = field(default_factory=dict)
    overwrite: bool = False
    recursive: bool = False
    simplify: float = 2.0
    low_conf: float = 0.5
    report: Path | None = None
    # --- v2: YOLO + SAM, human review queue, evaluation --------------------
    sam_model: str | None = None
    review_queue: Path | None = None
    gt_dir: Path | None = None
    eval_iou: float = DEFAULT_EVAL_IOU

    def __post_init__(self) -> None:
        def put(name: str, value: Any) -> None:
            object.__setattr__(self, name, value)

        put("images", _coerce_optional_path(self.images, "images"))
        put("output", _coerce_optional_path(self.output, "output"))
        put("report", _coerce_optional_path(self.report, "report"))

        if not isinstance(self.model, str) or not self.model.strip():
            raise ConfigError(f"model must be a non-empty weights path/name, got {self.model!r}")
        put("model", self.model.strip())
        put("sam_model", _coerce_optional_string(self.sam_model, "sam_model"))
        put("review_queue", _coerce_optional_path(self.review_queue, "review_queue"))
        put("gt_dir", _coerce_optional_path(self.gt_dir, "gt_dir"))
        put("eval_iou", _coerce_float(self.eval_iou, "eval_iou"))

        put("conf", _coerce_float(self.conf, "conf"))
        put("iou", _coerce_float(self.iou, "iou"))
        put("imgsz", _coerce_int(self.imgsz, "imgsz"))
        put("simplify", _coerce_float(self.simplify, "simplify"))
        put("low_conf", _coerce_float(self.low_conf, "low_conf"))
        put("device", _coerce_device(self.device))
        put("classes", _coerce_classes(self.classes))
        put("class_map", _coerce_class_map(self.class_map))
        put("overwrite", _coerce_bool(self.overwrite, "overwrite"))
        put("recursive", _coerce_bool(self.recursive, "recursive"))

        if not 0.0 <= self.conf <= 1.0:
            raise ConfigError(f"conf must be between 0 and 1, got {self.conf}")
        if not 0.0 < self.iou <= 1.0:
            raise ConfigError(f"iou must be greater than 0 and at most 1, got {self.iou}")
        if self.imgsz < 32:
            raise ConfigError(f"imgsz must be at least 32, got {self.imgsz}")
        if self.simplify < 0.0:
            raise ConfigError(f"simplify must be >= 0 (0 disables simplification), got {self.simplify}")
        if not 0.0 <= self.low_conf <= 1.0:
            raise ConfigError(f"low_conf must be between 0 and 1, got {self.low_conf}")
        if self.low_conf <= self.conf:
            raise ConfigError(
                f"low_conf ({self.low_conf}) must be greater than conf ({self.conf}) so that "
                "low-confidence images can be flagged; raise --low-conf / low_conf accordingly"
            )
        if not 0.0 < self.eval_iou <= 1.0:
            raise ConfigError(f"eval_iou must be greater than 0 and at most 1, got {self.eval_iou}")

    @property
    def pipeline_name(self) -> str:
        """``"yolo_sam"`` when SAM refinement is enabled, otherwise ``"yolo"``."""
        return "yolo_sam" if self.sam_model else "yolo"

    def require_paths(self) -> tuple[Path, Path]:
        """Return ``(images, output)`` or raise if either is missing."""
        if self.images is None:
            raise ConfigError("an image folder is required (set images or pass --images)")
        if self.output is None:
            raise ConfigError("an output folder is required (set output or pass --output)")
        return self.images, self.output

    def resolved_report_path(self) -> Path:
        _, output = self.require_paths()
        return self.report if self.report is not None else output / "report.csv"

    def resolved_review_queue_path(self) -> Path:
        """Explicit ``review_queue`` or ``<output>/review_queue``."""
        if self.review_queue is not None:
            return self.review_queue
        if self.output is None:
            raise ConfigError(
                "an output folder (or a review_queue path) is required to locate the review queue"
            )
        return self.output / REVIEW_QUEUE_DIRNAME


def _load_yaml_mapping(path: str | Path, label: str) -> Any:
    file_path = Path(path)
    if not file_path.exists():
        raise ConfigError(f"{label} not found: {file_path}")
    if not file_path.is_file():
        raise ConfigError(f"{label} is not a file: {file_path}")
    try:
        text = file_path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ConfigError(f"cannot read {label} {file_path}: {exc}") from exc
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {label} {file_path}: {exc}") from exc


def load_config_file(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file and reject unknown keys."""
    data = _load_yaml_mapping(path, "config file")
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"config file {path} must contain a mapping of setting names to values")
    unknown = sorted(str(key) for key in data if key not in _SETTING_NAMES)
    if unknown:
        raise ConfigError(
            f"unknown setting(s) in {path}: {', '.join(unknown)} "
            f"(allowed: {', '.join(_SETTING_NAMES)})"
        )
    return {str(key): value for key, value in data.items()}


def parse_class_map_spec(spec: str) -> dict[str, str]:
    """Parse a class mapping given inline or as a file path.

    * ``""`` / whitespace -> ``{}``
    * path to an existing YAML/JSON file -> :func:`load_class_map_file`
    * inline ``"person: pedestrian, car: vehicle"`` -> ``{"person": "pedestrian", ...}``
    """
    text = (spec or "").strip()
    if not text:
        return {}
    candidate = Path(text).expanduser()
    if candidate.is_file():
        return load_class_map_file(candidate)
    mapping: dict[str, str] = {}
    for item in text.split(","):
        if not item.strip():
            continue
        if ":" not in item:
            raise ConfigError(
                f"invalid class mapping entry {item.strip()!r}; "
                "expected 'model class: LabelMe label' or a path to a YAML/JSON file"
            )
        source, target = item.split(":", 1)
        mapping[source] = target
    return _coerce_class_map(mapping)


def load_class_map_file(path: str | Path) -> dict[str, str]:
    """Load a YAML/JSON class-name mapping file ``{model class: LabelMe label}``."""
    data = _load_yaml_mapping(path, "class map file")
    if data is None:
        return {}
    return _coerce_class_map(data)


def load_settings(
    config_path: str | Path | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    use_default_config: bool = True,
) -> Settings:
    """Build :class:`Settings` from defaults, a config file, and CLI overrides.

    ``None`` values in ``overrides`` are ignored (meaning "not specified").
    When no ``config_path`` is given, ``./config.yaml`` is used if it exists.
    """
    data: dict[str, Any] = {}
    if config_path is not None:
        data.update(load_config_file(config_path))
    elif use_default_config and Path(DEFAULT_CONFIG_FILE).is_file():
        data.update(load_config_file(DEFAULT_CONFIG_FILE))

    for key, value in (overrides or {}).items():
        if value is None:
            continue
        if key not in _SETTING_NAMES:
            raise ConfigError(f"unknown setting override: {key}")
        data[key] = value

    return Settings(**data)
