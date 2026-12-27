"""Allow ``python -m yolo_auto_annotate``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
