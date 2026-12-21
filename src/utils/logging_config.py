"""Central logging configuration."""

from __future__ import annotations

import logging
from pathlib import Path

from src.utils.paths import RESULTS_LOGS_DIR

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    *,
    level: int = logging.INFO,
    log_file: Path | None = None,
) -> None:
    """Configure root logging without globally suppressing warnings."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]

    if log_file is not None:
        resolved_log_file = log_file
        if not resolved_log_file.is_absolute():
            resolved_log_file = RESULTS_LOGS_DIR / resolved_log_file
        resolved_log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(resolved_log_file, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format=_LOG_FORMAT,
        datefmt=_DATE_FORMAT,
        handlers=handlers,
        force=True,
    )
