"""Logging configuration for the lapa_geom package.

Use ``get_logger(__name__)`` in each module.
Call ``configure_logging()`` once at the start of a CLI command.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


def get_logger(name: str) -> logging.Logger:
    """Return a named logger for a module.

    Args:
        name: Typically ``__name__`` of the calling module.

    Returns:
        A ``logging.Logger`` instance.
    """
    return logging.getLogger(name)


def configure_logging(
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
) -> None:
    """Configure the root logger with a console handler and an optional file handler.

    Safe to call multiple times; handlers are only added if the root logger
    has none yet to avoid duplicate output.

    Args:
        level:    Logging level (e.g. ``logging.DEBUG``, ``logging.INFO``).
        log_file: If provided, log messages are also written to this file.
                  Parent directories are created if they do not exist.
    """
    root = logging.getLogger()
    if root.handlers:
        return  # Already configured; avoid adding duplicate handlers.

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(level=level, format=fmt, handlers=handlers)
