"""IO helpers for loading and saving pipeline artefacts.

All functions use pathlib.Path.  No hardcoded paths are used here.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def ensure_dir(path: Path) -> Path:
    """Create a directory (and any missing parents) if it does not exist.

    Args:
        path: Directory to create.

    Returns:
        The same path, for chaining.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Any, path: Path) -> None:
    """Serialise ``data`` as indented JSON and write it to ``path``.

    Creates parent directories if necessary.

    Args:
        data: JSON-serialisable object (dict, list, Pydantic .model_dump(), etc.).
        path: Destination file path.
    """
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def load_json(path: Path) -> Any:
    """Read and deserialise a JSON file.

    Args:
        path: Source file path.

    Returns:
        Deserialised Python object.

    Raises:
        FileNotFoundError: If path does not exist.
    """
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def make_output_dir(root: Path, run_id: str) -> Path:
    """Create and return the output subdirectory for a specific run.

    Args:
        root:   Base output directory (from OutputConfig.root).
        run_id: Unique run identifier (from make_run_id()).

    Returns:
        Path to the created run directory.
    """
    out = root / run_id
    return ensure_dir(out)


def save_csv(data: list[dict], path: Path) -> None:
    """Write a list of flat dicts as a CSV file.

    The CSV header is taken from the keys of the first row. All rows must share
    the same key set.

    Args:
        data: Non-empty list of dicts with uniform keys.
        path: Destination file path (parent directories are created if needed).

    Raises:
        ValueError: If ``data`` is empty.
    """
    if not data:
        raise ValueError("save_csv: data must be non-empty.")
    ensure_dir(path.parent)
    fieldnames = list(data[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)


def load_csv(path: Path) -> list[dict]:
    """Read a CSV file and return a list of dicts (one per row).

    Args:
        path: Source CSV file path.

    Returns:
        List of dicts mapping column name to cell value (all values are strings).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    with open(path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return [dict(row) for row in reader]
