"""Load machine-specific paths from ``conf/paths.yaml``.

This module centralises every absolute path used by figure scripts,
feature-cache builders, and the reproduce pipeline.  Edit
``conf/paths.yaml`` (gitignored) for your machine; ``conf/paths.yaml.example``
is the committed template and serves as a fallback so scripts remain
runnable on a fresh clone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _repo_root() -> Path:
    # src/lapa_geom/utils/paths.py -> repo root is parents[3].
    return Path(__file__).resolve().parents[3]


def _resolve(p: str, root: Path) -> Path:
    """Resolve a path string: absolute as-is, otherwise relative to *root*."""
    path = Path(p)
    return path if path.is_absolute() else (root / path)


def load_paths(conf_path: Path | None = None) -> dict[str, Any]:
    """Load paths config; fall back to ``conf/paths.yaml.example``.

    Returns a nested dict mirroring the YAML structure.  Relative paths are
    resolved against the repository root and returned as ``pathlib.Path``
    objects so callers can use them directly.

    Raises ``FileNotFoundError`` if neither ``conf/paths.yaml`` nor the
    example template exists.
    """
    try:
        import yaml  # type: ignore
    except ImportError as exc:  # pragma: no cover - dependency check
        raise ImportError(
            "PyYAML is required to load conf/paths.yaml. Install with `pip install pyyaml`."
        ) from exc

    root = _repo_root()
    if conf_path is None:
        primary = root / "conf" / "paths.yaml"
        fallback = root / "conf" / "paths.yaml.example"
        conf_path = primary if primary.exists() else fallback

    conf_path = Path(conf_path)
    if not conf_path.exists():
        raise FileNotFoundError(
            f"Paths config not found: {conf_path}. "
            f"Copy conf/paths.yaml.example to conf/paths.yaml and edit for your machine."
        )

    with conf_path.open() as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    resolved: dict[str, Any] = {}
    for section, entries in raw.items():
        if isinstance(entries, dict):
            resolved[section] = {k: _resolve(str(v), root) for k, v in entries.items()}
        else:
            resolved[section] = _resolve(str(entries), root)
    return resolved


__all__ = ["load_paths"]
