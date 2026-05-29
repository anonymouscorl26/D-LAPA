"""Serialisation helpers for cached pipeline artifacts.

Two artifact families are supported:

Feature artifacts
    A NumPy NPZ file (``features.npz``) that stores the stacked feature matrix
    plus a JSON sidecar (``features_meta.json``) that records per-sample
    provenance (sample_ids, trajectory_ids) and model metadata.

Metric artifacts
    A CSV file (``metrics.csv``) with one row per sample plus a JSON sidecar
    (``metrics_meta.json``) that records the list of fields and a schema version.

Both artifact families are written to a directory (not a single file) so that
the sidecar can sit alongside the main data file without naming conflicts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from lapa_geom.features.base import FeatureVector
from lapa_geom.metrics.gt_computer import GroundTruthMetrics
from lapa_geom.utils.io import ensure_dir, load_csv, save_csv, save_json

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_FEATURES_ARRAY_FILE = "features.npz"
_FEATURES_META_FILE = "features_meta.json"
_METRICS_CSV_FILE = "metrics.csv"
_METRICS_META_FILE = "metrics_meta.json"

_METRICS_SCHEMA_VERSION = "1.0"
_FEATURES_SCHEMA_VERSION = "1.0"

_METRICS_SCALAR_FIELDS: tuple[str, ...] = (
    "translation_mag_m",
    "translation_mag_mm",
    "z_translation_delta",
    "gripper_disp_m",
    "gripper_disp_mm",
    "gripper_delta_signed",
    "depth_change_mag",
    "optical_flow_mag",
    "orientation_mag",
    "orientation_delta_roll",
    "orientation_delta_pitch",
    "orientation_delta_yaw",
    "translation_dir_x",
    "translation_dir_y",
    "translation_dir_z",
)
_METRICS_STR_FIELDS: tuple[str, ...] = ("depth_change_unit",)


# ---------------------------------------------------------------------------
# Feature artifacts
# ---------------------------------------------------------------------------


def save_features_artifact(feature_vectors: list[FeatureVector], dir_path: Path) -> None:
    """Serialise a list of FeatureVectors to *dir_path*.

    Writes:
    - ``features.npz``     — stacked ``(N, D)`` float32 feature matrix.
    - ``features_meta.json`` — provenance sidecar (sample_ids, trajectory_ids,
      model metadata, schema version).

    Args:
        feature_vectors: Non-empty list of FeatureVector objects.
        dir_path:        Directory to write artifacts to (created if missing).

    Raises:
        ValueError: If ``feature_vectors`` is empty.
    """
    if not feature_vectors:
        raise ValueError("save_features_artifact: feature_vectors must not be empty.")

    ensure_dir(dir_path)

    # Stack features into (N, D) matrix
    X = np.stack([fv.features for fv in feature_vectors], axis=0).astype(np.float32)
    np.savez_compressed(dir_path / _FEATURES_ARRAY_FILE, X=X)

    # Build sidecar
    sample_ids = [fv.sample_id for fv in feature_vectors]
    trajectory_ids = [fv.metadata.get("trajectory_id", "") for fv in feature_vectors]
    first = feature_vectors[0]
    meta: dict[str, Any] = {
        "schema_version": _FEATURES_SCHEMA_VERSION,
        "n_samples": len(feature_vectors),
        "feature_dim": int(X.shape[1]),
        "model_type": first.model_type,
        "embed_mode": first.embed_mode,
        "seq_mode": first.seq_mode,
        "dataset_name": first.dataset_name,
        "sample_ids": sample_ids,
        "trajectory_ids": trajectory_ids,
    }
    save_json(meta, dir_path / _FEATURES_META_FILE)


def load_features_artifact(dir_path: Path) -> list[FeatureVector]:
    """Deserialise FeatureVectors from *dir_path*.

    Args:
        dir_path: Directory containing ``features.npz`` and
                  ``features_meta.json``.

    Returns:
        List of FeatureVector objects in the original order.

    Raises:
        FileNotFoundError: If either artifact file is missing.
    """
    npz_path = dir_path / _FEATURES_ARRAY_FILE
    meta_path = dir_path / _FEATURES_META_FILE

    if not npz_path.exists():
        raise FileNotFoundError(f"Feature array not found: {npz_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Feature metadata not found: {meta_path}")

    data = np.load(npz_path, allow_pickle=False)
    X: np.ndarray = data["X"]  # shape (N, D)

    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    sample_ids: list[str] = meta["sample_ids"]
    trajectory_ids: list[str] = meta.get("trajectory_ids", [""] * len(sample_ids))
    model_type: str = meta.get("model_type", "")
    embed_mode: str = meta.get("embed_mode", "post_vq")
    seq_mode: str = meta.get("seq_mode", "per_step")
    dataset_name: str = meta.get("dataset_name", "")

    if len(sample_ids) != X.shape[0]:
        raise ValueError(
            f"Feature artifact corrupted: {len(sample_ids)} sample_ids "
            f"but {X.shape[0]} rows in features.npz."
        )

    result: list[FeatureVector] = []
    for i, sid in enumerate(sample_ids):
        fv = FeatureVector(
            features=X[i],
            embed_mode=embed_mode,
            seq_mode=seq_mode,
            sample_id=sid,
            dataset_name=dataset_name,
            model_type=model_type,
            metadata={"trajectory_id": trajectory_ids[i]},
        )
        result.append(fv)
    return result


# ---------------------------------------------------------------------------
# Metric artifacts
# ---------------------------------------------------------------------------


def _float_or_none(s: str) -> Optional[float]:
    """Convert a CSV cell string to float or None if blank."""
    stripped = s.strip()
    if not stripped:
        return None
    return float(stripped)


def save_metrics_artifact(metrics: list[GroundTruthMetrics], dir_path: Path) -> None:
    """Serialise a list of GroundTruthMetrics to *dir_path*.

    Writes:
    - ``metrics.csv``      — one row per sample; all scalar fields included.
    - ``metrics_meta.json`` — field list and schema version.

    The ``metadata`` dict field of each metric is NOT written to the CSV to keep
    the format simple.  Use the JSON sidecar for any extended per-sample data.

    Args:
        metrics:  Non-empty list of GroundTruthMetrics objects.
        dir_path: Directory to write artifacts to (created if missing).

    Raises:
        ValueError: If ``metrics`` is empty.
    """
    if not metrics:
        raise ValueError("save_metrics_artifact: metrics must not be empty.")

    ensure_dir(dir_path)

    rows: list[dict] = []
    for m in metrics:
        row: dict[str, Any] = {
            "sample_id": m.sample_id,
            "dataset_name": m.dataset_name,
        }
        for field in _METRICS_SCALAR_FIELDS:
            val = getattr(m, field)
            row[field] = "" if val is None else str(val)
        for field in _METRICS_STR_FIELDS:
            row[field] = getattr(m, field)
        rows.append(row)

    save_csv(rows, dir_path / _METRICS_CSV_FILE)

    meta: dict[str, Any] = {
        "schema_version": _METRICS_SCHEMA_VERSION,
        "n_samples": len(metrics),
        "scalar_fields": list(_METRICS_SCALAR_FIELDS),
        "str_fields": list(_METRICS_STR_FIELDS),
    }
    save_json(meta, dir_path / _METRICS_META_FILE)


def load_metrics_artifact(dir_path: Path) -> list[GroundTruthMetrics]:
    """Deserialise GroundTruthMetrics from *dir_path*.

    Args:
        dir_path: Directory containing ``metrics.csv`` and
                  ``metrics_meta.json``.

    Returns:
        List of GroundTruthMetrics in the original order.

    Raises:
        FileNotFoundError: If either artifact file is missing.
    """
    csv_path = dir_path / _METRICS_CSV_FILE
    meta_path = dir_path / _METRICS_META_FILE

    if not csv_path.exists():
        raise FileNotFoundError(f"Metrics CSV not found: {csv_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Metrics metadata not found: {meta_path}")

    rows = load_csv(csv_path)
    result: list[GroundTruthMetrics] = []
    for row in rows:
        kwargs: dict[str, Any] = {
            "sample_id": row["sample_id"],
            "dataset_name": row["dataset_name"],
        }
        for field in _METRICS_SCALAR_FIELDS:
            kwargs[field] = _float_or_none(row.get(field, ""))
        for field in _METRICS_STR_FIELDS:
            kwargs[field] = row.get(field, "native")
        result.append(GroundTruthMetrics(**kwargs))
    return result
