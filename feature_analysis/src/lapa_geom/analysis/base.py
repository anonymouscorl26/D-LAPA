"""Alignment utilities: join FeatureVector list with GroundTruthMetrics list.

The public surface is:
    align_features_metrics(fvs, metrics) -> AlignedData
    VALID_TARGETS: frozenset of accepted target names
    extract_target(metrics_list, target_name) -> np.ndarray
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from lapa_geom.features.base import FeatureVector
    from lapa_geom.metrics.gt_computer import GroundTruthMetrics


VALID_TARGETS: frozenset[str] = frozenset(
    {
        "translation_mag_m",
        "translation_mag_mm",
        "gripper_disp_m",
        "gripper_disp_mm",
        "depth_change_mag",
        "optical_flow_mag",
        "z_translation_delta",
        "gripper_delta_signed",
        "orientation_mag",
        "orientation_delta_roll",
        "orientation_delta_pitch",
        "orientation_delta_yaw",
        # Direction unit-vector components (scalar fields stored per sample)
        "translation_dir_x",
        "translation_dir_y",
        "translation_dir_z",
        # Composite direction target — triggers multi-output DirectionProbeAnalyzer
        "translation_direction_unit",
    }
)


@dataclass(frozen=True)
class AlignedData:
    """Output of :func:`align_features_metrics`."""

    X: np.ndarray
    """Feature matrix, shape (n_samples, feature_dim)."""

    sample_ids: list[str]
    """Sample IDs in the same order as X rows."""

    trajectory_ids: list[str]
    """Trajectory IDs corresponding to each row of X."""

    metrics_by_id: dict[str, "GroundTruthMetrics"]
    """Mapping from sample_id to its GroundTruthMetrics (for target extraction)."""


def align_features_metrics(
    feature_vectors: list["FeatureVector"],
    metrics: list["GroundTruthMetrics"],
) -> AlignedData:
    """Join feature vectors with ground-truth metrics on sample_id.

    Both lists may arrive in any order. The returned arrays are sorted by
    sample_id. Any mismatch (missing IDs, duplicates, non-overlapping sets)
    raises :class:`ValueError` immediately.

    Args:
        feature_vectors: List of :class:`~lapa_geom.features.base.FeatureVector`.
        metrics:         List of :class:`~lapa_geom.metrics.gt_computer.GroundTruthMetrics`.

    Returns:
        :class:`AlignedData` with sorted, matched arrays.

    Raises:
        ValueError: On empty input, duplicate IDs, or mismatched sets.
    """
    if not feature_vectors:
        raise ValueError("align_features_metrics: feature_vectors is empty.")
    if not metrics:
        raise ValueError("align_features_metrics: metrics is empty.")

    # Check for duplicate sample_ids in features
    fv_ids = [fv.sample_id for fv in feature_vectors]
    if len(fv_ids) != len(set(fv_ids)):
        dupes = [sid for sid in set(fv_ids) if fv_ids.count(sid) > 1]
        raise ValueError(
            f"align_features_metrics: duplicate sample_ids in feature_vectors: {dupes}"
        )

    # Check for duplicate sample_ids in metrics
    m_ids = [m.sample_id for m in metrics]
    if len(m_ids) != len(set(m_ids)):
        dupes = [sid for sid in set(m_ids) if m_ids.count(sid) > 1]
        raise ValueError(
            f"align_features_metrics: duplicate sample_ids in metrics: {dupes}"
        )

    fv_set = set(fv_ids)
    m_set = set(m_ids)

    only_in_fv = fv_set - m_set
    only_in_m = m_set - fv_set

    if only_in_fv or only_in_m:
        msg_parts = []
        if only_in_fv:
            msg_parts.append(
                f"{len(only_in_fv)} sample_ids in feature_vectors missing from metrics"
            )
        if only_in_m:
            msg_parts.append(
                f"{len(only_in_m)} sample_ids in metrics missing from feature_vectors"
            )
        raise ValueError("align_features_metrics: ID mismatch — " + "; ".join(msg_parts))

    # Build dicts and sort
    fv_dict = {fv.sample_id: fv for fv in feature_vectors}
    m_dict = {m.sample_id: m for m in metrics}

    sorted_ids = sorted(fv_set)

    X = np.stack([fv_dict[sid].features for sid in sorted_ids], axis=0)

    # Trajectory IDs: use sample metadata if available, else sample_id as fallback
    traj_ids: list[str] = []
    for sid in sorted_ids:
        fv = fv_dict[sid]
        traj_id = fv.metadata.get("trajectory_id", sid)
        traj_ids.append(str(traj_id))

    return AlignedData(
        X=X,
        sample_ids=sorted_ids,
        trajectory_ids=traj_ids,
        metrics_by_id=m_dict,
    )


def extract_target(
    aligned: AlignedData,
    target_name: str,
) -> np.ndarray:
    """Extract a named target vector from aligned metrics.

    Args:
        aligned:     Output of :func:`align_features_metrics`.
        target_name: One of :data:`VALID_TARGETS`.

    Returns:
        Float32 array of shape (n_samples,). Samples where the metric is None
        are set to NaN.

    Raises:
        ValueError: If ``target_name`` is not in :data:`VALID_TARGETS`.
    """
    if target_name not in VALID_TARGETS:
        raise ValueError(
            f"extract_target: unknown target '{target_name}'. "
            f"Valid choices: {sorted(VALID_TARGETS)}"
        )
    values: list[float] = []
    for sid in aligned.sample_ids:
        m = aligned.metrics_by_id[sid]
        val = getattr(m, target_name, None)
        values.append(float("nan") if val is None else float(val))
    return np.array(values, dtype=np.float32)


# ---------------------------------------------------------------------------
# Abstract base class (kept for backward compatibility with test_contracts)
# ---------------------------------------------------------------------------

from abc import ABC, abstractmethod
from typing import Any


class BaseAnalyzer(ABC):
    """Abstract base for correlation / representation analysis methods.

    Concrete subclasses should implement :meth:`fit` and expose
    :attr:`analysis_name`.
    """

    @abstractmethod
    def fit(
        self,
        features: np.ndarray,
        targets: np.ndarray,
    ) -> Any:
        """Fit the analyser and return a typed result schema."""
        ...

    @property
    @abstractmethod
    def analysis_name(self) -> str:
        """Short identifier for this analysis method."""
        ...
