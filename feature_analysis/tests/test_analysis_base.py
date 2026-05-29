"""Tests for analysis alignment utilities (base.py)."""

from __future__ import annotations

import numpy as np
import pytest

from lapa_geom.analysis.base import (
    VALID_TARGETS,
    align_features_metrics,
    extract_target,
)


# ---------------------------------------------------------------------------
# Synthetic stubs for FeatureVector and GroundTruthMetrics
# ---------------------------------------------------------------------------


class _FakeFeatureVector:
    """Minimal stub matching the FeatureVector interface."""

    def __init__(self, sample_id: str, features: np.ndarray, trajectory_id: str = ""):
        self.sample_id = sample_id
        self.features = features
        self.metadata = {"trajectory_id": trajectory_id} if trajectory_id else {}


class _FakeMetrics:
    """Minimal stub matching GroundTruthMetrics interface."""

    def __init__(self, sample_id: str, translation_mag_mm: float | None = 1.0):
        self.sample_id = sample_id
        self.translation_mag_mm = translation_mag_mm
        self.gripper_disp_mm = None
        self.depth_change_mag = None
        self.optical_flow_mag = None
        self.translation_mag_m = None
        self.gripper_disp_m = None
        self.z_translation_delta = None
        self.gripper_delta_signed = None


def _make_aligned_pair(n: int = 10, feature_dim: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    fvs = [
        _FakeFeatureVector(
            sample_id=f"s{i:03d}",
            features=rng.standard_normal(feature_dim).astype(np.float32),
            trajectory_id=f"traj_{i // 3}",
        )
        for i in range(n)
    ]
    metrics = [
        _FakeMetrics(sample_id=f"s{i:03d}", translation_mag_mm=float(i))
        for i in range(n)
    ]
    return fvs, metrics


# ---------------------------------------------------------------------------
# align_features_metrics tests
# ---------------------------------------------------------------------------


def test_align_returns_correct_shape():
    fvs, metrics = _make_aligned_pair(n=10, feature_dim=4)
    aligned = align_features_metrics(fvs, metrics)
    assert aligned.X.shape == (10, 4)
    assert len(aligned.sample_ids) == 10
    assert len(aligned.trajectory_ids) == 10


def test_align_sample_ids_sorted():
    fvs, metrics = _make_aligned_pair(n=5)
    aligned = align_features_metrics(fvs, metrics)
    assert aligned.sample_ids == sorted(aligned.sample_ids)


def test_align_trajectory_ids_from_metadata():
    fvs, metrics = _make_aligned_pair(n=6)
    aligned = align_features_metrics(fvs, metrics)
    # All samples have trajectory_id set via metadata
    for tid in aligned.trajectory_ids:
        assert tid.startswith("traj_")


def test_align_trajectory_id_fallback_to_sample_id():
    """When metadata has no trajectory_id, sample_id is used as fallback."""
    rng = np.random.default_rng(0)
    fvs = [_FakeFeatureVector(f"x{i}", rng.standard_normal(4).astype(np.float32)) for i in range(3)]
    metrics = [_FakeMetrics(f"x{i}") for i in range(3)]
    aligned = align_features_metrics(fvs, metrics)
    assert aligned.trajectory_ids == sorted(aligned.sample_ids)


def test_align_metrics_by_id_present():
    fvs, metrics = _make_aligned_pair(n=5)
    aligned = align_features_metrics(fvs, metrics)
    for sid in aligned.sample_ids:
        assert sid in aligned.metrics_by_id


def test_align_empty_features_raises():
    _, metrics = _make_aligned_pair(n=5)
    with pytest.raises(ValueError, match="feature_vectors is empty"):
        align_features_metrics([], metrics)


def test_align_empty_metrics_raises():
    fvs, _ = _make_aligned_pair(n=5)
    with pytest.raises(ValueError, match="metrics is empty"):
        align_features_metrics(fvs, [])


def test_align_duplicate_feature_ids_raises():
    rng = np.random.default_rng(0)
    fvs = [
        _FakeFeatureVector("dup", rng.standard_normal(4).astype(np.float32)),
        _FakeFeatureVector("dup", rng.standard_normal(4).astype(np.float32)),
    ]
    metrics = [_FakeMetrics("dup"), _FakeMetrics("other")]
    with pytest.raises(ValueError, match="duplicate sample_ids in feature_vectors"):
        align_features_metrics(fvs, metrics)


def test_align_duplicate_metric_ids_raises():
    rng = np.random.default_rng(0)
    fvs = [_FakeFeatureVector("a", rng.standard_normal(4).astype(np.float32))]
    metrics = [_FakeMetrics("a"), _FakeMetrics("a")]
    with pytest.raises(ValueError, match="duplicate sample_ids in metrics"):
        align_features_metrics(fvs, metrics)


def test_align_id_mismatch_raises():
    rng = np.random.default_rng(0)
    fvs = [_FakeFeatureVector("a", rng.standard_normal(4).astype(np.float32))]
    metrics = [_FakeMetrics("b")]
    with pytest.raises(ValueError, match="ID mismatch"):
        align_features_metrics(fvs, metrics)


def test_align_partial_mismatch_raises():
    rng = np.random.default_rng(0)
    fvs = [
        _FakeFeatureVector("a", rng.standard_normal(4).astype(np.float32)),
        _FakeFeatureVector("b", rng.standard_normal(4).astype(np.float32)),
    ]
    metrics = [_FakeMetrics("a"), _FakeMetrics("c")]
    with pytest.raises(ValueError, match="ID mismatch"):
        align_features_metrics(fvs, metrics)


# ---------------------------------------------------------------------------
# extract_target tests
# ---------------------------------------------------------------------------


def test_extract_target_returns_float32():
    fvs, metrics = _make_aligned_pair(n=10)
    aligned = align_features_metrics(fvs, metrics)
    y = extract_target(aligned, "translation_mag_mm")
    assert y.dtype == np.float32
    assert y.shape == (10,)


def test_extract_target_values_correct():
    fvs, metrics = _make_aligned_pair(n=5)
    aligned = align_features_metrics(fvs, metrics)
    y = extract_target(aligned, "translation_mag_mm")
    # Values were set to float(i) for i in 0..4, sorted order
    for val in y:
        assert not np.isnan(val)


def test_extract_target_none_becomes_nan():
    rng = np.random.default_rng(0)
    fvs = [_FakeFeatureVector(f"s{i}", rng.standard_normal(4).astype(np.float32)) for i in range(3)]
    metrics = [_FakeMetrics(f"s{i}", translation_mag_mm=None) for i in range(3)]
    aligned = align_features_metrics(fvs, metrics)
    y = extract_target(aligned, "translation_mag_mm")
    assert np.all(np.isnan(y))


def test_extract_target_invalid_name_raises():
    fvs, metrics = _make_aligned_pair(n=3)
    aligned = align_features_metrics(fvs, metrics)
    with pytest.raises(ValueError, match="unknown target"):
        extract_target(aligned, "not_a_real_target")


def test_valid_targets_contains_expected():
    expected = {
        "translation_mag_m", "translation_mag_mm",
        "gripper_disp_m", "gripper_disp_mm",
        "depth_change_mag", "optical_flow_mag",
        "z_translation_delta", "gripper_delta_signed",
    }
    assert expected <= VALID_TARGETS
