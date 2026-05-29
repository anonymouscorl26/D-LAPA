"""Tests for UMAPAnalyzer on synthetic data."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest

from lapa_geom.analysis.schemas import UMAPResult
from lapa_geom.analysis.umap_vis import UMAPAnalyzer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_data(n: int = 60, feature_dim: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, feature_dim)).astype(np.float64)
    y = rng.uniform(0, 10, size=n).astype(np.float64)
    sample_ids = [f"s{i:04d}" for i in range(n)]
    trajectory_ids = [f"traj_{i // 10}" for i in range(n)]
    return X, y, sample_ids, trajectory_ids


# ---------------------------------------------------------------------------
# Basic shape and type
# ---------------------------------------------------------------------------


def test_umap_returns_result_and_rows():
    X, y, sids, tids = _make_data()
    result, rows = UMAPAnalyzer().compute(
        X, y,
        trajectory_ids=tids,
        sample_ids=sids,
        target_name="translation_mag_mm",
        random_state=42,
    )
    assert isinstance(result, UMAPResult)
    assert isinstance(rows, list)


def test_umap_coordinate_rows_shape():
    X, y, sids, tids = _make_data(n=60)
    _, rows = UMAPAnalyzer().compute(X, y, trajectory_ids=tids, sample_ids=sids)
    assert len(rows) == 60
    assert "umap_x" in rows[0]
    assert "umap_y" in rows[0]


def test_umap_result_fields():
    X, y, sids, tids = _make_data(n=40)
    result, _ = UMAPAnalyzer().compute(
        X, y,
        trajectory_ids=tids,
        sample_ids=sids,
        target_name="trans",
        model_type="lapa_rgb",
        embed_mode="post_vq",
        seq_mode="per_step",
        n_neighbors=10,
        min_dist=0.05,
        metric="euclidean",
        random_state=7,
    )
    assert result.n_samples == 40
    assert result.feature_dim == 8
    assert result.n_neighbors == 10
    assert result.min_dist == pytest.approx(0.05)
    assert result.metric == "euclidean"
    assert result.random_state == 7
    assert result.target_name == "trans"
    assert result.model_type == "lapa_rgb"


def test_umap_csv_columns():
    X, y, sids, tids = _make_data(n=40)
    _, rows = UMAPAnalyzer().compute(X, y, trajectory_ids=tids, sample_ids=sids)
    expected_cols = {
        "sample_id", "umap_x", "umap_y", "target_value", "target_name",
        "model_type", "embed_mode", "seq_mode", "trajectory_id", "action_label",
    }
    assert expected_cols == set(rows[0].keys())


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_umap_deterministic_same_seed():
    X, y, sids, tids = _make_data(n=50)
    _, rows1 = UMAPAnalyzer().compute(X, y, trajectory_ids=tids, sample_ids=sids, random_state=42)
    _, rows2 = UMAPAnalyzer().compute(X, y, trajectory_ids=tids, sample_ids=sids, random_state=42)
    for r1, r2 in zip(rows1, rows2):
        assert r1["umap_x"] == pytest.approx(r2["umap_x"], abs=1e-5)
        assert r1["umap_y"] == pytest.approx(r2["umap_y"], abs=1e-5)


# ---------------------------------------------------------------------------
# Subsampling
# ---------------------------------------------------------------------------


def test_umap_subsampling_reduces_rows():
    X, y, sids, tids = _make_data(n=80)
    result, rows = UMAPAnalyzer().compute(
        X, y, trajectory_ids=tids, sample_ids=sids,
        subsample_size=30, random_state=0,
    )
    assert result.n_samples == 30
    assert len(rows) == 30


def test_umap_no_subsample_when_larger_than_n():
    n = 40
    X, y, sids, tids = _make_data(n=n)
    result, rows = UMAPAnalyzer().compute(
        X, y, trajectory_ids=tids, sample_ids=sids,
        subsample_size=1000,
    )
    assert result.n_samples == n


# ---------------------------------------------------------------------------
# Optional arguments
# ---------------------------------------------------------------------------


def test_umap_no_y_provided():
    X, _, sids, tids = _make_data(n=40)
    result, rows = UMAPAnalyzer().compute(X, trajectory_ids=tids, sample_ids=sids)
    for row in rows:
        assert row["target_value"] is None


def test_umap_action_labels_forwarded():
    X, y, sids, tids = _make_data(n=20)
    labels = [f"act_{i}" for i in range(20)]
    _, rows = UMAPAnalyzer().compute(
        X, y, trajectory_ids=tids, sample_ids=sids, action_labels=labels,
    )
    assert rows[0]["action_label"] == "act_0"


def test_umap_sample_id_in_rows():
    X, y, sids, tids = _make_data(n=20)
    _, rows = UMAPAnalyzer().compute(X, y, trajectory_ids=tids, sample_ids=sids)
    row_sids = {r["sample_id"] for r in rows}
    assert row_sids.issubset(set(sids))


# ---------------------------------------------------------------------------
# Missing dependency raises clearly
# ---------------------------------------------------------------------------


def test_umap_missing_import_raises_import_error():
    with patch.dict(sys.modules, {"umap": None}):
        with pytest.raises(ImportError, match="umap-learn"):
            UMAPAnalyzer().compute(
                np.zeros((20, 4)), trajectory_ids=["t"] * 20, sample_ids=[str(i) for i in range(20)]
            )


def test_umap_missing_import_message_contains_install_hint():
    with patch.dict(sys.modules, {"umap": None}):
        with pytest.raises(ImportError, match="uv pip install umap-learn"):
            UMAPAnalyzer().compute(
                np.zeros((20, 4)), trajectory_ids=["t"] * 20, sample_ids=[str(i) for i in range(20)]
            )


# ---------------------------------------------------------------------------
# Too few samples after NaN filtering
# ---------------------------------------------------------------------------


def test_umap_too_few_finite_rows_raises():
    n = 3
    X = np.full((n, 4), np.nan)
    y = np.ones(n)
    with pytest.raises(ValueError, match="4 finite rows"):
        UMAPAnalyzer().compute(
            X, y, trajectory_ids=["t"] * n, sample_ids=[str(i) for i in range(n)]
        )


# ---------------------------------------------------------------------------
# JSON round-trip
# ---------------------------------------------------------------------------


def test_umap_result_json_roundtrip():
    X, y, sids, tids = _make_data(n=40)
    result, _ = UMAPAnalyzer().compute(X, y, trajectory_ids=tids, sample_ids=sids)
    d = result.model_dump()
    r2 = UMAPResult(**d)
    assert r2.n_samples == result.n_samples
    assert r2.feature_dim == result.feature_dim
