"""Tests for RSAAnalyzer on synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

from lapa_geom.analysis.rsa import RSAAnalyzer
from lapa_geom.analysis.schemas import RSAResult


# ---------------------------------------------------------------------------
# Synthetic helpers
# ---------------------------------------------------------------------------


def _make_correlated(n: int = 100, feature_dim: int = 8, seed: int = 0):
    """Pairwise X distances strongly correlate with |Δy| (fixed-direction embedding)."""
    rng = np.random.default_rng(seed)
    y = rng.uniform(0, 10, size=n)
    direction = np.ones(feature_dim) / np.sqrt(feature_dim)
    # X[i] = y[i] * direction + tiny noise → dist(X_i, X_j) ≈ |y_i - y_j|
    X = y[:, None] * direction + rng.standard_normal((n, feature_dim)) * 0.05
    return X.astype(np.float64), y.astype(np.float64)


def _make_uncorrelated(n: int = 100, feature_dim: int = 8, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, feature_dim))
    y = rng.standard_normal(n)
    return X.astype(np.float64), y.astype(np.float64)


# ---------------------------------------------------------------------------
# Basic correctness
# ---------------------------------------------------------------------------


def test_rsa_correlated_positive():
    X, y = _make_correlated()
    result = RSAAnalyzer().compute(X, y, subsample_size=None, target_name="trans")
    assert result.rsa_score > 0.2, "Correlated data should give RSA > 0.2"


def test_rsa_correlated_higher_than_uncorrelated():
    X_c, y_c = _make_correlated(seed=0)
    X_u, y_u = _make_uncorrelated(seed=1)
    r_c = RSAAnalyzer().compute(X_c, y_c, subsample_size=None, seed=0)
    r_u = RSAAnalyzer().compute(X_u, y_u, subsample_size=None, seed=0)
    assert r_c.rsa_score > r_u.rsa_score


def test_rsa_result_type():
    X, y = _make_correlated()
    result = RSAAnalyzer().compute(X, y, subsample_size=None)
    assert isinstance(result, RSAResult)


def test_rsa_n_pairs_correct():
    n = 20
    X, y = _make_correlated(n=n)
    result = RSAAnalyzer().compute(X, y, subsample_size=None)
    expected_pairs = n * (n - 1) // 2
    assert result.n_pairs == expected_pairs


# ---------------------------------------------------------------------------
# supplementary flag
# ---------------------------------------------------------------------------


def test_rsa_supplementary_flag_is_true():
    X, y = _make_correlated()
    result = RSAAnalyzer().compute(X, y, subsample_size=None)
    assert result.supplementary is True


def test_rsa_supplementary_serialised():
    X, y = _make_correlated()
    result = RSAAnalyzer().compute(X, y, subsample_size=None)
    d = result.model_dump()
    assert d["supplementary"] is True


# ---------------------------------------------------------------------------
# Metadata fields
# ---------------------------------------------------------------------------


def test_rsa_metadata_forwarded():
    X, y = _make_correlated()
    result = RSAAnalyzer().compute(
        X, y,
        subsample_size=None,
        target_name="translation_mag_mm",
        model_type="lapa_rgb",
        embed_mode="post_vq",
        seq_mode="per_step",
    )
    assert result.target_name == "translation_mag_mm"
    assert result.model_type == "lapa_rgb"
    assert result.embed_mode == "post_vq"
    assert result.seq_mode == "per_step"


def test_rsa_metric_fields():
    X, y = _make_correlated()
    result = RSAAnalyzer().compute(
        X, y,
        subsample_size=None,
        feature_metric="euclidean",
        target_metric="euclidean",
    )
    assert result.feature_distance_metric == "euclidean"
    assert result.target_distance_metric == "euclidean"


# ---------------------------------------------------------------------------
# Subsampling
# ---------------------------------------------------------------------------


def test_rsa_subsampling_reduces_n_pairs():
    n = 100
    sub = 30
    X, y = _make_correlated(n=n)
    result = RSAAnalyzer().compute(X, y, subsample_size=sub)
    expected_max_pairs = sub * (sub - 1) // 2
    assert result.n_pairs <= expected_max_pairs
    assert result.subsample_size == sub


def test_rsa_no_subsample_when_size_exceeds_n():
    n = 20
    X, y = _make_correlated(n=n)
    result = RSAAnalyzer().compute(X, y, subsample_size=1000)
    assert result.n_pairs == n * (n - 1) // 2
    assert result.subsample_size is None


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_rsa_too_few_samples_raises():
    X = np.ones((2, 4))
    y = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="3 samples"):
        RSAAnalyzer().compute(X, y, subsample_size=None)


def test_rsa_too_few_after_subsample_raises():
    X = np.ones((5, 4))
    y = np.arange(5, dtype=float)
    with pytest.raises(ValueError):
        RSAAnalyzer().compute(X, y, subsample_size=2)


# ---------------------------------------------------------------------------
# JSON round-trip
# ---------------------------------------------------------------------------


def test_rsa_json_roundtrip():
    X, y = _make_correlated()
    result = RSAAnalyzer().compute(X, y, subsample_size=None, target_name="t")
    d = result.model_dump()
    r2 = RSAResult(**d)
    assert r2.rsa_score == pytest.approx(result.rsa_score)
    assert r2.supplementary is True
