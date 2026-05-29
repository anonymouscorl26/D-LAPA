"""Tests for LinearProbeAnalyzer on synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

from lapa_geom.analysis.linear_probe import LinearProbeAnalyzer


def _make_data(
    n_samples: int = 200,
    feature_dim: int = 16,
    seed: int = 0,
    signal_strength: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, feature_dim))
    # y is a linear combination of the first two features + noise
    y = (signal_strength * (X[:, 0] - X[:, 1]) + rng.standard_normal(n_samples) * 0.2)
    return X.astype(np.float32), y.astype(np.float32)


def test_linear_probe_r2_positive_on_correlated_data():
    X, y = _make_data()
    result = LinearProbeAnalyzer().compute(X, y)
    assert result.r2 > 0.5


def test_linear_probe_r2_low_on_noise():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((200, 8)).astype(np.float32)
    y = rng.standard_normal(200).astype(np.float32)
    result = LinearProbeAnalyzer().compute(X, y)
    # May be slightly negative or near zero
    assert result.r2 < 0.3


def test_linear_probe_result_fields():
    X, y = _make_data()
    result = LinearProbeAnalyzer().compute(
        X, y,
        test_frac=0.2,
        seed=42,
        alpha=1.0,
        target_name="translation_mag_mm",
        model_type="lapa_rgb",
        embed_mode="post_vq",
        seq_mode="per_step",
    )
    assert result.probe_type == "linear"
    assert result.target_name == "translation_mag_mm"
    assert result.feature_dim == 16
    assert result.n_train > result.n_test
    assert result.baseline_mae > 0


def test_linear_probe_mae_less_than_baseline():
    X, y = _make_data(signal_strength=5.0)
    result = LinearProbeAnalyzer().compute(X, y)
    assert result.mae <= result.baseline_mae


def test_linear_probe_standardize_false():
    X, y = _make_data()
    result = LinearProbeAnalyzer().compute(X, y, standardize=False)
    assert isinstance(result.r2, float)


def test_linear_probe_nan_rows_dropped():
    X, y = _make_data(n_samples=100)
    y[0] = float("nan")
    y[50] = float("nan")
    result = LinearProbeAnalyzer().compute(X, y)
    assert result.n_train + result.n_test == 98


def test_linear_probe_too_few_samples_raises():
    X = np.ones((3, 4), dtype=np.float32)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    with pytest.raises(ValueError, match="fewer than 4"):
        LinearProbeAnalyzer().compute(X, y)


def test_linear_probe_json_roundtrip():
    X, y = _make_data()
    result = LinearProbeAnalyzer().compute(X, y)
    from lapa_geom.analysis.schemas import ProbeResult
    restored = ProbeResult(**result.model_dump())
    assert restored.r2 == pytest.approx(result.r2)


def test_linear_probe_deterministic_with_same_seed():
    X, y = _make_data()
    r1 = LinearProbeAnalyzer().compute(X, y, seed=0)
    r2 = LinearProbeAnalyzer().compute(X, y, seed=0)
    assert r1.r2 == pytest.approx(r2.r2)


def test_linear_probe_different_seeds_may_differ():
    X, y = _make_data()
    r1 = LinearProbeAnalyzer().compute(X, y, seed=0)
    r2 = LinearProbeAnalyzer().compute(X, y, seed=99)
    # Not guaranteed to differ but extremely unlikely to be exactly equal on a random split
    # We just verify both complete without error
    assert isinstance(r1.r2, float)
    assert isinstance(r2.r2, float)
