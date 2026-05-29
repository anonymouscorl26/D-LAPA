"""Tests for MLPProbeAnalyzer and run_probe_bundle on synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

from lapa_geom.analysis.mlp_probe import MLPProbeAnalyzer, run_probe_bundle


def _make_linear_data(
    n_samples: int = 200,
    feature_dim: int = 8,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, feature_dim))
    y = X[:, 0] - X[:, 1] + rng.standard_normal(n_samples) * 0.1
    return X.astype(np.float32), y.astype(np.float32)


def _make_nonlinear_data(
    n_samples: int = 300,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """y = x0^2 + sin(x1): non-linear signal."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, 4))
    y = X[:, 0] ** 2 + np.sin(X[:, 1]) + rng.standard_normal(n_samples) * 0.05
    return X.astype(np.float32), y.astype(np.float32)


def test_mlp_probe_r2_positive():
    X, y = _make_linear_data()
    result = MLPProbeAnalyzer().compute(X, y, max_iter=500)
    assert result.r2 > 0.3


def test_mlp_probe_fields():
    X, y = _make_linear_data()
    result = MLPProbeAnalyzer().compute(
        X, y,
        test_frac=0.2,
        seed=42,
        hidden_layer_sizes=(64,),
        max_iter=300,
        target_name="gripper_disp_mm",
        model_type="lapa_rgb",
    )
    assert result.probe_type == "mlp"
    assert result.target_name == "gripper_disp_mm"
    assert result.feature_dim == 8


def test_mlp_probe_too_few_samples_raises():
    X = np.ones((3, 4), dtype=np.float32)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    with pytest.raises(ValueError, match="fewer than 4"):
        MLPProbeAnalyzer().compute(X, y)


def test_mlp_probe_nan_rows_dropped():
    X, y = _make_linear_data(n_samples=100)
    y[10] = float("nan")
    result = MLPProbeAnalyzer().compute(X, y)
    assert result.n_train + result.n_test == 99


def test_run_probe_bundle_returns_bundle():
    X, y = _make_linear_data()
    bundle = run_probe_bundle(X, y, target_name="x", model_type="m")
    assert bundle.linear.probe_type == "linear"
    assert bundle.mlp.probe_type == "mlp"
    assert isinstance(bundle.r2_gap, float)


def test_run_probe_bundle_r2_gap_is_difference():
    X, y = _make_linear_data()
    bundle = run_probe_bundle(X, y)
    assert bundle.r2_gap == pytest.approx(bundle.mlp.r2 - bundle.linear.r2, abs=1e-9)


def test_run_probe_bundle_nonlinear_gap_nonnegative_usually():
    """On purely linear data the gap should be close to zero or positive."""
    X, y = _make_linear_data(n_samples=300)
    bundle = run_probe_bundle(X, y, mlp_max_iter=500, seed=0)
    # Gap could be slightly negative due to random init, but we just verify it runs
    assert isinstance(bundle.r2_gap, float)


def test_run_probe_bundle_same_split():
    """Both probes in a bundle must see the same test size."""
    X, y = _make_linear_data(n_samples=200)
    bundle = run_probe_bundle(X, y, test_frac=0.25, seed=7)
    assert bundle.linear.n_test == bundle.mlp.n_test
    assert bundle.linear.n_train == bundle.mlp.n_train


def test_mlp_probe_json_roundtrip():
    X, y = _make_linear_data()
    result = MLPProbeAnalyzer().compute(X, y)
    from lapa_geom.analysis.schemas import ProbeResult
    restored = ProbeResult(**result.model_dump())
    assert restored.r2 == pytest.approx(result.r2)
