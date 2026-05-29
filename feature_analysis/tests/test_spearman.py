"""Tests for SpearmanAnalyzer on synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

from lapa_geom.analysis.spearman import SpearmanAnalyzer


def _make_data(
    n_samples: int = 100,
    feature_dim: int = 8,
    n_trajectories: int = 5,
    seed: int = 0,
    correlated: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Generate synthetic (X, y, traj_ids, sample_ids)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, feature_dim))
    if correlated:
        # y is the L2 norm of X plus small noise → strong positive correlation
        y = np.linalg.norm(X, axis=1) + rng.standard_normal(n_samples) * 0.1
    else:
        y = rng.standard_normal(n_samples)

    per_traj = n_samples // n_trajectories
    traj_ids = [f"traj_{i // per_traj}" for i in range(n_samples)]
    sample_ids = [f"s{i:04d}" for i in range(n_samples)]
    return X, y.astype(np.float32), traj_ids, sample_ids


def test_spearman_correlated_has_high_rho():
    X, y, traj_ids, sample_ids = _make_data(correlated=True)
    result = SpearmanAnalyzer().compute(X, y, traj_ids, sample_ids, min_steps=4)
    assert result.global_rho > 0.5
    assert result.mean_trajectory_rho > 0.3


def test_spearman_uncorrelated_has_low_rho():
    X, y, traj_ids, sample_ids = _make_data(correlated=False, seed=99)
    result = SpearmanAnalyzer().compute(X, y, traj_ids, sample_ids, min_steps=4)
    assert abs(result.global_rho) < 0.5


def test_spearman_result_fields():
    X, y, traj_ids, sample_ids = _make_data()
    result = SpearmanAnalyzer().compute(
        X, y, traj_ids, sample_ids, min_steps=4,
        target_name="depth", model_type="m", embed_mode="e", seq_mode="s"
    )
    assert result.target_name == "depth"
    assert result.model_type == "m"
    assert result.min_steps_used == 4
    assert result.n_trajectories >= 1
    assert result.std_trajectory_rho >= 0.0


def test_spearman_per_trajectory_rhos_dict_populated():
    X, y, traj_ids, sample_ids = _make_data(n_trajectories=3)
    result = SpearmanAnalyzer().compute(X, y, traj_ids, sample_ids, min_steps=4)
    assert len(result.per_trajectory_rhos) >= 1
    for traj_id, (rho, p) in result.per_trajectory_rhos.items():
        assert isinstance(rho, float)
        assert 0.0 <= p <= 1.0


def test_spearman_skips_short_trajectories():
    rng = np.random.default_rng(0)
    # Two trajectories: one with 10 steps (passes), one with 2 steps (fails min_steps=4)
    n = 12
    X = rng.standard_normal((n, 4))
    y = np.linalg.norm(X, axis=1).astype(np.float32)
    traj_ids = ["long"] * 10 + ["short"] * 2
    sample_ids = [f"s{i}" for i in range(n)]
    result = SpearmanAnalyzer().compute(X, y, traj_ids, sample_ids, min_steps=4)
    assert "long" in result.per_trajectory_rhos
    assert "short" not in result.per_trajectory_rhos
    assert result.n_trajectories == 1


def test_spearman_no_valid_trajectories_raises():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((6, 4))
    y = rng.standard_normal(6).astype(np.float32)
    traj_ids = ["traj0"] * 3 + ["traj1"] * 3
    sample_ids = [f"s{i}" for i in range(6)]
    with pytest.raises(ValueError, match="no trajectories"):
        SpearmanAnalyzer().compute(X, y, traj_ids, sample_ids, min_steps=10)


def test_spearman_nan_in_y_filtered():
    X, y, traj_ids, sample_ids = _make_data(n_samples=80, n_trajectories=4)
    y[5] = float("nan")
    y[20] = float("nan")
    result = SpearmanAnalyzer().compute(X, y, traj_ids, sample_ids, min_steps=4)
    assert result.n_trajectories >= 1


def test_spearman_single_trajectory_pool_treated_as_global():
    rng = np.random.default_rng(0)
    n = 50
    X = rng.standard_normal((n, 4))
    y = (np.linalg.norm(X, axis=1) + rng.standard_normal(n) * 0.2).astype(np.float32)
    traj_ids = ["only"] * n
    sample_ids = [f"s{i}" for i in range(n)]
    result = SpearmanAnalyzer().compute(X, y, traj_ids, sample_ids, min_steps=4)
    assert result.n_trajectories == 1
    assert result.mean_trajectory_rho == pytest.approx(result.median_trajectory_rho, abs=1e-9)


def test_spearman_json_roundtrip():
    X, y, traj_ids, sample_ids = _make_data()
    result = SpearmanAnalyzer().compute(X, y, traj_ids, sample_ids)
    from lapa_geom.analysis.schemas import SpearmanResult
    restored = SpearmanResult(**result.model_dump())
    assert restored.global_rho == pytest.approx(result.global_rho)
