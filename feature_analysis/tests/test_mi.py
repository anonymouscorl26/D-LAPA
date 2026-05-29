"""Tests for MIAnalyzer on synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

from lapa_geom.analysis.mi import MIAnalyzer


def _make_correlated(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 4)).astype(np.float32)
    y = (X[:, 0] + rng.standard_normal(n) * 0.1).astype(np.float32)
    return X, y


def _make_uncorrelated(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 4)).astype(np.float32)
    y = rng.standard_normal(n).astype(np.float32)
    return X, y


# ---------------------------------------------------------------------------
# continuous_embedding mode
# ---------------------------------------------------------------------------


def test_mi_continuous_correlated_positive():
    X, y = _make_correlated()
    result = MIAnalyzer().compute(X, y, mode="continuous_embedding")
    assert result.mi_bits > 0
    assert result.mode == "continuous_embedding"
    assert result.n_bins is None


def test_mi_continuous_uncorrelated_lower():
    X_corr, y_corr = _make_correlated()
    X_rand, y_rand = _make_uncorrelated()
    r_corr = MIAnalyzer().compute(X_corr, y_corr, mode="continuous_embedding")
    r_rand = MIAnalyzer().compute(X_rand, y_rand, mode="continuous_embedding")
    # Correlated should have higher MI
    assert r_corr.mi_bits >= r_rand.mi_bits


def test_mi_continuous_result_fields():
    X, y = _make_correlated()
    result = MIAnalyzer().compute(
        X, y, mode="continuous_embedding",
        target_name="depth", model_type="lapa_rgb", embed_mode="post_vq"
    )
    assert result.target_name == "depth"
    assert result.model_type == "lapa_rgb"


# ---------------------------------------------------------------------------
# token_identity mode
# ---------------------------------------------------------------------------


def test_mi_token_identity_1d_tokens():
    rng = np.random.default_rng(0)
    n = 200
    tokens = rng.integers(0, 16, size=n).astype(np.int64)
    # y correlated with token value
    y = (tokens * 0.5 + rng.standard_normal(n) * 0.1).astype(np.float32)
    result = MIAnalyzer().compute(tokens, y, mode="token_identity", n_bins=4)
    assert result.mi_bits > 0
    assert result.n_bins == 4
    assert result.mode == "token_identity"


def test_mi_token_identity_2d_softmax_input():
    """X is a 2-D softmax-like array; argmax is taken to get token IDs."""
    rng = np.random.default_rng(1)
    n = 200
    logits = rng.standard_normal((n, 16)).astype(np.float32)
    # Make token 0 dominant for first half, token 15 for second half
    logits[:100, 0] += 3.0
    logits[100:, 15] += 3.0
    y = np.concatenate([
        rng.standard_normal(100) * 0.5,
        rng.standard_normal(100) * 0.5 + 2.0,
    ]).astype(np.float32)
    result = MIAnalyzer().compute(logits, y, mode="token_identity", n_bins=4)
    assert isinstance(result.mi_bits, float)
    assert result.mi_bits >= 0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_mi_unknown_mode_raises():
    X, y = _make_correlated()
    with pytest.raises(ValueError, match="unknown mode"):
        MIAnalyzer().compute(X, y, mode="bad_mode")


def test_mi_too_few_samples_raises():
    X = np.ones((3, 4), dtype=np.float32)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    with pytest.raises(ValueError, match="fewer than 4"):
        MIAnalyzer().compute(X, y)


def test_mi_nan_rows_dropped():
    X, y = _make_correlated(n=100)
    y[5] = float("nan")
    y[50] = float("nan")
    result = MIAnalyzer().compute(X, y, mode="continuous_embedding")
    assert isinstance(result.mi_bits, float)


def test_mi_json_roundtrip():
    X, y = _make_correlated()
    result = MIAnalyzer().compute(X, y, mode="continuous_embedding", target_name="x")
    from lapa_geom.analysis.schemas import MIResult
    restored = MIResult(**result.model_dump())
    assert restored.mi_bits == pytest.approx(result.mi_bits)
