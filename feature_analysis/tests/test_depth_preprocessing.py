"""Tests for depth_preprocessing.py (Pass 8).

Covers:
  - encode_d_concat: shape, channel values
  - encode_d_diff: shape, channel semantics
  - encode_d_normal: shape, finiteness on synthetic data
  - Shape mismatch raises ValueError
  - NaN/Inf are sanitised to 0.0
  - apply_depth_encoding dispatcher
  - ENCODING_N_CHANNELS matches actual outputs
"""

from __future__ import annotations

import numpy as np
import pytest

from lapa_geom.config import DepthEncoding
from lapa_geom.features.depth_preprocessing import (
    ENCODING_N_CHANNELS,
    apply_depth_encoding,
    encode_d_concat,
    encode_d_diff,
    encode_d_normal,
)

H, W = 16, 20


def _flat(val: float = 1.0) -> np.ndarray:
    """Uniform depth map."""
    return np.full((H, W), val, dtype=np.float32)


def _ramp() -> np.ndarray:
    """Linearly increasing depth from 0 to 1 along x."""
    base = np.linspace(0.0, 1.0, W, dtype=np.float32)
    return np.tile(base, (H, 1))


# ---------------------------------------------------------------------------
# encode_d_concat
# ---------------------------------------------------------------------------


class TestEncodeDConcat:
    def test_shape(self) -> None:
        out = encode_d_concat(_flat(1.0), _flat(2.0))
        assert out.shape == (2, H, W)

    def test_dtype(self) -> None:
        out = encode_d_concat(_flat(1.0), _flat(2.0))
        assert out.dtype == np.float32

    def test_channel_values(self) -> None:
        a = _flat(3.0)
        b = _flat(5.0)
        out = encode_d_concat(a, b)
        np.testing.assert_allclose(out[0], a)
        np.testing.assert_allclose(out[1], b)

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            encode_d_concat(np.zeros((H, W)), np.zeros((H + 1, W)))

    def test_non_2d_raises(self) -> None:
        with pytest.raises(ValueError):
            encode_d_concat(np.zeros((H, W, 1)), np.zeros((H, W)))

    def test_nan_sanitised(self) -> None:
        a = _flat(1.0)
        a[0, 0] = np.nan
        out = encode_d_concat(a, _flat(2.0))
        assert np.isfinite(out).all()
        assert out[0, 0, 0] == 0.0

    def test_inf_sanitised(self) -> None:
        b = _flat(2.0)
        b[3, 4] = np.inf
        out = encode_d_concat(_flat(1.0), b)
        assert np.isfinite(out).all()


# ---------------------------------------------------------------------------
# encode_d_diff
# ---------------------------------------------------------------------------


class TestEncodeDDiff:
    def test_shape(self) -> None:
        out = encode_d_diff(_flat(1.0), _flat(2.0))
        assert out.shape == (3, H, W)

    def test_channel_0_is_t(self) -> None:
        a = _ramp()
        out = encode_d_diff(a, _flat(0.0))
        np.testing.assert_allclose(out[0], a)

    def test_channel_1_is_t1(self) -> None:
        b = _ramp()
        out = encode_d_diff(_flat(0.0), b)
        np.testing.assert_allclose(out[1], b)

    def test_channel_2_is_diff(self) -> None:
        a = _flat(1.0)
        b = _flat(3.0)
        out = encode_d_diff(a, b)
        expected = b - a
        np.testing.assert_allclose(out[2], expected)

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            encode_d_diff(np.zeros((H, W)), np.zeros((H, W + 2)))

    def test_nan_sanitised(self) -> None:
        a = _flat(1.0)
        a[2, 2] = np.nan
        out = encode_d_diff(a, _flat(1.0))
        assert np.isfinite(out).all()


# ---------------------------------------------------------------------------
# encode_d_normal
# ---------------------------------------------------------------------------


class TestEncodeDNormal:
    def test_shape(self) -> None:
        out = encode_d_normal(_ramp(), _ramp())
        assert out.shape == (6, H, W)

    def test_dtype(self) -> None:
        out = encode_d_normal(_ramp(), _ramp())
        assert out.dtype == np.float32

    def test_all_finite(self) -> None:
        out = encode_d_normal(_ramp(), _flat(1.0))
        assert np.isfinite(out).all()

    def test_flat_depth_nz_is_one(self) -> None:
        """For a flat depth map, nz component should be 1.0 everywhere."""
        out = encode_d_normal(_flat(1.0), _flat(2.0))
        # nz = channels 2 (t) and 5 (t1) → should be 1.0 for flat plane
        np.testing.assert_allclose(out[2], np.ones((H, W), dtype=np.float32), atol=1e-5)
        np.testing.assert_allclose(out[5], np.ones((H, W), dtype=np.float32), atol=1e-5)

    def test_nan_sanitised(self) -> None:
        a = _ramp().copy()
        a[0, 0] = np.nan
        out = encode_d_normal(a, _ramp())
        assert np.isfinite(out).all()

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            encode_d_normal(np.zeros((H, W)), np.zeros((H, W + 1)))


# ---------------------------------------------------------------------------
# apply_depth_encoding dispatcher
# ---------------------------------------------------------------------------


class TestApplyDepthEncoding:
    def test_d_concat(self) -> None:
        out = apply_depth_encoding(_flat(1.0), _flat(2.0), DepthEncoding.D_CONCAT)
        assert out.shape == (2, H, W)

    def test_d_diff(self) -> None:
        out = apply_depth_encoding(_flat(1.0), _flat(2.0), DepthEncoding.D_DIFF)
        assert out.shape == (3, H, W)

    def test_d_normal(self) -> None:
        out = apply_depth_encoding(_flat(1.0), _flat(2.0), DepthEncoding.D_NORMAL)
        assert out.shape == (6, H, W)


# ---------------------------------------------------------------------------
# ENCODING_N_CHANNELS consistency
# ---------------------------------------------------------------------------


class TestEncodingNChannels:
    def test_concat_matches(self) -> None:
        out = encode_d_concat(_flat(), _flat())
        assert out.shape[0] == ENCODING_N_CHANNELS[DepthEncoding.D_CONCAT]

    def test_diff_matches(self) -> None:
        out = encode_d_diff(_flat(), _flat())
        assert out.shape[0] == ENCODING_N_CHANNELS[DepthEncoding.D_DIFF]

    def test_normal_matches(self) -> None:
        out = encode_d_normal(_flat(), _flat())
        assert out.shape[0] == ENCODING_N_CHANNELS[DepthEncoding.D_NORMAL]

    def test_all_encodings_covered(self) -> None:
        assert set(ENCODING_N_CHANNELS.keys()) == set(DepthEncoding)
