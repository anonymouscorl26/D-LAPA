"""Smoke tests for the refactored DirectionProbeAnalyzer.

Covers:
  - Pre-split path: (X_tr, Y_tr, X_te, Y_te) accepted without internal split.
  - Legacy path: (X, Y) emits DeprecationWarning.
  - Incomplete pre-split inputs raise ValueError.
  - New percentile fields are finite floats.
  - cosine_sim_test is in [-1, 1].
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from lapa_geom.analysis.direction_probe import DirectionProbeAnalyzer
from lapa_geom.analysis.schemas import DirectionProbeResult

RNG = np.random.default_rng(0)


def _random_unit_vectors(n: int) -> np.ndarray:
    """Return (n, 3) array of random unit vectors."""
    v = RNG.standard_normal((n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


N = 100
D = 16
X_ALL = RNG.standard_normal((N, D)).astype(np.float32)
Y_ALL = _random_unit_vectors(N).astype(np.float32)

X_TR = X_ALL[:80]
Y_TR = Y_ALL[:80]
X_TE = X_ALL[80:]
Y_TE = Y_ALL[80:]


class TestPreSplitPath:
    """Tests for the new pre-split (X_tr, Y_tr, X_te, Y_te) API."""

    def test_returns_two_direction_probe_results(self) -> None:
        analyzer = DirectionProbeAnalyzer()
        result = analyzer.compute(X_tr=X_TR, Y_tr=Y_TR, X_te=X_TE, Y_te=Y_TE)

        assert isinstance(result, tuple) and len(result) == 2
        lin, mlp = result
        assert isinstance(lin, DirectionProbeResult)
        assert isinstance(mlp, DirectionProbeResult)

    def test_probe_types_labelled_correctly(self) -> None:
        lin, mlp = DirectionProbeAnalyzer().compute(
            X_tr=X_TR, Y_tr=Y_TR, X_te=X_TE, Y_te=Y_TE
        )
        assert lin.probe_type == "linear"
        assert mlp.probe_type == "mlp"

    def test_all_angular_error_fields_are_finite(self) -> None:
        lin, mlp = DirectionProbeAnalyzer().compute(
            X_tr=X_TR, Y_tr=Y_TR, X_te=X_TE, Y_te=Y_TE
        )
        for result in (lin, mlp):
            assert math.isfinite(result.mean_angular_error_deg_train), "mean train"
            assert math.isfinite(result.mean_angular_error_deg_test), "mean test"
            assert math.isfinite(result.median_angular_error_deg_train), "median train"
            assert math.isfinite(result.median_angular_error_deg_test), "median test"
            assert math.isfinite(result.p90_angular_error_deg_train), "p90 train"
            assert math.isfinite(result.p90_angular_error_deg_test), "p90 test"

    def test_cosine_sim_test_in_valid_range(self) -> None:
        lin, mlp = DirectionProbeAnalyzer().compute(
            X_tr=X_TR, Y_tr=Y_TR, X_te=X_TE, Y_te=Y_TE
        )
        for result in (lin, mlp):
            assert -1.0 <= result.cosine_sim_test <= 1.0

    def test_n_train_n_test_match_input(self) -> None:
        lin, _ = DirectionProbeAnalyzer().compute(
            X_tr=X_TR, Y_tr=Y_TR, X_te=X_TE, Y_te=Y_TE
        )
        assert lin.n_train == len(X_TR)
        assert lin.n_test == len(X_TE)

    def test_percentile_ordering(self) -> None:
        """Median ≤ p90 ≤ 180 for well-posed inputs."""
        lin, mlp = DirectionProbeAnalyzer().compute(
            X_tr=X_TR, Y_tr=Y_TR, X_te=X_TE, Y_te=Y_TE
        )
        for result in (lin, mlp):
            assert result.median_angular_error_deg_test <= result.p90_angular_error_deg_test
            assert result.p90_angular_error_deg_test <= 180.0


class TestLegacyPath:
    """Tests for the legacy (X, Y) API — must emit DeprecationWarning."""

    def test_emits_deprecation_warning(self) -> None:
        analyzer = DirectionProbeAnalyzer()
        with pytest.warns(DeprecationWarning, match="Frame-level split"):
            lin, mlp = analyzer.compute(X_ALL, Y_ALL)

    def test_legacy_returns_two_direction_probe_results(self) -> None:
        analyzer = DirectionProbeAnalyzer()
        with pytest.warns(DeprecationWarning):
            result = analyzer.compute(X_ALL, Y_ALL)
        assert isinstance(result, tuple) and len(result) == 2
        assert all(isinstance(r, DirectionProbeResult) for r in result)


class TestIncompletePreSplitRaisesValueError:
    """Partial pre-split inputs must raise ValueError."""

    def test_only_x_tr_provided(self) -> None:
        with pytest.raises(ValueError, match="incomplete pre-split"):
            DirectionProbeAnalyzer().compute(X_tr=X_TR)

    def test_x_tr_and_y_tr_only(self) -> None:
        with pytest.raises(ValueError, match="incomplete pre-split"):
            DirectionProbeAnalyzer().compute(X_tr=X_TR, Y_tr=Y_TR)

    def test_three_of_four_provided(self) -> None:
        with pytest.raises(ValueError, match="incomplete pre-split"):
            DirectionProbeAnalyzer().compute(X_tr=X_TR, Y_tr=Y_TR, X_te=X_TE)

    def test_error_message_lists_missing_keys(self) -> None:
        """ValueError message should name the missing array."""
        with pytest.raises(ValueError, match="Missing:.*Y_te"):
            DirectionProbeAnalyzer().compute(X_tr=X_TR, Y_tr=Y_TR, X_te=X_TE)


class TestNaNDefaultsForOldResultFiles:
    """DirectionProbeResult constructed without new fields must default to nan."""

    def test_new_fields_default_to_nan(self) -> None:
        result = DirectionProbeResult(
            cosine_sim_train=0.5,
            cosine_sim_test=0.4,
            mean_angular_error_deg_train=60.0,
            mean_angular_error_deg_test=65.0,
            r2_mean_train=0.1,
            r2_mean_test=0.08,
            n_train=80,
            n_test=20,
            feature_dim=16,
        )
        assert math.isnan(result.median_angular_error_deg_train)
        assert math.isnan(result.median_angular_error_deg_test)
        assert math.isnan(result.p90_angular_error_deg_train)
        assert math.isnan(result.p90_angular_error_deg_test)
