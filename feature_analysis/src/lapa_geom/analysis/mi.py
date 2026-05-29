"""Mutual information analyser (token-identity and continuous-embedding modes)."""

from __future__ import annotations

import math

import numpy as np
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from lapa_geom.analysis.schemas import MIResult


_LN2 = math.log(2.0)


class MIAnalyzer:
    """Estimate mutual information between features X and target y.

    Two modes:
        ``token_identity``:
            X is expected to be 1-D integer token indices (or the analyser takes
            the argmax of X along axis-1 to get integer codes).  y is discretised
            into ``n_bins`` equal-frequency bins.
            :func:`sklearn.feature_selection.mutual_info_classif` is then used
            with X as the single feature and the binned y as the class label.

        ``continuous_embedding``:
            X is a continuous feature matrix.  Each column is treated as a
            separate feature and :func:`sklearn.feature_selection.mutual_info_regression`
            is used per column; the mean MI across columns is reported.
            (This is a practical approximation for high-dimensional X.)
    """

    def compute(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        mode: str = "continuous_embedding",
        n_bins: int = 4,
        seed: int = 42,
        target_name: str = "",
        model_type: str = "",
        embed_mode: str = "",
        seq_mode: str = "",
    ) -> MIResult:
        """Estimate MI and return a :class:`~lapa_geom.analysis.schemas.MIResult`.

        Args:
            X:           Feature matrix (n_samples, feature_dim) or 1-D integer array.
            y:           Target vector (n_samples,). NaN samples are dropped.
            mode:        ``'token_identity'`` or ``'continuous_embedding'``.
            n_bins:      Number of equal-frequency bins for y discretisation in
                         ``token_identity`` mode.
            seed:        Random seed forwarded to the sklearn estimator.
            target_name: Metadata.
            model_type:  Metadata.
            embed_mode:  Metadata.

        Returns:
            :class:`~lapa_geom.analysis.schemas.MIResult`.

        Raises:
            ValueError: On unknown ``mode`` or insufficient valid samples.
        """
        if mode not in ("token_identity", "continuous_embedding"):
            raise ValueError(
                f"MIAnalyzer.compute: unknown mode '{mode}'. "
                "Expected 'token_identity' or 'continuous_embedding'."
            )

        # Drop NaN rows in y
        valid_mask = np.isfinite(y)
        X_v = X[valid_mask]
        y_v = y[valid_mask].astype(np.float64)

        if len(X_v) < 4:
            raise ValueError(
                "MIAnalyzer.compute: fewer than 4 valid samples after NaN filtering."
            )

        if mode == "token_identity":
            mi_bits = self._token_identity(X_v, y_v, n_bins=n_bins, seed=seed)
            return MIResult(
                mi_bits=mi_bits,
                mode=mode,
                n_bins=n_bins,
                target_name=target_name,
                model_type=model_type,
                embed_mode=embed_mode,
                seq_mode=seq_mode,
            )
        else:
            mi_bits = self._continuous_embedding(X_v, y_v, seed=seed)
            return MIResult(
                mi_bits=mi_bits,
                mode=mode,
                n_bins=None,
                target_name=target_name,
                model_type=model_type,
                embed_mode=embed_mode,
                seq_mode=seq_mode,
            )

    def _token_identity(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        n_bins: int,
        seed: int,
    ) -> float:
        """Token-identity MI: argmax(X) vs binned y."""
        if X.ndim == 1:
            tokens = X.astype(np.int64)
        else:
            tokens = np.argmax(X, axis=1).astype(np.int64)

        # Discretise y into n_bins equal-frequency bins
        bins = np.percentile(y, np.linspace(0, 100, n_bins + 1))
        bins = np.unique(bins)  # collapse duplicates at boundary
        y_binned = np.digitize(y, bins[1:]).astype(np.int64)

        # sklearn mutual_info_classif expects shape (n_samples, n_features)
        mi_nats_arr = mutual_info_classif(
            tokens.reshape(-1, 1),
            y_binned,
            discrete_features=True,
            random_state=seed,
        )
        mi_nats = float(mi_nats_arr[0])
        return mi_nats / _LN2

    def _continuous_embedding(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        seed: int,
    ) -> float:
        """Continuous-embedding MI: mean MI across feature dimensions."""
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        mi_nats_arr = mutual_info_regression(
            X,
            y,
            random_state=seed,
        )
        mi_nats = float(np.mean(mi_nats_arr))
        return mi_nats / _LN2
