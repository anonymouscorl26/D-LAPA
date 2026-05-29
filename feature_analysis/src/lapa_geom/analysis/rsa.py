"""Representational Similarity Analysis (RSA) — supplementary structural comparison.

RSA measures whether the geometry of the feature space mirrors the geometry of
the target space.  It is provided as a *supplementary* diagnostic and is NOT
used as a primary decision metric in the D-LAPA evaluation.

For primary quantitative results, use the linear probe (R²) and Spearman rho.

References
----------
Kriegeskorte, N., Mur, M. & Bandettini, P. (2008).  Representational
similarity analysis – connecting the branches of systems neuroscience.
*Frontiers in Systems Neuroscience*, 2, 4.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr

from lapa_geom.analysis.schemas import RSAResult


class RSAAnalyzer:
    """Compute RSA between feature and target distance matrices.

    RSA is marked ``supplementary=True`` in the result schema to document
    clearly that it is NOT the primary analysis.

    Usage::

        analyzer = RSAAnalyzer()
        result = analyzer.compute(X, y, target_name="translation_mag_mm")

    Raises:
        ValueError: If fewer than 3 samples remain after subsampling.
    """

    def compute(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        subsample_size: Optional[int] = 2000,
        feature_metric: str = "euclidean",
        target_metric: str = "euclidean",
        seed: int = 42,
        target_name: str = "",
        model_type: str = "",
        embed_mode: str = "",
        seq_mode: str = "",
    ) -> RSAResult:
        """Compute RDM-to-RDM Spearman correlation (RSA score).

        Args:
            X:               Feature matrix, shape (n, d).
            y:               Target values, shape (n,) or (n, k).
                             Scalar targets are reshaped to (n, 1).
            subsample_size:  Randomly sample this many rows before computing
                             pairwise distances.  Set to ``None`` for no limit
                             (caution: O(N²) memory).
            feature_metric:  ``scipy.spatial.distance`` metric for feature RDM.
            target_metric:   ``scipy.spatial.distance`` metric for target RDM.
                             Use ``'cityblock'`` for L1-based comparison.
            seed:            Random seed used for subsampling.
            target_name:     Name of the target variable.
            model_type:      Metadata forwarded to result.
            embed_mode:      Metadata forwarded to result.
            seq_mode:        Metadata forwarded to result.

        Returns:
            :class:`~lapa_geom.analysis.schemas.RSAResult` with
            ``supplementary=True``.

        Raises:
            ValueError: If ``n_samples < 3`` after filtering/subsampling.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 1:
            y = y.reshape(-1, 1)

        n = X.shape[0]
        if n < 3:
            raise ValueError(
                f"RSAAnalyzer.compute: need at least 3 samples, got {n}."
            )

        # --- Subsampling ---
        actual_subsample: Optional[int] = None
        if subsample_size is not None and subsample_size < n:
            rng = np.random.default_rng(seed)
            idx = rng.choice(n, size=subsample_size, replace=False)
            X = X[idx]
            y = y[idx]
            actual_subsample = subsample_size
            n = X.shape[0]

        if n < 3:
            raise ValueError(
                f"RSAAnalyzer.compute: fewer than 3 samples after subsampling ({n})."
            )

        # --- Feature RDM (upper triangle, condensed form) ---
        feat_rdm = pdist(X, metric=feature_metric)

        # --- Target RDM ---
        tgt_rdm = pdist(y, metric=target_metric)

        # --- Spearman correlation between flattened RDMs ---
        rho, p_value = spearmanr(feat_rdm, tgt_rdm)

        n_pairs = len(feat_rdm)

        return RSAResult(
            rsa_score=float(rho),
            p_value=float(p_value),
            n_pairs=n_pairs,
            subsample_size=actual_subsample,
            feature_distance_metric=feature_metric,
            target_distance_metric=target_metric,
            target_name=target_name,
            model_type=model_type,
            embed_mode=embed_mode,
            seq_mode=seq_mode,
            supplementary=True,
        )
