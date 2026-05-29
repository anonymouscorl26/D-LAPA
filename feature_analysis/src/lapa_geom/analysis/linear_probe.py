"""Linear (Ridge regression) probe analyser."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from lapa_geom.analysis.schemas import ProbeResult


class LinearProbeAnalyzer:
    """Fit a Ridge regression probe on (X, y) and report R2 / MAE on a held-out split."""

    def compute(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        test_frac: float = 0.2,
        seed: int = 42,
        standardize: bool = True,
        alpha: float = 1.0,
        target_name: str = "",
        model_type: str = "",
        embed_mode: str = "",
        seq_mode: str = "",
    ) -> ProbeResult:
        """Fit the probe and return evaluation metrics.

        Args:
            X:           Feature matrix, shape (n_samples, feature_dim).
            y:           Target vector, shape (n_samples,). NaN rows are dropped.
            test_frac:   Fraction for the test split.
            seed:        Random seed for :func:`~sklearn.model_selection.train_test_split`.
            standardize: If True, Z-score normalise X using training statistics.
            alpha:       Ridge regularisation strength.
            target_name: Metadata.
            model_type:  Metadata.
            embed_mode:  Metadata.
            seq_mode:    Metadata.

        Returns:
            :class:`~lapa_geom.analysis.schemas.ProbeResult`.

        Raises:
            ValueError: If fewer than 4 valid samples remain after NaN filtering.
        """
        valid_mask = np.isfinite(y)
        X_v = X[valid_mask].astype(np.float64)
        y_v = y[valid_mask].astype(np.float64)

        if len(X_v) < 4:
            raise ValueError(
                "LinearProbeAnalyzer.compute: fewer than 4 valid samples after NaN filtering."
            )

        X_tr, X_te, y_tr, y_te = train_test_split(
            X_v, y_v, test_size=test_frac, random_state=seed
        )

        if standardize:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)

        model = Ridge(alpha=alpha)
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)

        r2 = float(r2_score(y_te, y_pred))
        mae = float(mean_absolute_error(y_te, y_pred))
        baseline_mae = float(mean_absolute_error(y_te, np.full_like(y_te, y_tr.mean())))

        return ProbeResult(
            r2=r2,
            mae=mae,
            baseline_mae=baseline_mae,
            n_train=len(X_tr),
            n_test=len(X_te),
            feature_dim=X.shape[1],
            target_name=target_name,
            model_type=model_type,
            embed_mode=embed_mode,
            seq_mode=seq_mode,
            probe_type="linear",
        )
