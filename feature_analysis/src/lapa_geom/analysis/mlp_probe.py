"""MLP probe analyser and ProbeBundle convenience function."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from lapa_geom.analysis.schemas import ProbeBundle, ProbeResult


class MLPProbeAnalyzer:
    """Fit a single-hidden-layer MLP regression probe and report R2 / MAE."""

    def compute(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        test_frac: float = 0.2,
        seed: int = 42,
        standardize: bool = True,
        hidden_layer_sizes: tuple[int, ...] = (64,),
        max_iter: int = 500,
        target_name: str = "",
        model_type: str = "",
        embed_mode: str = "",
        seq_mode: str = "",
    ) -> ProbeResult:
        """Fit the MLP probe and return evaluation metrics.

        Uses the same train/test split seed as :class:`LinearProbeAnalyzer` so
        results are directly comparable.

        Args:
            X:                  Feature matrix, shape (n_samples, feature_dim).
            y:                  Target vector, shape (n_samples,). NaN rows are dropped.
            test_frac:          Fraction for the test split.
            seed:               Random seed.
            standardize:        If True, Z-score normalise X.
            hidden_layer_sizes: Tuple of hidden layer sizes.
            max_iter:           Maximum MLP training iterations.
            target_name:        Metadata.
            model_type:         Metadata.
            embed_mode:         Metadata.
            seq_mode:           Metadata.

        Returns:
            :class:`~lapa_geom.analysis.schemas.ProbeResult` with probe_type='mlp'.

        Raises:
            ValueError: If fewer than 4 valid samples remain.
        """
        valid_mask = np.isfinite(y)
        X_v = X[valid_mask].astype(np.float64)
        y_v = y[valid_mask].astype(np.float64)

        if len(X_v) < 4:
            raise ValueError(
                "MLPProbeAnalyzer.compute: fewer than 4 valid samples after NaN filtering."
            )

        X_tr, X_te, y_tr, y_te = train_test_split(
            X_v, y_v, test_size=test_frac, random_state=seed
        )

        if standardize:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)

        model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=max_iter,
            random_state=seed,
        )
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
            probe_type="mlp",
        )


def run_probe_bundle(
    X: np.ndarray,
    y: np.ndarray,
    *,
    test_frac: float = 0.2,
    seed: int = 42,
    standardize: bool = True,
    ridge_alpha: float = 1.0,
    mlp_hidden_dim: int = 64,
    mlp_max_iter: int = 500,
    target_name: str = "",
    model_type: str = "",
    embed_mode: str = "",
    seq_mode: str = "",
) -> ProbeBundle:
    """Fit both Ridge and MLP probes and return a paired :class:`ProbeBundle`.

    The same ``test_frac`` / ``seed`` is used for both probes so they are
    evaluated on identical test sets.
    """
    from lapa_geom.analysis.linear_probe import LinearProbeAnalyzer  # local to avoid circular

    linear = LinearProbeAnalyzer().compute(
        X,
        y,
        test_frac=test_frac,
        seed=seed,
        standardize=standardize,
        alpha=ridge_alpha,
        target_name=target_name,
        model_type=model_type,
        embed_mode=embed_mode,
        seq_mode=seq_mode,
    )

    mlp = MLPProbeAnalyzer().compute(
        X,
        y,
        test_frac=test_frac,
        seed=seed,
        standardize=standardize,
        hidden_layer_sizes=(mlp_hidden_dim,),
        max_iter=mlp_max_iter,
        target_name=target_name,
        model_type=model_type,
        embed_mode=embed_mode,
        seq_mode=seq_mode,
    )

    return ProbeBundle(
        linear=linear,
        mlp=mlp,
        target_name=target_name,
        model_type=model_type,
    )
