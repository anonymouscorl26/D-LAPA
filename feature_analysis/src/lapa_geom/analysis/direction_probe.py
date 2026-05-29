"""Multi-output probe analyser for 3-D translation direction unit vectors.

The analyser fits Ridge (linear) and MLP regressors on (X, Y) where
Y is an (n, 3) matrix of unit-vector components.  Evaluation uses
cosine similarity and mean angular error rather than R², which is
poorly calibrated for bounded unit-vector targets.

Both probes are returned together so the caller can report the linear /
non-linear gap in cosine-similarity space.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from lapa_geom.analysis.schemas import DirectionProbeResult


def _cosine_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[float, float, float, float]:
    """Compute mean cosine, mean / median / 90th-percentile angular error (degrees).

    Predictions with L2 norm < 1e-2 are treated as collapsed and contribute
    a 90° angular error (cosine 0). The threshold of 1e-2 is chosen because
    a Ridge prediction shorter than 1% of unit length carries no reliable
    directional information.

    Args:
        y_true: Ground-truth unit vectors, shape (n, 3). Assumed normalised.
        y_pred: Predicted vectors, shape (n, 3). Normalised inside this function.

    Returns:
        (mean_cosine_sim, mean_angular_error_deg,
         median_angular_error_deg, p90_angular_error_deg)
    """
    pred_norms = np.linalg.norm(y_pred, axis=1, keepdims=True)  # (n, 1)
    collapsed = (pred_norms < 1e-2).squeeze(axis=1)
    safe_norms = np.where(pred_norms < 1e-2, 1.0, pred_norms)
    y_pred_unit = y_pred / safe_norms
    y_pred_unit[collapsed] = 0.0  # dot product → 0 for collapsed predictions

    cos_per_sample = np.clip((y_true * y_pred_unit).sum(axis=1), -1.0, 1.0)
    angular_errors = np.degrees(np.arccos(cos_per_sample))

    mean_cos = float(cos_per_sample.mean())
    mean_angle_deg = float(angular_errors.mean())
    median_angle_deg = float(np.median(angular_errors))
    p90_angle_deg = float(np.percentile(angular_errors, 90))
    return mean_cos, mean_angle_deg, median_angle_deg, p90_angle_deg


class DirectionProbeAnalyzer:
    """Fit Ridge and MLP probes on (X, Y) where Y is a 3-D unit-vector matrix.

    Usage::

        linear_result, mlp_result = DirectionProbeAnalyzer().compute(X, Y)
    """

    def compute(
        self,
        X: np.ndarray | None = None,
        Y: np.ndarray | None = None,
        *,
        X_tr: np.ndarray | None = None,
        Y_tr: np.ndarray | None = None,
        X_te: np.ndarray | None = None,
        Y_te: np.ndarray | None = None,
        test_frac: float = 0.2,
        seed: int = 42,
        standardize: bool = True,
        alpha: float = 1.0,
        hidden_layer_sizes: tuple[int, ...] = (128,),
        max_iter: int = 500,
        target_name: str = "translation_direction_unit",
        model_type: str = "",
        embed_mode: str = "",
        seq_mode: str = "",
    ) -> tuple[DirectionProbeResult, DirectionProbeResult]:
        """Fit both probes and return (linear_result, mlp_result).

        Accepts either pre-split arrays or a flat (X, Y) pair (legacy).

        Args:
            X:                   Feature matrix, shape (n, D).  NaN rows must
                                 already be removed by the caller.  Used only in
                                 the legacy path when ``X_tr`` / ``X_te`` are
                                 not provided.
            Y:                   Unit-vector targets, shape (n, 3).  NaN rows
                                 must already be removed.  Used only in the
                                 legacy path.
            X_tr:                Pre-split training features, shape (n_tr, D).
            Y_tr:                Pre-split training targets, shape (n_tr, 3).
            X_te:                Pre-split test features, shape (n_te, D).
            Y_te:                Pre-split test targets, shape (n_te, 3).
            test_frac:           Fraction of samples reserved for evaluation
                                 (legacy path only).
            seed:                Random seed for the train/test split and MLP.
            standardize:         Z-score normalise X from training statistics.
            alpha:               Ridge regularisation strength.
            hidden_layer_sizes:  MLP hidden layer sizes (tuple of ints).
            max_iter:            MLP maximum training iterations.
            target_name:         Metadata tag stored in the result.
            model_type:          Metadata tag stored in the result.
            embed_mode:          Metadata tag stored in the result.
            seq_mode:            Metadata tag stored in the result.

        Returns:
            ``(linear_result, mlp_result)`` — both are
            :class:`~lapa_geom.analysis.schemas.DirectionProbeResult`.

        Raises:
            ValueError: If fewer than 4 valid samples are provided, or if the
                pre-split inputs are incomplete (some but not all of
                X_tr / Y_tr / X_te / Y_te supplied).
        """
        # ------------------------------------------------------------------
        # Resolve pre-split vs. legacy path
        # ------------------------------------------------------------------
        pre_split_args = (X_tr, Y_tr, X_te, Y_te)
        n_provided = sum(a is not None for a in pre_split_args)

        if n_provided == 4:
            # Pre-split path — use arrays directly, no internal split.
            X_tr_f64 = X_tr.astype(np.float64)  # type: ignore[union-attr]
            Y_tr_f64 = Y_tr.astype(np.float64)  # type: ignore[union-attr]
            X_te_f64 = X_te.astype(np.float64)  # type: ignore[union-attr]
            Y_te_f64 = Y_te.astype(np.float64)  # type: ignore[union-attr]
            n_valid = len(X_tr_f64) + len(X_te_f64)
            feature_dim = int(X_tr_f64.shape[1])
        elif n_provided == 0:
            # Legacy path — perform an internal frame-level split.
            if X is None or Y is None:
                raise ValueError(
                    "DirectionProbeAnalyzer.compute() requires either (X, Y) or "
                    "all four of (X_tr, Y_tr, X_te, Y_te)."
                )
            warnings.warn(
                "Frame-level split is statistically biased for sequential data; "
                "pass pre-split arrays from a trajectory-aware splitter instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            n_valid = len(X)
            feature_dim = int(X.shape[1])
            X_f64 = X.astype(np.float64)
            Y_f64 = Y.astype(np.float64)
            X_tr_f64, X_te_f64, Y_tr_f64, Y_te_f64 = train_test_split(
                X_f64, Y_f64, test_size=test_frac, random_state=seed
            )
        else:
            names = ("X_tr", "Y_tr", "X_te", "Y_te")
            provided = [n for n, a in zip(names, pre_split_args) if a is not None]
            missing = [n for n, a in zip(names, pre_split_args) if a is None]
            raise ValueError(
                f"DirectionProbeAnalyzer.compute(): incomplete pre-split inputs. "
                f"Provided: {provided}. Missing: {missing}. "
                "Either pass all four of (X_tr, Y_tr, X_te, Y_te), or pass only "
                "(X, Y) for the legacy frame-level split."
            )

        if n_valid < 4:
            raise ValueError(
                f"DirectionProbeAnalyzer: fewer than 4 valid samples ({n_valid}). "
                "Cannot fit probes."
            )

        n_train = len(X_tr_f64)
        n_test = len(X_te_f64)

        if standardize:
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr_f64)
            X_te_s = scaler.transform(X_te_f64)
        else:
            X_tr_s, X_te_s = X_tr_f64, X_te_f64

        # ------------------------------------------------------------------
        # Linear probe (Ridge handles multi-output natively for 2-D y)
        # ------------------------------------------------------------------
        lin_model = Ridge(alpha=alpha)
        lin_model.fit(X_tr_s, Y_tr_f64)

        Y_pred_lin_tr = lin_model.predict(X_tr_s)
        Y_pred_lin_te = lin_model.predict(X_te_s)

        lin_cos_tr, lin_angle_tr, lin_med_tr, lin_p90_tr = _cosine_metrics(Y_tr_f64, Y_pred_lin_tr)
        lin_cos_te, lin_angle_te, lin_med_te, lin_p90_te = _cosine_metrics(Y_te_f64, Y_pred_lin_te)
        lin_r2_tr = float(r2_score(Y_tr_f64, Y_pred_lin_tr, multioutput="uniform_average"))
        lin_r2_te = float(r2_score(Y_te_f64, Y_pred_lin_te, multioutput="uniform_average"))

        linear_result = DirectionProbeResult(
            cosine_sim_train=lin_cos_tr,
            cosine_sim_test=lin_cos_te,
            mean_angular_error_deg_train=lin_angle_tr,
            mean_angular_error_deg_test=lin_angle_te,
            median_angular_error_deg_train=lin_med_tr,
            median_angular_error_deg_test=lin_med_te,
            p90_angular_error_deg_train=lin_p90_tr,
            p90_angular_error_deg_test=lin_p90_te,
            r2_mean_train=lin_r2_tr,
            r2_mean_test=lin_r2_te,
            n_train=n_train,
            n_test=n_test,
            feature_dim=feature_dim,
            target_name=target_name,
            probe_type="linear",
            model_type=model_type,
            embed_mode=embed_mode,
            seq_mode=seq_mode,
        )

        # ------------------------------------------------------------------
        # MLP probe (MLPRegressor handles multi-output natively for 2-D y)
        # ------------------------------------------------------------------
        mlp_model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=max_iter,
            random_state=seed,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
        )
        mlp_model.fit(X_tr_s, Y_tr_f64)

        Y_pred_mlp_tr = mlp_model.predict(X_tr_s)
        Y_pred_mlp_te = mlp_model.predict(X_te_s)

        mlp_cos_tr, mlp_angle_tr, mlp_med_tr, mlp_p90_tr = _cosine_metrics(Y_tr_f64, Y_pred_mlp_tr)
        mlp_cos_te, mlp_angle_te, mlp_med_te, mlp_p90_te = _cosine_metrics(Y_te_f64, Y_pred_mlp_te)
        mlp_r2_tr = float(r2_score(Y_tr_f64, Y_pred_mlp_tr, multioutput="uniform_average"))
        mlp_r2_te = float(r2_score(Y_te_f64, Y_pred_mlp_te, multioutput="uniform_average"))

        mlp_result = DirectionProbeResult(
            cosine_sim_train=mlp_cos_tr,
            cosine_sim_test=mlp_cos_te,
            mean_angular_error_deg_train=mlp_angle_tr,
            mean_angular_error_deg_test=mlp_angle_te,
            median_angular_error_deg_train=mlp_med_tr,
            median_angular_error_deg_test=mlp_med_te,
            p90_angular_error_deg_train=mlp_p90_tr,
            p90_angular_error_deg_test=mlp_p90_te,
            r2_mean_train=mlp_r2_tr,
            r2_mean_test=mlp_r2_te,
            n_train=n_train,
            n_test=n_test,
            feature_dim=feature_dim,
            target_name=target_name,
            probe_type="mlp",
            model_type=model_type,
            embed_mode=embed_mode,
            seq_mode=seq_mode,
        )

        return linear_result, mlp_result
