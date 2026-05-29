"""Per-trajectory Spearman rank correlation analyser."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

from lapa_geom.analysis.schemas import SpearmanResult


class SpearmanAnalyzer:
    """Compute Spearman rho between features and a scalar target.

    The primary result is the **mean per-trajectory rho** (trajectories with
    fewer than ``min_steps`` samples are excluded).  A global rho is also
    computed on all pooled samples for reference.

    The correlation is computed between the L2 norm of each feature vector and
    the target, which reduces the high-dimensional X to a scalar summary while
    still capturing magnitude information.
    """

    def compute(
        self,
        X: np.ndarray,
        y: np.ndarray,
        trajectory_ids: list[str],
        sample_ids: list[str],
        min_steps: int = 4,
        *,
        target_name: str = "",
        model_type: str = "",
        embed_mode: str = "",
        seq_mode: str = "",
    ) -> SpearmanResult:
        """Run Spearman analysis.

        Args:
            X:               Feature matrix, shape (n_samples, feature_dim).
            y:               Target vector, shape (n_samples,).
            trajectory_ids:  Per-sample trajectory identifiers.
            sample_ids:      Per-sample unique identifiers (unused here; kept for API symmetry).
            min_steps:       Minimum number of valid steps a trajectory must have.
            target_name:     Metadata label for the result schema.
            model_type:      Metadata.
            embed_mode:      Metadata.
            seq_mode:        Metadata.

        Returns:
            :class:`~lapa_geom.analysis.schemas.SpearmanResult`.

        Raises:
            ValueError: If fewer than 2 valid samples exist after NaN filtering.
        """
        # Reduce X to per-sample scalar: L2 norm of feature vector
        x_scalar = np.linalg.norm(X.astype(np.float64), axis=1)

        # Filter NaN in y
        valid_mask = np.isfinite(y)
        x_valid = x_scalar[valid_mask]
        y_valid = y[valid_mask].astype(np.float64)
        traj_valid = [t for t, v in zip(trajectory_ids, valid_mask) if v]

        if len(x_valid) < 2:
            raise ValueError(
                "SpearmanAnalyzer.compute: fewer than 2 valid samples after NaN filtering."
            )

        # Global rho
        global_result = spearmanr(x_valid, y_valid)
        global_rho = float(global_result.statistic)
        global_p = float(global_result.pvalue)

        # Per-trajectory rho
        groups: dict[str, list[int]] = defaultdict(list)
        for idx, traj in enumerate(traj_valid):
            groups[traj].append(idx)

        per_trajectory_rhos: dict[str, tuple[float, float]] = {}
        for traj, indices in groups.items():
            if len(indices) < min_steps:
                continue
            xs = x_valid[indices]
            ys = y_valid[indices]
            res = spearmanr(xs, ys)
            per_trajectory_rhos[traj] = (float(res.statistic), float(res.pvalue))

        if not per_trajectory_rhos:
            raise ValueError(
                f"SpearmanAnalyzer.compute: no trajectories had >= {min_steps} valid steps. "
                "Lower spearman_min_steps_per_trajectory or provide more data."
            )

        rhos = np.array([v[0] for v in per_trajectory_rhos.values()])

        return SpearmanResult(
            global_rho=global_rho,
            global_p=global_p,
            mean_trajectory_rho=float(np.mean(rhos)),
            std_trajectory_rho=float(np.std(rhos, ddof=0)),
            median_trajectory_rho=float(np.median(rhos)),
            n_trajectories=len(per_trajectory_rhos),
            min_steps_used=min_steps,
            per_trajectory_rhos=per_trajectory_rhos,
            target_name=target_name,
            model_type=model_type,
            embed_mode=embed_mode,
            seq_mode=seq_mode,
        )
