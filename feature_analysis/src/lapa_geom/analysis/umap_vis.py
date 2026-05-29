"""UMAP dimensionality reduction and coordinate export.

Primary structural analysis tool for visualising how codebook representations
organise movement magnitude and action type (Section 4.3 of D-LAPA draft).

Outputs are descriptive, not inferential.  No statistical significance claims
are made here — that is left to RSA, Spearman, and the probe analysers.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from lapa_geom.analysis.schemas import UMAPResult


class UMAPAnalyzer:
    """Project a feature matrix to 2-D with UMAP and write a coordinate CSV.

    Usage::

        analyzer = UMAPAnalyzer()
        result, rows = analyzer.compute(X, y, trajectory_ids=traj_ids, ...)
        # rows is a list of dicts ready for save_csv()

    Raises:
        ImportError: If ``umap-learn`` is not installed, with an actionable
            installation message.
    """

    @staticmethod
    def _require_umap():
        try:
            import umap  # noqa: F401
            return umap
        except ImportError as exc:
            raise ImportError(
                "umap-learn is required for UMAP analysis but is not installed.\n"
                "Install it with:  uv pip install umap-learn\n"
                "or:               pip install umap-learn"
            ) from exc

    def compute(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        *,
        trajectory_ids: Optional[list[str]] = None,
        sample_ids: Optional[list[str]] = None,
        action_labels: Optional[list[str]] = None,
        target_name: str = "",
        model_type: str = "",
        embed_mode: str = "",
        seq_mode: str = "",
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        metric: str = "euclidean",
        random_state: int = 42,
        subsample_size: Optional[int] = None,
    ) -> tuple[UMAPResult, list[dict]]:
        """Fit UMAP and return metadata + coordinate rows.

        Args:
            X:               Feature matrix, shape (n_samples, feature_dim).
            y:               Optional scalar target vector (n_samples,) for annotation.
            trajectory_ids:  Per-sample trajectory labels (len n_samples).
            sample_ids:      Per-sample unique IDs (len n_samples).
            action_labels:   Optional per-sample action type strings.
            target_name:     Name of the target (for annotation column).
            model_type:      Metadata.
            embed_mode:      Metadata.
            seq_mode:        Metadata.
            n_neighbors:     UMAP n_neighbors parameter.
            min_dist:        UMAP min_dist parameter.
            metric:          UMAP distance metric.
            random_state:    Random seed for reproducibility.
            subsample_size:  If set, randomly subsample this many rows first.

        Returns:
            A tuple of:
              - :class:`~lapa_geom.analysis.schemas.UMAPResult` (metadata).
              - A ``list[dict]`` of coordinate rows, one per sample, for
                writing to ``umap_2d.csv`` via :func:`~lapa_geom.utils.io.save_csv`.

        Raises:
            ImportError: If ``umap-learn`` is not installed.
            ValueError:  If fewer than 4 samples remain after NaN filtering.
        """
        umap_mod = self._require_umap()

        n_total = X.shape[0]
        indices = np.arange(n_total)

        # Subsample
        if subsample_size is not None and subsample_size < n_total:
            rng = np.random.default_rng(random_state)
            indices = rng.choice(n_total, size=subsample_size, replace=False)
            indices.sort()

        X_sub = X[indices].astype(np.float64)

        # NaN guard on X rows
        row_finite = np.all(np.isfinite(X_sub), axis=1)
        if row_finite.sum() < 4:
            raise ValueError(
                "UMAPAnalyzer.compute: fewer than 4 finite rows after NaN filtering."
            )
        X_sub = X_sub[row_finite]
        local_indices = indices[row_finite]

        n_samples, feature_dim = X_sub.shape

        reducer = umap_mod.UMAP(
            n_components=2,
            n_neighbors=min(n_neighbors, n_samples - 1),
            min_dist=min_dist,
            metric=metric,
            random_state=random_state,
        )
        embedding = reducer.fit_transform(X_sub)  # shape (n_samples, 2)

        # Build coordinate rows
        rows: list[dict] = []
        for out_i, src_i in enumerate(local_indices):
            sid = sample_ids[src_i] if sample_ids else str(src_i)
            tid = trajectory_ids[src_i] if trajectory_ids else ""
            al = action_labels[src_i] if action_labels else None
            tv = float(y[src_i]) if (y is not None and np.isfinite(y[src_i])) else None

            rows.append(
                {
                    "sample_id": sid,
                    "umap_x": float(embedding[out_i, 0]),
                    "umap_y": float(embedding[out_i, 1]),
                    "target_value": tv,
                    "target_name": target_name,
                    "model_type": model_type,
                    "embed_mode": embed_mode,
                    "seq_mode": seq_mode,
                    "trajectory_id": tid,
                    "action_label": al,
                }
            )

        result = UMAPResult(
            n_samples=n_samples,
            feature_dim=feature_dim,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=metric,
            random_state=random_state,
            target_name=target_name,
            model_type=model_type,
            embed_mode=embed_mode,
            seq_mode=seq_mode,
        )
        return result, rows
