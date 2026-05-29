"""Typed result schemas for analysis methods (Pass 5 + Pass 6).

All schemas are Pydantic BaseModel and are JSON-serialisable via .model_dump().
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, computed_field


class SpearmanResult(BaseModel):
    """Result from per-trajectory Spearman rank correlation analysis."""

    global_rho: float
    global_p: float
    mean_trajectory_rho: float
    std_trajectory_rho: float
    median_trajectory_rho: float
    n_trajectories: int
    min_steps_used: int
    per_trajectory_rhos: dict[str, tuple[float, float]]
    target_name: str
    model_type: str = ""
    embed_mode: str = ""
    seq_mode: str = ""


class ProbeResult(BaseModel):
    """Result from a single regression probe (linear or MLP)."""

    r2: float
    mae: float
    baseline_mae: float
    n_train: int
    n_test: int
    feature_dim: int
    target_name: str
    model_type: str = ""
    embed_mode: str = ""
    seq_mode: str = ""
    probe_type: str = ""


class ProbeBundle(BaseModel):
    """Paired linear + MLP probe results with R2 gap."""

    linear: ProbeResult
    mlp: ProbeResult

    @computed_field  # type: ignore[prop-decorator]
    @property
    def r2_gap(self) -> float:
        """R2(MLP) - R2(linear): positive = non-linear structure present."""
        return self.mlp.r2 - self.linear.r2

    target_name: str
    model_type: str = ""
    embed_mode: str = ""
    seq_mode: str = ""


class MIResult(BaseModel):
    """Result from mutual information estimation."""

    mi_bits: float
    mode: str
    n_bins: Optional[int] = None
    target_name: str
    model_type: str = ""
    embed_mode: str = ""
    seq_mode: str = ""


# ---------------------------------------------------------------------------
# Pass 6 — RSA (supplementary) and UMAP
# ---------------------------------------------------------------------------


class RSAResult(BaseModel):
    """Representational Similarity Analysis result.

    NOTE: RSA is supplementary in this project. The primary analysis methods
    are linear probe, MLP probe, Spearman, and MI.  RSA is provided for
    structural comparison only and should not be used as a primary decision
    metric for discrete VQ/codebook representations.
    """

    rsa_score: float
    """Spearman correlation between flattened upper-triangle RDMs."""

    p_value: float
    """Two-tailed p-value of the RDM correlation."""

    n_pairs: int
    """Number of sample pairs used (after optional subsampling)."""

    subsample_size: Optional[int] = None
    """Number of samples drawn before computing pairwise distances, or None."""

    feature_distance_metric: str = "euclidean"
    target_distance_metric: str = "euclidean"

    target_name: str
    model_type: str = ""
    embed_mode: str = ""
    seq_mode: str = ""

    supplementary: bool = True
    """Always True — documents that RSA is a supplementary metric."""


class UMAPResult(BaseModel):
    """Metadata describing a UMAP projection.

    The actual 2-D coordinates are written to a separate ``umap_2d.csv`` file.
    This schema carries only the run metadata needed for reproducibility and
    paper-ready annotation.
    """

    n_samples: int
    feature_dim: int
    n_neighbors: int
    min_dist: float
    metric: str
    random_state: int

    target_name: str
    model_type: str = ""
    embed_mode: str = ""
    seq_mode: str = ""

    csv_path: str = ""
    """Relative path to the coordinate CSV (set by the runner after writing)."""


class AnalysisResults(BaseModel):
    """Top-level container for all analysis outputs from one pipeline run."""

    run_id: str
    model_type: str = ""
    embed_mode: str = ""
    seq_mode: str = ""

    spearman: Optional[list[SpearmanResult]] = None
    probe_bundles: Optional[list[ProbeBundle]] = None
    mi: Optional[list[MIResult]] = None
    rsa: Optional[list[RSAResult]] = None
    umap: Optional[list[UMAPResult]] = None
    direction_probe: Optional["DirectionProbeBundle"] = None


class SummaryRow(BaseModel):
    """Flat row for the summary CSV (one row per target × analysis combination)."""

    timestamp: str = ""
    model_type: str = ""
    embed_mode: str = ""
    seq_mode: str = ""
    target: str = ""
    analysis: str = ""

    n_train: Optional[int] = None
    n_test: Optional[int] = None

    r2_linear: Optional[float] = None
    mae_linear: Optional[float] = None
    baseline_mae: Optional[float] = None

    r2_mlp: Optional[float] = None
    mae_mlp: Optional[float] = None
    r2_gap: Optional[float] = None

    spearman_rho_global: Optional[float] = None
    spearman_rho_mean_trajectory: Optional[float] = None
    spearman_rho_std_trajectory: Optional[float] = None
    n_trajectories: Optional[int] = None

    mi_bits: Optional[float] = None
    mi_mode: Optional[str] = None

    rsa_score: Optional[float] = None
    rsa_n_pairs: Optional[int] = None

    umap_n_samples: Optional[int] = None

    # --- Direction probe fields ---
    cosine_sim_linear: Optional[float] = None
    cosine_sim_mlp: Optional[float] = None
    mean_angular_error_deg_linear: Optional[float] = None
    mean_angular_error_deg_mlp: Optional[float] = None
    n_valid: Optional[int] = None
    n_filtered: Optional[int] = None

    notes: str = ""


# ---------------------------------------------------------------------------
# Direction probe schemas
# ---------------------------------------------------------------------------


class DirectionProbeResult(BaseModel):
    """Result from one regression probe on the 3-D translation direction unit vector."""

    cosine_sim_train: float
    """Mean cosine similarity between predicted and true directions on the training set."""

    cosine_sim_test: float
    """Mean cosine similarity between predicted and true directions on the test set."""

    mean_angular_error_deg_train: float
    """Mean angular error in degrees on the training set."""

    mean_angular_error_deg_test: float
    """Mean angular error in degrees on the test set."""

    r2_mean_train: float
    """Per-axis-averaged R² over unit-vector components — NOT a geometrically
    meaningful metric for direction targets. Prefer cosine similarity and
    the angular-error percentiles. Retained for backward compatibility."""

    r2_mean_test: float
    """Per-axis-averaged R² over unit-vector components — NOT a geometrically
    meaningful metric for direction targets. Prefer cosine similarity and
    the angular-error percentiles. Retained for backward compatibility."""

    median_angular_error_deg_train: float = float("nan")
    """Median angular error in degrees on the training set."""

    median_angular_error_deg_test: float = float("nan")
    """Median angular error in degrees on the test set."""

    p90_angular_error_deg_train: float = float("nan")
    """90th-percentile angular error in degrees on the training set."""

    p90_angular_error_deg_test: float = float("nan")
    """90th-percentile angular error in degrees on the test set."""

    n_train: int
    """Number of training samples."""

    n_test: int
    """Number of test samples."""

    feature_dim: int
    """Input feature dimensionality."""

    target_name: str = "translation_direction_unit"
    probe_type: str = ""
    model_type: str = ""
    embed_mode: str = ""
    seq_mode: str = ""


class DirectionProbeBundle(BaseModel):
    """Paired linear + MLP direction probe results."""

    linear: DirectionProbeResult
    mlp: DirectionProbeResult

    n_valid: int
    """Samples retained after epsilon threshold filtering."""

    n_filtered: int
    """Samples removed because translation magnitude was below the epsilon threshold."""

    target_name: str = "translation_direction_unit"
    model_type: str = ""
    embed_mode: str = ""
    seq_mode: str = ""
