"""Shared configuration models for the lapa-geo-correlation pipeline.

All config objects use Pydantic BaseModel so they can be:
- validated at construction time
- serialised to / from JSON and YAML
- composed into a single PipelineConfig that is the sole entry point for a run
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class EmbedMode(str, Enum):
    """Feature-extraction tap point.

    RGB LAPA (lapa_rgb) supports exactly two modes:
      PRE_MLP:  hidden state at the final ``<delta>`` slot BEFORE the final
                RMSNorm (``ln_f``) and before the ``delta_head`` MLP.
                Shape: (hidden_dim,) = (4096,) for LAPA-7B.
      MLP_LAST: hidden state at the final ``<delta>`` slot AFTER ``ln_f`` --
                i.e. the immediate input to ``delta_head`` -- representing the
                last hidden representation of the action MLP head before the
                projection to the 8-way delta vocabulary.
                Shape: (hidden_dim,) = (4096,) for LAPA-7B.

    Depth LAPA (lapa_depth, LAQ-based) supports the legacy VQ taps:
      PRE_VQ:        continuous encoder output before VQ projection.
      POST_VQ:       selected codebook embedding after discrete assignment.
      POST_VQ_CODES: raw integer indices from the NSVQ quantizer (shape (4,),
                     values in [0, codebook_size-1]).  Stored as float32 in
                     the features artifact (values 0–7 are exactly
                     representable).  One-hot expansion is performed at probe
                     time, not at extraction time.
    """

    PRE_MLP = "pre_mlp"
    MLP_LAST = "mlp_last"
    PRE_VQ = "pre_vq"
    POST_VQ = "post_vq"
    POST_VQ_CODES = "post_vq_codes"


class SeqMode(str, Enum):
    """How to aggregate the per-step feature sequence into a single vector.

    PER_STEP: retain the per-timestep feature (default; required for step-level analysis).
    MEAN:     mean pool over all steps in a trajectory.
    LAST:     use only the last step in a trajectory.
    """

    PER_STEP = "per_step"
    MEAN = "mean"
    LAST = "last"


class DepthEncoding(str, Enum):
    """How raw depth frames are encoded before feeding into the depth LAPA extractor.

    D_CONCAT: depth frame stacked with RGB as an additional modality channel.
    D_DIFF:   frame-to-frame depth difference (depth_t1 - depth_t).
    D_NORMAL: surface normal map estimated from the depth frame.
    """

    D_CONCAT = "d_concat"
    D_DIFF = "d_diff"
    D_NORMAL = "d_normal"


class FusionMode(str, Enum):
    """Which modality streams to combine when extracting features.

    RGB_ONLY:   only RGB LAPA features.
    DEPTH_ONLY: only depth LAPA features.
    RGB_DEPTH:  concatenation of RGB and depth LAPA features.
    """

    RGB_ONLY = "rgb_only"
    DEPTH_ONLY = "depth_only"
    RGB_DEPTH = "rgb_depth"


class RegionMode(str, Enum):
    """Spatial region over which to compute a pixel-level metric.

    FULL:        Use the entire frame.
    CENTER_CROP: Use a centred square crop of a specified side length.
    """

    FULL = "full"
    CENTER_CROP = "center_crop"


class FlowMethod(str, Enum):
    """Optical flow algorithm used by GroundTruthComputer.

    FARNEBACK: OpenCV dense Farneb\xe4ck method (CPU; default).
               Future values: RAFT, FlowNet2, etc.
    """

    FARNEBACK = "farneback"


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------


class DatasetConfig(BaseModel):
    """Configuration for the dataset adapter."""

    name: str
    """Canonical dataset identifier, e.g. ``'calvin'``."""

    root: Path
    """Path to the dataset root directory. Must not be hardcoded by callers."""

    split: str = "train"
    """Dataset split to load.  For CALVIN: ``'training'`` or ``'validation'``.
    The adapter also accepts ``'train'`` / ``'val'`` as aliases."""

    max_samples: Optional[int] = None
    """Cap on total frame-pair samples to yield (``None`` = no cap)."""

    stride: int = 1
    """Step between consecutive pair start-frames.
    stride=1 -> all overlapping pairs (t,t+1),(t+1,t+2),...
    stride=2 -> every other pair (t,t+1),(t+2,t+3),...
    Must be >= 1.
    """

    @field_validator("stride")
    @classmethod
    def _stride_positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"stride must be >= 1, got {v}.")
        return v

    @field_validator("max_samples")
    @classmethod
    def _max_samples_positive(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v < 1:
            raise ValueError(f"max_samples must be >= 1 if set, got {v}.")
        return v


class FeatureConfig(BaseModel):
    """Configuration for the feature extractor."""

    model_type: str
    """Extractor identifier, e.g. ``'lapa_rgb'`` or ``'lapa_depth'``."""

    embed_mode: EmbedMode = EmbedMode.POST_VQ
    """Which stage of the LAPA VQ pipeline to read features from."""

    seq_mode: SeqMode = SeqMode.PER_STEP
    """Sequence aggregation strategy. Default is per-step (no pooling)."""

    depth_encoding: Optional[DepthEncoding] = None
    """Required when model_type is ``'lapa_depth'``."""

    fusion_mode: FusionMode = FusionMode.RGB_ONLY
    """Which modality stream(s) to include."""

    checkpoint_path: Optional[Path] = None
    """Local path to the RGB model checkpoint directory (LAPA-7B layout).
    ``None`` = not yet downloaded."""

    checkpoint_url: Optional[str] = None
    """Remote URL from which to download the checkpoint if ``checkpoint_path`` is not set.
    When provided, the file is streamed to ``cache_dir`` on first use."""

    depth_checkpoint_path: Optional[Path] = None
    """Local path to the LAQ depth model checkpoint ``.pt`` file (e.g. ``vae.25000.pt``).
    Required when ``fusion_mode`` includes a depth stream.  May also point to a
    directory containing ``vae.*.pt`` files, in which case the last one is used.
    ``None`` = depth inference unavailable."""

    cache_dir: Path = Path("checkpoints")
    """Local directory used to cache downloaded checkpoints."""

    device: str = "cpu"
    """Torch device string (e.g. ``'cpu'``, ``'cuda'``, ``'cuda:0'``).
    Passed to the underlying model's ``to()`` call when loading."""


class MetricConfig(BaseModel):
    """Flags and settings controlling geometric ground-truth metric computation."""

    # --- Enabled metric flags ---
    compute_translation: bool = True
    """Euclidean norm of end-effector XYZ displacement."""

    compute_gripper: bool = True
    """Change in gripper opening state."""

    compute_depth_change: bool = True
    """Mean absolute depth difference across the static camera frame."""

    compute_optical_flow: bool = False
    """Mean L2 optical flow norm. Expensive; off by default."""

    compute_orientation: bool = False
    """Euler-angle delta metrics (roll/pitch/yaw and L2 magnitude). Off by default."""

    compute_translation_direction: bool = False
    """Unit-vector direction of end-effector XYZ displacement. Off by default.
    Steps with translation below ``translation_direction_epsilon_mm`` are stored as NaN."""

    translation_direction_epsilon_mm: float = 2.0
    """Threshold (mm) below which a step’s translation is considered near-zero and its
    direction components are set to NaN. Default 2 mm retains ~95% of CALVIN steps."""

    # --- Depth metric settings ---
    depth_region: RegionMode = RegionMode.FULL
    """Spatial region for depth metric (full frame or centre crop)."""

    depth_center_crop_size: Optional[int] = None
    """Side length (pixels) of the centred square crop when depth_region=CENTER_CROP.
    Must be a positive integer."""

    ignore_nan_inf_depth: bool = True
    """Mask pixels whose depth value is NaN or Inf before averaging."""

    ignore_zero_depth: bool = False
    """Mask pixels with exactly zero depth (common invalid-depth sentinel)."""

    # --- Optical flow settings ---
    flow_method: FlowMethod = FlowMethod.FARNEBACK
    """Which optical flow algorithm to use."""

    flow_region: RegionMode = RegionMode.FULL
    """Spatial region for flow metric (full frame or centre crop)."""

    flow_center_crop_size: Optional[int] = None
    """Side length (pixels) of the centred square crop when flow_region=CENTER_CROP.
    Must be a positive integer."""

    flow_use_grayscale: bool = True
    """Convert frames to grayscale before computing optical flow."""

    @field_validator("depth_center_crop_size", "flow_center_crop_size")
    @classmethod
    def _crop_size_positive(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v < 1:
            raise ValueError(f"Crop size must be >= 1 if set, got {v}.")
        return v


class MIMode(str, Enum):
    """Mutual information estimation mode.

    TOKEN_IDENTITY:       X is integer VQ token indices; y is discretised into n_bins.
                          Uses sklearn mutual_info_classif.
    CONTINUOUS_EMBEDDING: X is a continuous embedding matrix; uses mutual_info_regression.
    """

    TOKEN_IDENTITY = "token_identity"
    CONTINUOUS_EMBEDDING = "continuous_embedding"


class AnalysisConfig(BaseModel):
    """Configuration for the analysis/probing layer (Pass 5)."""

    enabled_analyses: list[str] = Field(
        default_factory=lambda: ["spearman", "linear_probe", "mlp_probe", "mi"]
    )
    """Which analyses to run.  Accepted values: spearman, linear_probe, mlp_probe, mi."""

    targets: list[str] = Field(
        default_factory=lambda: ["translation_mag_mm", "gripper_disp_mm"]
    )
    """Ground-truth metric names to use as regression/correlation targets."""

    test_frac: float = 0.2
    """Fraction of samples held out for evaluation (0 < test_frac < 1)."""

    seed: int = 42
    """Random seed for train/test split and model initialisation."""

    standardize: bool = True
    """Z-score normalise features before fitting probes."""

    ridge_alpha: float = 1.0
    """Regularisation strength for Ridge regression (must be > 0)."""

    mlp_hidden_dim: int = 64
    """Hidden layer size for the MLP probe (width of each hidden layer)."""

    mlp_n_hidden_layers: int = 1
    """Number of hidden layers for the MLP probe (1 or 2 typical)."""

    mlp_max_iter: int = 500
    """Maximum number of training iterations for MLPRegressor."""

    mi_mode: MIMode = MIMode.CONTINUOUS_EMBEDDING
    """Mutual information estimation mode."""

    mi_n_bins: int = 4
    """Number of equal-frequency bins used to discretise y in token_identity mode."""

    spearman_min_steps_per_trajectory: int = 4
    """Minimum number of steps a trajectory must have to be included in per-trajectory Spearman."""

    output_root: Path = Path("outputs")
    """Base directory where analysis outputs are written."""

    @field_validator("test_frac")
    @classmethod
    def _test_frac_valid(cls, v: float) -> float:
        if not (0.0 < v < 1.0):
            raise ValueError(f"test_frac must be in (0, 1), got {v}.")
        return v

    @field_validator("ridge_alpha")
    @classmethod
    def _ridge_alpha_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"ridge_alpha must be > 0, got {v}.")
        return v

    @field_validator("mlp_hidden_dim")
    @classmethod
    def _mlp_hidden_dim_positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"mlp_hidden_dim must be >= 1, got {v}.")
        return v

    @field_validator("mi_n_bins")
    @classmethod
    def _mi_n_bins_valid(cls, v: int) -> int:
        if v < 2:
            raise ValueError(f"mi_n_bins must be >= 2, got {v}.")
        return v

    @field_validator("spearman_min_steps_per_trajectory")
    @classmethod
    def _min_steps_valid(cls, v: int) -> int:
        if v < 2:
            raise ValueError(f"spearman_min_steps_per_trajectory must be >= 2, got {v}.")
        return v

    # --- UMAP settings (Pass 6) ---
    umap_n_neighbors: int = 15
    """Number of neighbours for UMAP manifold approximation."""

    umap_min_dist: float = 0.1
    """Minimum distance between embedded points in UMAP."""

    umap_metric: str = "euclidean"
    """Distance metric used by UMAP in the high-dimensional space."""

    umap_subsample_size: Optional[int] = None
    """If set, randomly subsample this many points before running UMAP.
    Useful for large datasets. ``None`` = use all points."""

    umap_random_state: int = 42
    """Random seed for UMAP (forwarded to ``umap.UMAP``)."""

    # --- RSA settings (supplementary, Pass 6) ---
    rsa_subsample_size: Optional[int] = 2000
    """Subsample this many pairs for RSA to avoid O(N²) memory blow-up.
    ``None`` = use all points (may be slow for N > 5000)."""

    rsa_feature_metric: str = "euclidean"
    """Distance metric for the feature-space RDM."""

    rsa_target_metric: str = "euclidean"
    """Distance metric for the target-space RDM."""

    # --- Runner settings (Pass 6) ---
    runner_output_root: Path = Path("outputs")
    """Root directory for experiment runner outputs."""

    @field_validator("umap_n_neighbors")
    @classmethod
    def _umap_n_neighbors_positive(cls, v: int) -> int:
        if v < 2:
            raise ValueError(f"umap_n_neighbors must be >= 2, got {v}.")
        return v

    @field_validator("umap_min_dist")
    @classmethod
    def _umap_min_dist_valid(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"umap_min_dist must be in [0, 1], got {v}.")
        return v


class OutputConfig(BaseModel):
    """Where and how to write pipeline outputs."""

    root: Path = Path("outputs")
    """Base output directory. Run-specific subdirectory is created automatically."""

    run_name: Optional[str] = None
    """Override the auto-generated timestamp-based run name."""


class RuntimeConfig(BaseModel):
    """Hardware and reproducibility settings."""

    seed: int = 42
    device: str = "cpu"
    num_workers: int = 0
    batch_size: int = 32


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------


class CacheConfig(BaseModel):
    """Settings controlling intermediate artifact caching."""

    enabled: bool = True
    """When ``True``, computed metrics and features are written to a local cache
    and reloaded on subsequent runs with the same configuration."""

    force_recompute: bool = False
    """When ``True``, always recompute metrics and features even if a valid cache
    entry exists.  The existing cache is left intact (not deleted)."""

    cache_root: Path = Path(".cache/lapa-geom")
    """Root directory for all cached artifacts.  Subdirectories are created
    automatically per namespace (``metrics/``, ``features/``)."""


class PipelineConfig(BaseModel):
    """Root configuration object for a full pipeline run.

    Pass a single PipelineConfig instance through all pipeline stages.
    Serialise to JSON for reproducible run logging.
    """

    dataset: DatasetConfig
    feature: FeatureConfig
    metric: MetricConfig = Field(default_factory=MetricConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    strict_pipeline: bool = True
    """When ``True``, the pipeline fails loudly if feature extraction is
    unavailable (e.g. LAPA package not installed).  When ``False``, a partial
    result is returned with GT metrics only."""
