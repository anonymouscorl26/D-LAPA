"""End-to-end pipeline runner for the lapa-geo-correlation experiment.

The :class:`PipelineRunner` orchestrates the full experiment from dataset
loading through ground-truth metric computation, feature extraction, alignment,
and analysis.  It produces a timestamped output directory containing:

- ``run_manifest.json``   — full provenance record (see :mod:`.manifest`).
- ``environment.txt``     — human-readable package version snapshot.
- ``metrics/``            — serialised :class:`~lapa_geom.metrics.gt_computer.GroundTruthMetrics`.
- ``features/``           — serialised :class:`~lapa_geom.features.base.FeatureVector` s
                            (only when feature extraction succeeds).
- Analysis outputs        — written by :class:`~lapa_geom.analysis.runner.AnalysisRunner`.

Honest failure handling
-----------------------
Feature extraction may fail with :class:`NotImplementedError` when the upstream
LAPA model package is not installed.  This is the expected state during
development.  :class:`PipelineRunner` records the failure in the manifest and:

- When ``cfg.strict_pipeline=True`` (default): marks the run as ``FAILED`` and
  skips analysis.
- When ``cfg.strict_pipeline=False``: marks the run as ``PARTIAL``, returns GT
  metrics, and skips analysis.

In both cases the manifest records the full error message so the user can act on it.

Testability
-----------
:class:`PipelineRunner` accepts optional factory callables so that unit tests
can inject lightweight mock adapters and extractors without touching the
production code paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

from lapa_geom.analysis.base import align_features_metrics
from lapa_geom.analysis.runner import AnalysisRunner
from lapa_geom.analysis.schemas import AnalysisResults
from lapa_geom.config import DatasetConfig, DepthEncoding, FeatureConfig, FusionMode, MetricConfig, PipelineConfig
from lapa_geom.data.base import BaseDatasetAdapter
from lapa_geom.features.base import BaseFeatureExtractor, FeatureVector
from lapa_geom.features.modality_ablation import AblationExtractionStats, AblationLoadOutcome, ModalityAblationRunner
from lapa_geom.metrics.gt_computer import GroundTruthComputer, GroundTruthMetrics
from lapa_geom.pipeline.artifacts import (
    load_features_artifact,
    load_metrics_artifact,
    save_features_artifact,
    save_metrics_artifact,
)
from lapa_geom.pipeline.cache import (
    CacheStore,
    make_features_cache_key,
    make_metrics_cache_key,
)
from lapa_geom.pipeline.manifest import build_manifest, write_manifest
from lapa_geom.utils.io import make_output_dir
from lapa_geom.utils.timestamps import make_run_id, now_str


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


class PipelineStatus(str, Enum):
    """High-level outcome of a pipeline run."""

    SUCCESS = "success"
    """All stages completed successfully."""

    PARTIAL = "partial"
    """GT metrics computed; feature extraction failed.  Analysis skipped."""

    FAILED = "failed"
    """Feature extraction failed and ``strict_pipeline=True``; or a fatal error
    prevented the run from completing."""


class PipelineError(RuntimeError):
    """Raised for unrecoverable pipeline errors.

    Examples: non-existent dataset root, unknown dataset name, empty sample
    index.  Errors that can be recorded in the manifest (features unavailable)
    are NOT raised as this exception; they produce a ``PARTIAL`` / ``FAILED``
    :class:`PipelineResult` instead.
    """


@dataclass
class PipelineResult:
    """Outcome of a :class:`PipelineRunner` run.

    Attributes:
        run_id:                Unique run identifier.
        status:                High-level outcome.
        out_dir:               Path to the timestamped output directory.
        n_samples:             Total samples in the dataset (after stride/max_samples).
        n_metrics_computed:    Number of GT metrics computed successfully.
        n_features_extracted:  Number of feature vectors extracted successfully.
        metrics_cache_hit:     Whether GT metrics were loaded from cache.
        features_cache_hit:    Whether features were loaded from cache.
        warnings:              Non-fatal diagnostic messages.
        errors:                Error messages (feature failure, analysis failure, etc.).
        analysis_results:      Populated when analysis ran; ``None`` otherwise.
    """

    run_id: str
    status: PipelineStatus
    out_dir: Path
    n_samples: int = 0
    n_metrics_computed: int = 0
    n_features_extracted: int = 0
    metrics_cache_hit: bool = False
    features_cache_hit: bool = False
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    analysis_results: Optional[AnalysisResults] = None


# ---------------------------------------------------------------------------
# Internal factory defaults
# ---------------------------------------------------------------------------


def _default_adapter_factory(cfg: DatasetConfig) -> BaseDatasetAdapter:
    """Build the correct adapter for ``cfg.name``.

    Raises:
        PipelineError: If ``cfg.name`` is not a recognised dataset.
    """
    if cfg.name == "calvin":
        from lapa_geom.data.calvin_adapter import CalvinAdapter  # noqa: PLC0415
        import os as _os  # noqa: PLC0415

        depth_root_env = _os.environ.get("LAPA_GEOM_CALVIN_DEPTH_ROOT")
        depth_root = Path(depth_root_env) if depth_root_env else None
        return CalvinAdapter(cfg, generated_depth_root=depth_root)
    if cfg.name == "libero100":
        from lapa_geom.data.libero_adapter import LiberoAdapter  # noqa: PLC0415
        import os as _os  # noqa: PLC0415

        depth_root_env = _os.environ.get("LAPA_GEOM_LIBERO_DEPTH_ROOT")
        if depth_root_env:
            depth_root = Path(depth_root_env)
        else:
            candidate = cfg.root.parent / "generated_depth"
            depth_root = candidate if candidate.is_dir() else None
        return LiberoAdapter(cfg, generated_depth_root=depth_root)
    raise PipelineError(
        f"Unknown dataset: {cfg.name!r}. "
        "Add a new adapter to lapa_geom.data and register it in "
        "lapa_geom.pipeline.run_pipeline._default_adapter_factory()."
    )


def _default_extractor_factory(cfg: FeatureConfig) -> BaseFeatureExtractor:
    """Build the correct extractor for ``cfg.model_type``.

    Raises:
        PipelineError: If ``cfg.model_type`` is not recognised.
    """
    if cfg.model_type == "lapa_rgb":
        from lapa_geom.features.lapa_rgb_extractor import LapaRgbExtractor  # noqa: PLC0415

        return LapaRgbExtractor(cfg)
    raise PipelineError(
        f"Unknown model_type: {cfg.model_type!r}. "
        "Add a new extractor to lapa_geom.features and register it in "
        "lapa_geom.pipeline.run_pipeline._default_extractor_factory()."
    )


def _default_rgb_extractor_factory(cfg: FeatureConfig) -> BaseFeatureExtractor:
    """Build a LapaRgbExtractor from *cfg*."""
    from lapa_geom.features.lapa_rgb_extractor import LapaRgbExtractor  # noqa: PLC0415

    return LapaRgbExtractor(cfg)


def _default_depth_extractor_factory(cfg: FeatureConfig) -> BaseFeatureExtractor:
    """Build a LapaDepthExtractor from *cfg*."""
    from lapa_geom.features.lapa_depth_extractor import LapaDepthExtractor  # noqa: PLC0415

    return LapaDepthExtractor(cfg)


def _make_depth_config(base_cfg: FeatureConfig) -> FeatureConfig:
    """Create a depth-extractor config derived from *base_cfg*.

    Copies ``depth_checkpoint_path`` (the LAQ ``.pt`` file) and all shared
    settings.  ``depth_encoding`` is forwarded if set but is not required —
    the LAQ model performs its own depth normalisation internally.

    When ``base_cfg.embed_mode`` is an RGB-only tap point (``pre_mlp`` /
    ``mlp_last``), we default the depth extractor to ``post_vq`` so the LAQ
    extractor receives a valid mode.
    """
    from ..config import EmbedMode  # noqa: PLC0415

    rgb_only_modes = {EmbedMode.PRE_MLP, EmbedMode.MLP_LAST}
    depth_embed_mode = (
        EmbedMode.POST_VQ if base_cfg.embed_mode in rgb_only_modes else base_cfg.embed_mode
    )
    return FeatureConfig(
        model_type="lapa_depth",
        embed_mode=depth_embed_mode,
        seq_mode=base_cfg.seq_mode,
        depth_encoding=base_cfg.depth_encoding,
        fusion_mode=base_cfg.fusion_mode,
        checkpoint_path=base_cfg.checkpoint_path,
        checkpoint_url=base_cfg.checkpoint_url,
        depth_checkpoint_path=base_cfg.depth_checkpoint_path,
        cache_dir=base_cfg.cache_dir,
        device=base_cfg.device,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _compute_metrics(
    adapter: BaseDatasetAdapter,
    computer: GroundTruthComputer,
    *,
    warnings: list[str],
) -> list[GroundTruthMetrics]:
    """Iterate *adapter* and compute GT metrics for every sample.

    Non-fatal per-sample errors (``ValueError``) are appended to *warnings*
    and that sample is skipped.

    Args:
        adapter:  Dataset adapter to iterate.
        computer: Initialised :class:`~lapa_geom.metrics.gt_computer.GroundTruthComputer`.
        warnings: Mutable list; per-sample error messages are appended here.

    Returns:
        List of successfully computed :class:`~lapa_geom.metrics.gt_computer.GroundTruthMetrics`.
    """
    result: list[GroundTruthMetrics] = []
    for sample in adapter:
        try:
            result.append(computer.compute(sample))
        except ValueError as exc:
            warnings.append(f"[GT metrics] sample={sample.sample_id!r}: {exc}")
    return result


def _extract_features(
    adapter: BaseDatasetAdapter,
    extractor: BaseFeatureExtractor,
    *,
    warnings: list[str],
) -> list[FeatureVector]:
    """Iterate *adapter* and extract features for every sample.

    Non-fatal per-sample errors (``ValueError``, ``RuntimeError``) are
    appended to *warnings* and that sample is skipped.

    Args:
        adapter:   Dataset adapter to iterate.
        extractor: Loaded :class:`~lapa_geom.features.base.BaseFeatureExtractor`.
        warnings:  Mutable list; per-sample error messages are appended here.

    Returns:
        List of successfully extracted :class:`~lapa_geom.features.base.FeatureVector` s.
    """
    result: list[FeatureVector] = []
    for sample in adapter:
        try:
            result.append(extractor.extract(sample))
        except (ValueError, RuntimeError) as exc:
            warnings.append(
                f"[Feature extraction] sample={sample.sample_id!r}: {exc}"
            )
    return result


# ---------------------------------------------------------------------------
# PipelineRunner
# ---------------------------------------------------------------------------


class PipelineRunner:
    """End-to-end experiment pipeline.

    Orchestrates dataset loading, GT metric computation, feature extraction,
    feature-metric alignment, analysis, and artifact writing.

    By default, uses the production adapter and extractor registries.  Pass
    ``adapter_factory`` and/or ``extractor_factory`` to inject lightweight mocks
    for unit testing.

    Args:
        adapter_factory:     Callable ``(DatasetConfig) → BaseDatasetAdapter``.
                             Defaults to the built-in registry.
        extractor_factory:   Callable ``(FeatureConfig) → BaseFeatureExtractor``.
                             Defaults to the built-in registry.
        gt_computer_factory: Callable ``(MetricConfig) → GroundTruthComputer``.
                             Defaults to ``GroundTruthComputer.from_config(..., strict=False)``.
    """

    def __init__(
        self,
        adapter_factory: Optional[Callable[[DatasetConfig], BaseDatasetAdapter]] = None,
        extractor_factory: Optional[
            Callable[[FeatureConfig], BaseFeatureExtractor]
        ] = None,
        gt_computer_factory: Optional[
            Callable[[MetricConfig], GroundTruthComputer]
        ] = None,
        depth_extractor_factory: Optional[
            Callable[[FeatureConfig], BaseFeatureExtractor]
        ] = None,
    ) -> None:
        self._adapter_factory = adapter_factory or _default_adapter_factory
        # extractor_factory is kept as the RGB extractor factory for backward compat.
        self._extractor_factory = extractor_factory or _default_rgb_extractor_factory
        self._gt_computer_factory = gt_computer_factory or (
            lambda mcfg: GroundTruthComputer.from_config(mcfg, strict=False)
        )
        self._depth_extractor_factory = depth_extractor_factory or _default_depth_extractor_factory

    def _build_ablation_runner(
        self,
        cfg: PipelineConfig,
    ) -> ModalityAblationRunner:
        """Construct a :class:`ModalityAblationRunner` from *cfg*."""
        fusion_mode = cfg.feature.fusion_mode
        rgb_extractor: Optional[BaseFeatureExtractor] = None
        depth_extractor: Optional[BaseFeatureExtractor] = None

        if fusion_mode in (FusionMode.RGB_ONLY, FusionMode.RGB_DEPTH):
            rgb_extractor = self._extractor_factory(cfg.feature)

        if fusion_mode in (FusionMode.DEPTH_ONLY, FusionMode.RGB_DEPTH):
            depth_cfg = _make_depth_config(cfg.feature)
            depth_extractor = self._depth_extractor_factory(depth_cfg)

        return ModalityAblationRunner(
            fusion_mode=fusion_mode,
            rgb_extractor=rgb_extractor,
            depth_extractor=depth_extractor,
            strict=cfg.strict_pipeline,
        )

    def run(
        self,
        cfg: PipelineConfig,
        *,
        run_id: Optional[str] = None,
        notes: str = "",
    ) -> PipelineResult:
        """Execute the full pipeline for *cfg*.

        Steps:
          1. Validate dataset root existence.
          2. Build and validate the dataset adapter.
          3. Load or compute GT metrics (cache-aware).
          4. Load or extract features (cache-aware; honest failure on
             :class:`NotImplementedError` / :class:`ImportError`).
          5. Align features with metrics; run analysis.
          6. Write metrics / features artifacts to the run output directory.
          7. Write ``run_manifest.json`` and ``environment.txt``.
          8. Return :class:`PipelineResult`.

        Args:
            cfg:    Complete pipeline configuration.
            run_id: Optional explicit run identifier.  Auto-generated (timestamp)
                    when not supplied.
            notes:  Free-text notes embedded in the run manifest.

        Returns:
            :class:`PipelineResult` describing the outcome.  Never raises for
            feature-extraction failures; those are recorded in the manifest.

        Raises:
            PipelineError: For *unrecoverable* errors: non-existent dataset root,
                           unknown dataset/model name, or empty sample index.
        """
        ts = now_str()
        effective_run_id = run_id or make_run_id(
            f"run__{cfg.dataset.name}__{cfg.dataset.split}"
            f"__{cfg.feature.model_type}__{cfg.feature.embed_mode.value}"
        )
        out_dir = make_output_dir(cfg.output.root, effective_run_id)

        warnings: list[str] = []
        errors: list[str] = []

        # ------------------------------------------------------------------
        # 1. Validate dataset root
        # ------------------------------------------------------------------
        if not cfg.dataset.root.exists():
            raise PipelineError(
                f"Dataset root does not exist: {cfg.dataset.root}. "
                "Check DatasetConfig.root."
            )

        # ------------------------------------------------------------------
        # 2. Build and validate adapter
        # ------------------------------------------------------------------
        adapter = self._adapter_factory(cfg.dataset)
        if not adapter.validate():
            raise PipelineError(
                f"Dataset validation failed for {cfg.dataset.name!r} at "
                f"{cfg.dataset.root} (split={cfg.dataset.split!r}). "
                "Run 'lapa-geom validate-dataset' for details."
            )

        # Determine sample count (adapters with pre-built indices support len())
        try:
            n_samples = len(adapter)
        except NotImplementedError:
            n_samples = 0  # Updated after metric iteration

        if n_samples == 0 and hasattr(adapter, "__len__"):
            # Adapter returned 0 from __len__ — nothing to do
            raise PipelineError(
                f"Dataset {cfg.dataset.name!r} at {cfg.dataset.root} "
                f"(split={cfg.dataset.split!r}) has no samples. "
                "Check that the split directory is populated."
            )

        # ------------------------------------------------------------------
        # 3. GT metrics (load from cache or compute)
        # ------------------------------------------------------------------
        metrics_cache = CacheStore(cfg.cache.cache_root, "metrics")
        metrics_key = make_metrics_cache_key(cfg.dataset, cfg.metric)
        metrics_list: list[GroundTruthMetrics] = []
        metrics_cache_hit = False

        _use_metrics_cache = (
            cfg.cache.enabled
            and not cfg.cache.force_recompute
            and metrics_cache.is_ready(metrics_key)
        )
        if _use_metrics_cache:
            try:
                metrics_list = load_metrics_artifact(
                    metrics_cache.get_dir(metrics_key)
                )
                metrics_cache_hit = True
            except Exception as exc:
                warnings.append(
                    f"Metrics cache load failed ({exc}); recomputing."
                )

        if not metrics_list:
            computer = self._gt_computer_factory(cfg.metric)
            metrics_list = _compute_metrics(adapter, computer, warnings=warnings)
            if cfg.cache.enabled and metrics_list:
                cache_dir = metrics_cache.get_dir(metrics_key)
                save_metrics_artifact(metrics_list, cache_dir)
                metrics_cache.mark_ready(
                    metrics_key,
                    {"n_samples": len(metrics_list), "timestamp": ts},
                )

        n_metrics_computed = len(metrics_list)
        if n_samples == 0:
            n_samples = n_metrics_computed  # Streaming adapters: count after iteration

        # ------------------------------------------------------------------
        # 4. Feature extraction (load from cache or extract)
        # ------------------------------------------------------------------
        features_cache = CacheStore(cfg.cache.cache_root, "features")
        features_key = make_features_cache_key(cfg.dataset, cfg.feature)
        feature_vectors: list[FeatureVector] = []
        features_cache_hit = False
        _use_features_cache = (
            cfg.cache.enabled
            and not cfg.cache.force_recompute
            and features_cache.is_ready(features_key)
        )
        if _use_features_cache:
            try:
                feature_vectors = load_features_artifact(
                    features_cache.get_dir(features_key)
                )
                features_cache_hit = True
            except Exception as exc:
                warnings.append(
                    f"Features cache load failed ({exc}); reextracting."
                )

        ablation_runner = self._build_ablation_runner(cfg)
        load_outcome: AblationLoadOutcome = AblationLoadOutcome()
        extraction_stats: AblationExtractionStats = AblationExtractionStats()

        if not feature_vectors:
            load_outcome = ablation_runner.load_all()
            if load_outcome.rgb_error:
                errors.append(f"RGB extractor load failed: {load_outcome.rgb_error}")
            if load_outcome.depth_error:
                errors.append(f"Depth extractor load failed: {load_outcome.depth_error}")

            feature_vectors, extraction_stats = ablation_runner.extract_batch(
                adapter, load_outcome, warnings=warnings, errors=errors
            )
            if cfg.cache.enabled and feature_vectors:
                cache_dir = features_cache.get_dir(features_key)
                save_features_artifact(feature_vectors, cache_dir)
                features_cache.mark_ready(
                    features_key,
                    {"n_samples": len(feature_vectors), "timestamp": ts},
                )

        n_features_extracted = len(feature_vectors)

        # ------------------------------------------------------------------
        # 5. Determine status; run analysis when features are available
        # ------------------------------------------------------------------
        analysis_results: Optional[AnalysisResults] = None

        if not feature_vectors:
            if cfg.strict_pipeline:
                status = PipelineStatus.FAILED
                warnings.append(
                    "Analysis skipped: no features available "
                    "(strict_pipeline=True — set strict_pipeline=False for partial results)."
                )
            else:
                status = PipelineStatus.PARTIAL
                warnings.append(
                    "Analysis skipped: no features available. "
                    "GT metrics computed successfully."
                )
        else:
            try:
                aligned = align_features_metrics(feature_vectors, metrics_list)
                analysis_runner = AnalysisRunner()
                analysis_results = analysis_runner.run(
                    aligned,
                    targets=list(cfg.analysis.targets),
                    analyses=list(cfg.analysis.enabled_analyses),
                    cfg=cfg.analysis,
                    out_dir=out_dir,
                    run_id=effective_run_id,
                    model_type=cfg.feature.model_type,
                    embed_mode=cfg.feature.embed_mode.value,
                    seq_mode=cfg.feature.seq_mode.value,
                )
                status = PipelineStatus.SUCCESS
            except Exception as exc:
                errors.append(f"Analysis stage failed: {exc}")
                status = PipelineStatus.PARTIAL

        # ------------------------------------------------------------------
        # 6. Write run artifacts (reference copies in the run directory)
        # ------------------------------------------------------------------
        if metrics_list:
            save_metrics_artifact(metrics_list, out_dir / "metrics")
        if feature_vectors:
            save_features_artifact(feature_vectors, out_dir / "features")

        # ------------------------------------------------------------------
        # 7. Write manifest
        # ------------------------------------------------------------------
        _fusion = cfg.feature.fusion_mode
        _depth_enc = cfg.feature.depth_encoding
        manifest = build_manifest(
            run_id=effective_run_id,
            timestamp=ts,
            cfg=cfg,
            out_dir=out_dir,
            status=status.value,
            warnings=warnings,
            errors=errors,
            n_samples=n_samples,
            n_metrics_computed=n_metrics_computed,
            n_features_extracted=n_features_extracted,
            metrics_cache_key=metrics_key.key_hash[:32],
            metrics_cache_hit=metrics_cache_hit,
            features_cache_key=features_key.key_hash[:32],
            features_cache_hit=features_cache_hit,
            notes=notes,
            ablation_mode=_fusion.value if hasattr(_fusion, "value") else str(_fusion),
            depth_encoding=_depth_enc.value if _depth_enc is not None else None,
            depth_checkpoint_path=(
                str(cfg.feature.depth_checkpoint_path)
                if cfg.feature.depth_checkpoint_path is not None
                else None
            ),
            depth_preprocessing_valid=load_outcome.depth_preprocessing_valid,
            rgb_extraction_succeeded=extraction_stats.rgb_extraction_succeeded,
            depth_extraction_succeeded=extraction_stats.depth_extraction_succeeded,
            features_concatenated=extraction_stats.features_concatenated,
            analysis_targets=list(cfg.analysis.targets),
            test_frac=cfg.analysis.test_frac,
            seed=cfg.analysis.seed,
            ridge_alpha=cfg.analysis.ridge_alpha,
            mlp_hidden_dim=cfg.analysis.mlp_hidden_dim,
            mlp_max_iter=cfg.analysis.mlp_max_iter,
            mi_mode=cfg.analysis.mi_mode.value if hasattr(cfg.analysis.mi_mode, "value") else str(cfg.analysis.mi_mode),
            mi_n_bins=cfg.analysis.mi_n_bins,
            spearman_min_steps_per_trajectory=cfg.analysis.spearman_min_steps_per_trajectory,
            rsa_subsample_size=cfg.analysis.rsa_subsample_size,
            umap_n_neighbors=cfg.analysis.umap_n_neighbors,
            umap_min_dist=cfg.analysis.umap_min_dist,
            umap_subsample_size=cfg.analysis.umap_subsample_size,
        )
        write_manifest(manifest, out_dir)

        return PipelineResult(
            run_id=effective_run_id,
            status=status,
            out_dir=out_dir,
            n_samples=n_samples,
            n_metrics_computed=n_metrics_computed,
            n_features_extracted=n_features_extracted,
            metrics_cache_hit=metrics_cache_hit,
            features_cache_hit=features_cache_hit,
            warnings=warnings,
            errors=errors,
            analysis_results=analysis_results,
        )
