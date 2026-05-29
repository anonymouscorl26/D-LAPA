

"""Typer CLI entry point for the lapa-geo-correlation pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from .config import DatasetConfig
from .data.base import BaseDatasetAdapter
from .data.sample import FramePairSample

app = typer.Typer(
    name="lapa-geom",
    help=(
        "Measure correlations between LAPA latent action representations "
        "and geometric ground-truth motion magnitude."
    ),
    no_args_is_help=True,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_adapter(dataset: str, root: Path, split: str) -> BaseDatasetAdapter:
    """Instantiate the correct adapter for the given dataset name.

    Args:
        dataset: Canonical dataset name, e.g. ``'calvin'``.
        root:    Path to the dataset root directory.
        split:   Dataset split to load.

    Returns:
        A fully constructed (index built) adapter instance.

    Raises:
        typer.Exit: If the dataset name is not recognised.
    """
    if dataset == "calvin":
        from .data.calvin_adapter import CalvinAdapter
        import os as _os
        depth_root_env = _os.environ.get("LAPA_GEOM_CALVIN_DEPTH_ROOT")
        depth_root = Path(depth_root_env) if depth_root_env else None
        return CalvinAdapter(
            DatasetConfig(name=dataset, root=root, split=split),
            generated_depth_root=depth_root,
        )
    if dataset == "libero100":
        from .data.libero_adapter import LiberoAdapter
        # Default generated-depth root sits next to the raw dataset; callers can
        # override by setting LAPA_GEOM_LIBERO_DEPTH_ROOT in the environment.
        import os as _os
        depth_root_env = _os.environ.get("LAPA_GEOM_LIBERO_DEPTH_ROOT")
        if depth_root_env:
            depth_root = Path(depth_root_env)
        else:
            depth_root = root.parent / "generated_depth"
            if not depth_root.is_dir():
                depth_root = None  # type: ignore[assignment]
        return LiberoAdapter(
            DatasetConfig(name=dataset, root=root, split=split),
            generated_depth_root=depth_root,
        )
    typer.echo(
        f"[ERROR] Unknown dataset: {dataset!r}.  Supported datasets: ['calvin', 'libero100']",
        err=True,
    )
    raise typer.Exit(code=1)


def _format_sample_summary(index: int, sample: FramePairSample) -> str:
    """Return a concise human-readable description of a FramePairSample."""
    depth_tag = "depth=yes" if sample.has_depth else "depth=no"
    obs_tag = "obs=yes" if sample.has_robot_obs else "obs=no"
    rgb_shape = "x".join(str(d) for d in sample.rgb_t.shape)
    return (
        f"  [{index:03d}] id={sample.sample_id!r}  "
        f"traj={sample.trajectory_id!r}  t={sample.timestep}  "
        f"rgb={rgb_shape}  {depth_tag}  {obs_tag}"
    )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@app.command()
def run(
    data_root: Path = typer.Argument(..., help="Path to the dataset root directory."),
    dataset: str = typer.Option("calvin", "--dataset", help="Dataset name (e.g. 'calvin')."),
    split: str = typer.Option("train", "--split", help="Dataset split to process."),
    model_type: str = typer.Option(
        "lapa_rgb", "--model-type", help="Feature extractor identifier (e.g. 'lapa_rgb')."
    ),
    embed_mode: str = typer.Option(
        "mlp_last",
        "--embed-mode",
        help="Feature tap point. RGB: 'pre_mlp' or 'mlp_last'. Depth: 'pre_vq' or 'post_vq'.",
    ),
    seq_mode: str = typer.Option(
        "per_step", "--seq-mode", help="Sequence aggregation: 'per_step', 'mean', or 'last'."
    ),
    targets: str = typer.Option(
        "translation_mag_mm,gripper_disp_mm",
        "--targets",
        help="Comma-separated ground-truth metric names to correlate against.",
    ),
    analyses: str = typer.Option(
        "spearman,linear_probe,mlp_probe,mi",
        "--analyses",
        help="Comma-separated analysis names to run.",
    ),
    output_root: Path = typer.Option(
        Path("outputs"), "--output-root", help="Base directory for run outputs."
    ),
    cache_root: Path = typer.Option(
        Path(".cache/lapa-geom"), "--cache-root", help="Root directory for cached artifacts."
    ),
    use_cache: bool = typer.Option(True, "--use-cache/--no-cache", help="Enable/disable caching."),
    force_recompute: bool = typer.Option(
        False, "--force-recompute", help="Recompute even when a cache hit exists."
    ),
    strict: bool = typer.Option(
        True,
        "--strict/--permissive",
        help=(
            "Strict mode (default): fail loudly when features are unavailable. "
            "Permissive mode: return partial results (GT metrics only)."
        ),
    ),
    max_samples: Optional[int] = typer.Option(
        None, "--max-samples", help="Cap on total samples to process (None = all)."
    ),
    stride: int = typer.Option(
        1, "--stride", help="Step between consecutive frame pairs."
    ),
    checkpoint: Optional[Path] = typer.Option(
        None, "--checkpoint", help="Path to a local model checkpoint file."
    ),
    run_name: Optional[str] = typer.Option(
        None, "--run-name", help="Override the auto-generated run identifier."
    ),
    ablation_mode: str = typer.Option(
        "rgb_only",
        "--ablation-mode",
        help="Modality ablation mode: 'rgb_only' | 'depth_only' | 'rgb_depth'.",
    ),
    depth_encoding: Optional[str] = typer.Option(
        None,
        "--depth-encoding",
        help="Depth encoding strategy: 'd_concat' | 'd_diff' | 'd_normal'.",
    ),
    depth_checkpoint: Optional[Path] = typer.Option(
        None,
        "--depth-checkpoint",
        help=(
            "Path to the LAQ depth model checkpoint .pt file (e.g. vae.25000.pt), "
            "or a directory containing vae.*.pt files.  "
            "Required when --ablation-mode is 'depth_only' or 'rgb_depth'."
        ),
    ),
    spearman_min_steps: int = typer.Option(
        4,
        "--spearman-min-steps",
        help="Minimum valid steps per trajectory required for Spearman analysis (>= 2).",
    ),
    min_traj_steps: Optional[int] = typer.Option(
        None,
        "--min-traj-steps",
        help="Alias for --spearman-min-steps.  When set, overrides --spearman-min-steps.",
    ),
    test_frac: float = typer.Option(
        0.2, "--test-frac", help="Fraction of samples held out for probe evaluation (0 < v < 1)."
    ),
    seed: int = typer.Option(
        42, "--seed", help="Random seed for train/test split and probe initialisation."
    ),
    ridge_alpha: float = typer.Option(
        1.0, "--ridge-alpha", help="Ridge regularisation strength (> 0)."
    ),
    mlp_hidden_dim: int = typer.Option(
        64, "--mlp-hidden-dim", help="Hidden layer size for the MLP probe."
    ),
    mlp_max_iter: int = typer.Option(
        500, "--mlp-max-iter", help="Maximum training iterations for the MLP probe."
    ),
    mlp_n_layers: int = typer.Option(
        1, "--mlp-n-layers", help="Number of hidden layers for the MLP probe (1 or 2)."
    ),
    translation_direction_epsilon: float = typer.Option(
        2.0,
        "--translation-direction-epsilon",
        help=(
            "Epsilon threshold (mm) for translation direction filtering. "
            "Steps with translation magnitude below this value receive NaN direction "
            "components and are excluded from the direction probe. Default: 2.0 mm."
        ),
    ),
    mi_mode: str = typer.Option(
        "continuous_embedding",
        "--mi-mode",
        help="MI estimation mode: 'continuous_embedding' or 'token_identity'.",
    ),
    mi_n_bins: int = typer.Option(
        4, "--mi-n-bins", help="Bins for y-discretisation in token_identity MI mode."
    ),
    rsa_subsample: Optional[int] = typer.Option(
        2000, "--rsa-subsample", help="Max pairs used for RSA (avoids O(N²) blow-up; None=all)."
    ),
    umap_neighbors: int = typer.Option(
        15, "--umap-neighbors", help="UMAP n_neighbors parameter."
    ),
    umap_min_dist: float = typer.Option(
        0.1, "--umap-min-dist", help="UMAP min_dist parameter."
    ),
    umap_subsample: Optional[int] = typer.Option(
        None, "--umap-subsample", help="Max points fed to UMAP (None = all)."
    ),
) -> None:
    """Execute the full correlation analysis pipeline from a dataset root.

    Runs GT metric computation, feature extraction, and analysis for the
    specified dataset.  Writes all outputs to a timestamped subdirectory of
    OUTPUT_ROOT.

    Feature extraction will fail honestly when the upstream LAPA model package
    is not installed.  Use --permissive to continue with GT metrics only.
    """
    from .config import (
        AnalysisConfig,
        CacheConfig,
        DatasetConfig,
        DepthEncoding,
        EmbedMode,
        FeatureConfig,
        FusionMode,
        MIMode,
        MetricConfig,
        OutputConfig,
        PipelineConfig,
        SeqMode,
    )
    from .pipeline.run_pipeline import PipelineError, PipelineRunner, PipelineStatus

    # --- Build config ---
    try:
        embed_mode_enum = EmbedMode(embed_mode)
    except ValueError:
        typer.echo(
            f"[ERROR] Unknown embed_mode: {embed_mode!r}. "
            "Choose from: pre_mlp, mlp_last (RGB) | pre_vq, post_vq (depth)",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        seq_mode_enum = SeqMode(seq_mode)
    except ValueError:
        typer.echo(
            f"[ERROR] Unknown seq_mode: {seq_mode!r}. "
            "Choose from: per_step, mean, last",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        fusion_mode_enum = FusionMode(ablation_mode)
    except ValueError:
        typer.echo(
            f"[ERROR] Unknown ablation_mode: {ablation_mode!r}. "
            "Choose from: rgb_only, depth_only, rgb_depth",
            err=True,
        )
        raise typer.Exit(code=1)

    depth_encoding_enum: Optional[DepthEncoding] = None
    if depth_encoding is not None:
        try:
            depth_encoding_enum = DepthEncoding(depth_encoding)
        except ValueError:
            typer.echo(
                f"[ERROR] Unknown depth_encoding: {depth_encoding!r}. "
                "Choose from: d_concat, d_diff, d_normal",
                err=True,
            )
            raise typer.Exit(code=1)

    targets_list = [t.strip() for t in targets.split(",") if t.strip()]
    analyses_list = [a.strip() for a in analyses.split(",") if a.strip()]

    cfg = PipelineConfig(
        dataset=DatasetConfig(
            name=dataset,
            root=data_root,
            split=split,
            max_samples=max_samples,
            stride=stride,
        ),
        feature=FeatureConfig(
            model_type=model_type,
            embed_mode=embed_mode_enum,
            seq_mode=seq_mode_enum,
            checkpoint_path=checkpoint,
            fusion_mode=fusion_mode_enum,
            depth_encoding=depth_encoding_enum,
            depth_checkpoint_path=depth_checkpoint,
        ),
        metric=MetricConfig(
            compute_optical_flow="optical_flow_mag" in targets_list,
            compute_orientation=any(
                t in targets_list
                for t in (
                    "orientation_mag",
                    "orientation_delta_roll",
                    "orientation_delta_pitch",
                    "orientation_delta_yaw",
                )
            ),
            compute_translation_direction="translation_direction_unit" in targets_list,
            translation_direction_epsilon_mm=translation_direction_epsilon,
        ),
        analysis=AnalysisConfig(
            enabled_analyses=analyses_list,
            targets=targets_list,
            spearman_min_steps_per_trajectory=(
                min_traj_steps if min_traj_steps is not None else spearman_min_steps
            ),
            test_frac=test_frac,
            seed=seed,
            ridge_alpha=ridge_alpha,
            mlp_hidden_dim=mlp_hidden_dim,
            mlp_n_hidden_layers=mlp_n_layers,
            mlp_max_iter=mlp_max_iter,
            mi_mode=MIMode(mi_mode),
            mi_n_bins=mi_n_bins,
            rsa_subsample_size=rsa_subsample,
            umap_n_neighbors=umap_neighbors,
            umap_min_dist=umap_min_dist,
            umap_subsample_size=umap_subsample,
        ),
        output=OutputConfig(root=output_root),
        cache=CacheConfig(
            enabled=use_cache,
            force_recompute=force_recompute,
            cache_root=cache_root,
        ),
        strict_pipeline=strict,
    )

    typer.echo(
        f"[lapa-geom run] dataset={dataset!r}  split={split!r}  "
        f"model_type={model_type!r}  ablation_mode={ablation_mode!r}  "
        f"analyses={analyses_list}"
    )

    runner = PipelineRunner()
    try:
        result = runner.run(cfg, run_id=run_name)
    except PipelineError as exc:
        typer.echo(f"[ERROR] {exc}", err=True)
        raise typer.Exit(code=1)

    # --- Summary output ---
    status_symbol = {
        PipelineStatus.SUCCESS: "OK",
        PipelineStatus.PARTIAL: "PARTIAL",
        PipelineStatus.FAILED: "FAILED",
    }[result.status]

    typer.echo(f"[{status_symbol}] run_id={result.run_id}")
    typer.echo(f"  out_dir:        {result.out_dir}")
    typer.echo(f"  n_samples:      {result.n_samples}")
    typer.echo(f"  metrics:        {result.n_metrics_computed}")
    typer.echo(f"  features:       {result.n_features_extracted}")

    if result.warnings:
        typer.echo("  warnings:")
        for w in result.warnings:
            typer.echo(f"    - {w}")
    if result.errors:
        typer.echo("  errors:")
        for e in result.errors:
            typer.echo(f"    - {e}", err=True)

    if result.status == PipelineStatus.FAILED:
        raise typer.Exit(code=1)


@app.command(name="inspect-dataset")
def inspect_dataset(
    dataset: str = typer.Argument(..., help="Dataset name, e.g. 'calvin'."),
    root: Path = typer.Argument(..., help="Path to the dataset root directory."),
    split: str = typer.Option("train", "--split", help="Dataset split to inspect."),
    n: int = typer.Option(5, "--n", help="Number of sample summaries to display."),
) -> None:
    """Print a structured summary of the first N frame-pair samples from a dataset."""
    adapter = _build_adapter(dataset, root, split)

    total = len(adapter)
    if total == 0:
        typer.echo(
            f"[WARN] No samples found in {dataset!r} at {root} (split={split!r}). "
            "Run 'validate-dataset' to diagnose."
        )
        raise typer.Exit(code=1)

    typer.echo(
        f"Dataset : {dataset!r}\n"
        f"Root    : {root}\n"
        f"Split   : {split!r}\n"
        f"Samples : {total} frame-pair(s)  (showing first {min(n, total)})"
    )
    typer.echo("-" * 60)
    for i, sample in enumerate(adapter):
        if i >= n:
            break
        typer.echo(_format_sample_summary(i, sample))


@app.command(name="download-model")
def download_model(
    model_type: str = typer.Argument(..., help="Model identifier, e.g. 'lapa_rgb'."),
    destination: Path = typer.Option(
        Path("checkpoints"), "--destination", help="Local directory for the checkpoint."
    ),
) -> None:
    """Download a model checkpoint to a local directory."""
    from .utils.download import download_model as _download

    typer.echo(f"Downloading model_type={model_type!r} to {destination!s} ...")
    try:
        ckpt_path = _download(model_type=model_type, destination=destination)
        typer.echo(f"[OK] Checkpoint saved to {ckpt_path!s}")
    except FileNotFoundError as exc:
        typer.echo(f"[FAIL] {exc}", err=True)
        raise typer.Exit(code=1)
    except RuntimeError as exc:
        typer.echo(f"[FAIL] Download error: {exc}", err=True)
        raise typer.Exit(code=1)


@app.command(name="validate-dataset")
def validate_dataset(
    dataset: str = typer.Argument(..., help="Dataset name, e.g. 'calvin'."),
    root: Path = typer.Argument(..., help="Path to the dataset root directory."),
    split: str = typer.Option("train", "--split", help="Dataset split to validate."),
) -> None:
    """Run structural validation checks on a dataset and report pass/fail results."""
    checks_passed = True

    # Check 1: root directory exists.
    if not root.exists():
        typer.echo(f"[FAIL] Root directory does not exist: {root}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"[PASS] Root directory exists: {root}")

    # Check 2: build adapter and run its validate() method.
    adapter = _build_adapter(dataset, root, split)
    if not adapter.validate():
        typer.echo(
            f"[FAIL] Dataset validation failed for {dataset!r} "
            f"(split={split!r}) at {root}.\n"
            "       Check that the split directory exists and contains episode files.",
            err=True,
        )
        checks_passed = False
    else:
        typer.echo(
            f"[PASS] Split directory resolved and episode files found  "
            f"(split={split!r})."
        )

    # Check 3: index is non-empty.
    total = len(adapter)
    if total == 0:
        typer.echo(
            "[FAIL] No frame-pair samples could be indexed.  "
            "The split directory may be empty or contain fewer than 2 episode files.",
            err=True,
        )
        checks_passed = False
    else:
        typer.echo(f"[PASS] Index built: {total} frame-pair sample(s).")

    if not checks_passed:
        raise typer.Exit(code=1)

    typer.echo(
        f"\n[OK] {dataset!r} at {root} (split={split!r}) passed all validation checks."
    )


@app.command(name="test-feature-extractor")
def test_feature_extractor(
    model_type: str = typer.Argument(
        ..., help="Feature extractor type, e.g. 'lapa_rgb'."
    ),
    checkpoint: Optional[Path] = typer.Option(
        None, "--checkpoint", help="Path to model checkpoint."
    ),
) -> None:
    """Run a smoke test for a feature extractor (validates config and load() behavior)."""
    from .config import FeatureConfig
    from .features.lapa_rgb_extractor import LapaRgbExtractor
    from .features.lapa_depth_extractor import LapaDepthExtractor

    extractor_map = {
        "lapa_rgb": LapaRgbExtractor,
        "lapa_depth": LapaDepthExtractor,
    }

    if model_type not in extractor_map:
        typer.echo(
            f"[FAIL] Unknown model_type={model_type!r}. "
            f"Supported: {sorted(extractor_map.keys())}",
            err=True,
        )
        raise typer.Exit(code=1)

    cfg_kwargs: dict = {"model_type": model_type}
    if checkpoint is not None:
        cfg_kwargs["checkpoint_path"] = checkpoint
    if model_type == "lapa_depth":
        from .config import DepthEncoding
        cfg_kwargs["depth_encoding"] = DepthEncoding.D_DIFF  # default for smoke test

    cfg = FeatureConfig(**cfg_kwargs)
    cls = extractor_map[model_type]
    extractor = cls(cfg)

    typer.echo(f"model_type : {model_type!r}")
    ckpt_display = str(cfg.checkpoint_path) if cfg.checkpoint_path else "(not set)"
    typer.echo(f"checkpoint : {ckpt_display}")
    typer.echo(f"is_loaded  : {extractor.is_loaded}")
    typer.echo("Calling load() ...")

    try:
        extractor.load()
        typer.echo(f"[OK] load() succeeded.  is_loaded={extractor.is_loaded}")
    except FileNotFoundError as exc:
        typer.echo(f"[FAIL] Checkpoint not found: {exc}", err=True)
        raise typer.Exit(code=1)
    except NotImplementedError as exc:
        # The LAPA package is not installed — this is expected in dev environments.
        typer.echo(f"[INFO] load() raised NotImplementedError (expected until LAPA package installed):")
        typer.echo(f"       {exc}")
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"[FAIL] Unexpected error during load(): {exc}", err=True)
        raise typer.Exit(code=1)


@app.command(name="check-runtime")
def check_runtime(
    checkpoint_dir: Optional[Path] = typer.Option(
        None,
        "--checkpoint-dir",
        help=(
            "Optional path to a LAPA checkpoint directory to validate.  "
            "If omitted, only the Python runtime import is checked."
        ),
    ),
) -> None:
    """Check whether the LAPA runtime and checkpoint are ready to use.

    Reports:
      - whether ``latent_pretraining`` is importable
      - (optionally) whether a checkpoint directory has the required files

    Returns exit code 0 only when all checked components are ready.
    Exits with code 1 if the runtime is missing or the checkpoint is invalid.

    Examples::

        lapa-geom check-runtime
        lapa-geom check-runtime --checkpoint-dir /data/checkpoints/LAPA-7B-openx
    """
    from .utils.runtime_checks import (
        is_lapa_runtime_available,
        summarize_lapa_runtime,
        validate_lapa_checkpoint_dir,
    )

    summary = summarize_lapa_runtime(checkpoint_path=checkpoint_dir)
    typer.echo(summary)

    runtime_ok = is_lapa_runtime_available()
    checkpoint_ok = True
    if checkpoint_dir is not None:
        cv = validate_lapa_checkpoint_dir(checkpoint_dir)
        checkpoint_ok = cv.is_valid

    if not runtime_ok or not checkpoint_ok:
        raise typer.Exit(code=1)


@app.command(name="compute-metrics")
def compute_metrics(
    dataset: str = typer.Argument(..., help="Dataset name, e.g. 'calvin'."),
    root: Path = typer.Argument(..., help="Path to the dataset root directory."),
    split: str = typer.Option("train", "--split", help="Dataset split to process."),
    n: int = typer.Option(
        10, "--n", help="Maximum number of samples to process (0 = all)."
    ),
    flow: bool = typer.Option(
        False, "--flow/--no-flow", help="Also compute optical flow magnitude (slow)."
    ),
) -> None:
    """Compute geometric ground-truth metrics on dataset samples and print a summary.

    Runs in permissive mode: metrics that cannot be computed because a
    required modality is absent are shown as 'N/A' rather than aborting.
    """
    from .metrics.gt_computer import GroundTruthComputer

    adapter = _build_adapter(dataset, root, split)
    total = len(adapter)
    if total == 0:
        typer.echo(
            f"[WARN] No samples found in {dataset!r} at {root} (split={split!r}).  "
            "Run 'validate-dataset' to diagnose."
        )
        raise typer.Exit(code=1)

    computer = GroundTruthComputer(
        compute_translation=True,
        compute_gripper=True,
        compute_depth_change=True,
        compute_optical_flow=flow,
        strict=False,  # permissive: show N/A for missing modalities
    )

    max_iter = n if n > 0 else total
    typer.echo(
        f"Dataset : {dataset!r}\n"
        f"Root    : {root}\n"
        f"Split   : {split!r}\n"
        f"Samples : {total} frame-pair(s)  (processing first {min(max_iter, total)})"
    )
    typer.echo("-" * 72)
    typer.echo(
        f"  {'#':>3}  {'sample_id':<36}  {'trans(mm)':>9}  {'grip(mm)':>9}  "
        f"{'depth_Δ':>9}  {'flow(px)':>9}"
    )
    typer.echo("-" * 72)

    for i, sample in enumerate(adapter):
        if i >= max_iter:
            break
        m = computer.compute(sample)
        tm = f"{m.translation_mag_mm:>9.3f}" if m.translation_mag_mm is not None else f"{'N/A':>9}"
        gm = f"{m.gripper_disp_mm:>9.3f}" if m.gripper_disp_mm is not None else f"{'N/A':>9}"
        dc = f"{m.depth_change_mag:>9.4f}" if m.depth_change_mag is not None else f"{'N/A':>9}"
        of = f"{m.optical_flow_mag:>9.3f}" if m.optical_flow_mag is not None else f"{'N/A':>9}"
        sid = m.sample_id[:36]
        typer.echo(f"  [{i:03d}]  {sid:<36}  {tm}  {gm}  {dc}  {of}")


@app.command("analyse")
def analyse(
    features_json: Path = typer.Option(
        ..., "--features-json", help="JSON file with a list of serialised FeatureVector dicts."
    ),
    metrics_json: Path = typer.Option(
        ..., "--metrics-json", help="JSON file with a list of serialised GroundTruthMetrics dicts."
    ),
    output_dir: Path = typer.Option(
        Path("outputs"), "--output-dir", help="Base output directory."
    ),
    model_type: str = typer.Option("", "--model-type", help="Model type label for output metadata."),
    embed_mode: str = typer.Option("", "--embed-mode", help="Embed mode label."),
    seq_mode: str = typer.Option("", "--seq-mode", help="Seq mode label."),
    targets: str = typer.Option(
        "translation_mag_mm,gripper_disp_mm",
        "--targets",
        help="Comma-separated list of target metric names.",
    ),
    analyses: str = typer.Option(
        "spearman,linear_probe,mlp_probe,mi",
        "--analyses",
        help="Comma-separated list of analyses to run.",
    ),
    test_frac: float = typer.Option(0.2, "--test-frac", help="Test split fraction."),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
    ridge_alpha: float = typer.Option(1.0, "--ridge-alpha", help="Ridge regularisation."),
    mlp_hidden_dim: int = typer.Option(64, "--mlp-hidden-dim", help="MLP hidden layer size."),
    mlp_max_iter: int = typer.Option(500, "--mlp-max-iter", help="MLP max iterations."),
    mi_mode: str = typer.Option("continuous_embedding", "--mi-mode", help="MI estimation mode."),
    mi_n_bins: int = typer.Option(4, "--mi-n-bins", help="MI bins (token_identity mode)."),
    min_traj_steps: int = typer.Option(4, "--min-traj-steps", help="Min steps per trajectory."),
) -> None:
    """Run analysis/probing on pre-extracted features and metrics.

    Loads FeatureVector and GroundTruthMetrics from JSON files, aligns them,
    then runs the requested analyses.  Results are written to a timestamped
    subdirectory of --output-dir.
    """
    import datetime

    from lapa_geom.analysis import (
        MIAnalyzer,
        LinearProbeAnalyzer,
        MLPProbeAnalyzer,
        SpearmanAnalyzer,
        align_features_metrics,
        extract_target,
    )
    from lapa_geom.analysis.schemas import AnalysisResults, SummaryRow
    from lapa_geom.features.base import FeatureVector
    from lapa_geom.metrics.gt_computer import GroundTruthMetrics
    from lapa_geom.utils.io import load_json, save_csv, save_json

    # --- Load inputs ---
    typer.echo(f"Loading features from {features_json} ...")
    raw_fvs = load_json(features_json)
    feature_vectors = [FeatureVector(**d) for d in raw_fvs]

    typer.echo(f"Loading metrics from {metrics_json} ...")
    raw_metrics = load_json(metrics_json)
    metrics_list = [GroundTruthMetrics(**d) for d in raw_metrics]

    typer.echo(f"Aligning {len(feature_vectors)} features with {len(metrics_list)} metrics ...")
    aligned = align_features_metrics(feature_vectors, metrics_list)
    typer.echo(f"  {len(aligned.sample_ids)} samples aligned.")

    # --- Prepare output dir ---
    ts = datetime.datetime.now().strftime("%Y-%m-%d__%H-%M-%S")
    run_id = f"{ts}__{model_type}__{embed_mode}__{seq_mode}".strip("_")
    out_dir = output_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    target_list = [t.strip() for t in targets.split(",") if t.strip()]
    analysis_list = [a.strip() for a in analyses.split(",") if a.strip()]

    summary_rows: list[dict] = []
    results = AnalysisResults(
        run_id=run_id,
        model_type=model_type,
        embed_mode=embed_mode,
        seq_mode=seq_mode,
    )

    spearman_results = []
    probe_bundles = []
    mi_results = []

    for target in target_list:
        typer.echo(f"\n  Target: {target}")
        try:
            y = extract_target(aligned, target)
        except ValueError as exc:
            typer.echo(f"  [SKIP] {exc}")
            continue

        row_base: dict = dict(
            timestamp=ts,
            model_type=model_type,
            embed_mode=embed_mode,
            seq_mode=seq_mode,
            target=target,
        )

        if "spearman" in analysis_list:
            try:
                sp_result = SpearmanAnalyzer().compute(
                    aligned.X,
                    y,
                    aligned.trajectory_ids,
                    aligned.sample_ids,
                    min_steps=min_traj_steps,
                    target_name=target,
                    model_type=model_type,
                    embed_mode=embed_mode,
                    seq_mode=seq_mode,
                )
                spearman_results.append(sp_result)
                row = dict(**row_base, analysis="spearman")
                row["spearman_rho_global"] = sp_result.global_rho
                row["spearman_rho_mean_trajectory"] = sp_result.mean_trajectory_rho
                row["spearman_rho_std_trajectory"] = sp_result.std_trajectory_rho
                row["n_trajectories"] = sp_result.n_trajectories
                summary_rows.append(row)
                typer.echo(
                    f"    Spearman global_rho={sp_result.global_rho:.4f}  "
                    f"mean_traj_rho={sp_result.mean_trajectory_rho:.4f}  "
                    f"n_traj={sp_result.n_trajectories}"
                )
            except ValueError as exc:
                typer.echo(f"    [SKIP spearman] {exc}")

        if "linear_probe" in analysis_list or "mlp_probe" in analysis_list:
            from lapa_geom.analysis.mlp_probe import run_probe_bundle
            try:
                bundle = run_probe_bundle(
                    aligned.X,
                    y,
                    test_frac=test_frac,
                    seed=seed,
                    ridge_alpha=ridge_alpha,
                    mlp_hidden_dim=mlp_hidden_dim,
                    mlp_max_iter=mlp_max_iter,
                    target_name=target,
                    model_type=model_type,
                    embed_mode=embed_mode,
                    seq_mode=seq_mode,
                )
                probe_bundles.append(bundle)
                row = dict(**row_base, analysis="probe_bundle")
                row.update(
                    n_train=bundle.linear.n_train,
                    n_test=bundle.linear.n_test,
                    r2_linear=bundle.linear.r2,
                    mae_linear=bundle.linear.mae,
                    baseline_mae=bundle.linear.baseline_mae,
                    r2_mlp=bundle.mlp.r2,
                    mae_mlp=bundle.mlp.mae,
                    r2_gap=bundle.r2_gap,
                )
                summary_rows.append(row)
                typer.echo(
                    f"    Linear R2={bundle.linear.r2:.4f}  MLP R2={bundle.mlp.r2:.4f}  "
                    f"R2_gap={bundle.r2_gap:.4f}"
                )
            except ValueError as exc:
                typer.echo(f"    [SKIP probes] {exc}")

        if "mi" in analysis_list:
            try:
                mi_result = MIAnalyzer().compute(
                    aligned.X,
                    y,
                    mode=mi_mode,
                    n_bins=mi_n_bins,
                    seed=seed,
                    target_name=target,
                    model_type=model_type,
                    embed_mode=embed_mode,
                )
                mi_results.append(mi_result)
                row = dict(**row_base, analysis="mi")
                row.update(mi_bits=mi_result.mi_bits, mi_mode=mi_result.mode)
                summary_rows.append(row)
                typer.echo(f"    MI={mi_result.mi_bits:.4f} bits ({mi_mode})")
            except ValueError as exc:
                typer.echo(f"    [SKIP mi] {exc}")

    results.spearman = spearman_results or None
    results.probe_bundles = probe_bundles or None
    results.mi = mi_results or None

    # --- Serialise ---
    save_json(results.model_dump(), out_dir / "results.json")

    # Ensure all summary rows have the same keys
    all_keys: list[str] = list(SummaryRow.model_fields.keys())
    normalised_rows: list[dict] = []
    for row in summary_rows:
        normalised = {k: row.get(k, None) for k in all_keys}
        normalised_rows.append(normalised)

    if normalised_rows:
        save_csv(normalised_rows, out_dir / "summary.csv")

    # Save a minimal config.json for provenance
    config_dict = dict(
        model_type=model_type,
        embed_mode=embed_mode,
        seq_mode=seq_mode,
        targets=target_list,
        analyses=analysis_list,
        test_frac=test_frac,
        seed=seed,
        ridge_alpha=ridge_alpha,
        mlp_hidden_dim=mlp_hidden_dim,
        mlp_max_iter=mlp_max_iter,
        mi_mode=mi_mode,
        mi_n_bins=mi_n_bins,
        min_traj_steps=min_traj_steps,
        features_json=str(features_json),
        metrics_json=str(metrics_json),
    )
    save_json(config_dict, out_dir / "config.json")

    typer.echo(f"\nResults written to {out_dir}")


@app.command("sweep")
def sweep(
    features_json: Path = typer.Option(
        ..., "--features-json", help="JSON file with serialised FeatureVector dicts."
    ),
    metrics_json: Path = typer.Option(
        ..., "--metrics-json", help="JSON file with serialised GroundTruthMetrics dicts."
    ),
    output_dir: Path = typer.Option(
        Path("outputs"), "--output-dir", help="Base output directory."
    ),
    model_type: str = typer.Option("", "--model-type", help="Model type label."),
    targets: str = typer.Option(
        "translation_mag_mm,gripper_disp_mm",
        "--targets",
        help="Comma-separated target metric names.",
    ),
    analyses: str = typer.Option(
        "spearman,linear_probe,mlp_probe,mi,rsa",
        "--analyses",
        help=(
            "Comma-separated analyses to run. "
            "Choices: spearman, linear_probe, mlp_probe, mi, rsa, umap. "
            "RSA is supplementary and labelled as such in outputs."
        ),
    ),
    test_frac: float = typer.Option(0.2, "--test-frac"),
    seed: int = typer.Option(42, "--seed"),
    ridge_alpha: float = typer.Option(1.0, "--ridge-alpha"),
    rsa_subsample: Optional[int] = typer.Option(
        2000, "--rsa-subsample", help="Max samples for RSA RDM (None = all)."
    ),
    umap_neighbors: int = typer.Option(15, "--umap-neighbors"),
    umap_min_dist: float = typer.Option(0.1, "--umap-min-dist"),
    umap_subsample: Optional[int] = typer.Option(
        None, "--umap-subsample", help="Max samples for UMAP projection."
    ),
) -> None:
    """Orchestrate a multi-analysis sweep via AnalysisRunner.

    Loads features + metrics from JSON, runs all requested analyses (including
    optional RSA and UMAP), and writes machine-readable outputs to a timestamped
    subdirectory.

    RSA is a supplementary structural metric and is labelled ``supplementary=True``
    in all outputs.  It is NOT a primary decision criterion.
    """
    from lapa_geom.analysis import AnalysisRunner, align_features_metrics
    from lapa_geom.config import AnalysisConfig, MIMode
    from lapa_geom.features.base import FeatureVector
    from lapa_geom.metrics.gt_computer import GroundTruthMetrics
    from lapa_geom.utils.io import load_json, save_json
    from lapa_geom.utils.timestamps import make_run_id

    typer.echo(f"Loading features from {features_json} ...")
    raw_fvs = load_json(features_json)
    feature_vectors = [FeatureVector(**d) for d in raw_fvs]

    typer.echo(f"Loading metrics from {metrics_json} ...")
    raw_metrics = load_json(metrics_json)
    metrics_list = [GroundTruthMetrics(**d) for d in raw_metrics]

    typer.echo(f"Aligning {len(feature_vectors)} features with {len(metrics_list)} metrics ...")
    aligned = align_features_metrics(feature_vectors, metrics_list)
    typer.echo(f"  {len(aligned.sample_ids)} samples aligned.")

    cfg = AnalysisConfig(
        test_frac=test_frac,
        seed=seed,
        ridge_alpha=ridge_alpha,
        rsa_subsample_size=rsa_subsample,
        umap_n_neighbors=umap_neighbors,
        umap_min_dist=umap_min_dist,
        umap_subsample_size=umap_subsample,
    )

    run_id = make_run_id(f"sweep__{model_type}" if model_type else "sweep")
    out_dir = output_dir / run_id
    target_list = [t.strip() for t in targets.split(",") if t.strip()]
    analysis_list = [a.strip() for a in analyses.split(",") if a.strip()]

    typer.echo(f"Running sweep (analyses={analysis_list}, targets={target_list}) ...")
    runner = AnalysisRunner()
    try:
        results = runner.run(
            aligned,
            targets=target_list,
            analyses=analysis_list,
            cfg=cfg,
            out_dir=out_dir,
            run_id=run_id,
        )
    except ValueError as exc:
        typer.echo(f"[ERROR] Sweep failed: {exc}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"\nSweep complete.  Results written to {out_dir}")


@app.command("umap")
def umap_cmd(
    features_json: Path = typer.Option(
        ..., "--features-json", help="JSON file with serialised FeatureVector dicts."
    ),
    metrics_json: Path = typer.Option(
        ..., "--metrics-json", help="JSON file with serialised GroundTruthMetrics dicts."
    ),
    output_dir: Path = typer.Option(
        Path("outputs"), "--output-dir", help="Output directory."
    ),
    target: str = typer.Option(
        "translation_mag_mm", "--target", help="Target metric to colour embeddings by."
    ),
    model_type: str = typer.Option("", "--model-type"),
    n_neighbors: int = typer.Option(15, "--n-neighbors"),
    min_dist: float = typer.Option(0.1, "--min-dist"),
    metric: str = typer.Option("euclidean", "--metric"),
    seed: int = typer.Option(42, "--seed"),
    subsample: Optional[int] = typer.Option(
        None, "--subsample", help="Random subsample size (None = all)."
    ),
) -> None:
    """Project features to 2-D with UMAP and write a coordinate CSV.

    Requires umap-learn.  Install with:  uv pip install umap-learn

    The coordinate CSV (umap_2d_{target}.csv) contains columns:
    sample_id, umap_x, umap_y, target_value, target_name, trajectory_id, ...
    """
    from lapa_geom.analysis import align_features_metrics, extract_target
    from lapa_geom.analysis.umap_vis import UMAPAnalyzer
    from lapa_geom.features.base import FeatureVector
    from lapa_geom.metrics.gt_computer import GroundTruthMetrics
    from lapa_geom.utils.io import ensure_dir, load_json, save_csv, save_json
    from lapa_geom.utils.timestamps import make_run_id

    typer.echo(f"Loading features from {features_json} ...")
    raw_fvs = load_json(features_json)
    feature_vectors = [FeatureVector(**d) for d in raw_fvs]

    typer.echo(f"Loading metrics from {metrics_json} ...")
    raw_metrics = load_json(metrics_json)
    metrics_list = [GroundTruthMetrics(**d) for d in raw_metrics]

    aligned = align_features_metrics(feature_vectors, metrics_list)
    y = extract_target(aligned, target)

    run_id = make_run_id(f"umap__{model_type}" if model_type else "umap")
    out_dir = output_dir / run_id
    ensure_dir(out_dir)

    analyzer = UMAPAnalyzer()
    try:
        umap_result, rows = analyzer.compute(
            aligned.X,
            y,
            trajectory_ids=aligned.trajectory_ids,
            sample_ids=aligned.sample_ids,
            target_name=target,
            model_type=model_type,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=metric,
            random_state=seed,
            subsample_size=subsample,
        )
    except ImportError as exc:
        typer.echo(f"[ERROR] {exc}", err=True)
        raise typer.Exit(code=1)

    csv_path = out_dir / f"umap_2d_{target}.csv"
    save_csv(rows, csv_path)
    save_json(umap_result.model_dump(), out_dir / "umap_result.json")

    typer.echo(
        f"\nUMAP complete: {umap_result.n_samples} samples projected to 2-D.\n"
        f"Coordinates written to {csv_path}"
    )


@app.command(name="generate-depth")
def generate_depth(
    data_root: Path = typer.Argument(..., help="Path to the dataset root directory."),
    dataset: str = typer.Option("libero100", "--dataset", help="Dataset name (e.g. 'libero100')."),
    split: str = typer.Option("train", "--split", help="Dataset split to process."),
    output: Path = typer.Option(
        ..., "--output", help="Directory under which per-frame depth .npy files will be written."
    ),
    backend: str = typer.Option(
        "depth_anything_v2", "--backend", help="Depth backend identifier."
    ),
    model_id: Optional[str] = typer.Option(
        None, "--model-id", help="Override HuggingFace model id (backend-specific)."
    ),
    device: Optional[str] = typer.Option(
        None, "--device", help="'cuda', 'cpu', or device string. Auto-detect when omitted."
    ),
    force: bool = typer.Option(
        False, "--force", help="Recompute and overwrite existing depth .npy files."
    ),
    max_samples: Optional[int] = typer.Option(
        None, "--max-samples", help="Cap on dataset samples (debugging)."
    ),
    stride: int = typer.Option(
        1, "--stride", help="Stride between frame pairs while iterating the adapter."
    ),
    shard_id: int = typer.Option(
        0, "--shard-id", help="This worker's shard index (0-indexed). Use with --num-shards to parallelise depth generation across GPUs."
    ),
    num_shards: int = typer.Option(
        1, "--num-shards", help="Total number of parallel shard workers. Each worker processes a disjoint subset of trajectories."
    ),
) -> None:
    """Run a depth generator over a dataset and persist per-frame depth maps."""
    from .depth_gen.pipeline import generate_depth_for_dataset

    cfg = DatasetConfig(name=dataset, root=data_root, split=split, max_samples=max_samples, stride=stride)
    if dataset == "libero100":
        from .data.libero_adapter import LiberoAdapter

        adapter = LiberoAdapter(cfg, generated_depth_root=None)
    elif dataset == "calvin":
        from .data.calvin_adapter import CalvinAdapter

        adapter = CalvinAdapter(cfg)
    else:
        typer.echo(f"[ERROR] Unknown dataset {dataset!r}.", err=True)
        raise typer.Exit(code=1)

    if backend == "depth_anything_v2":
        from .depth_gen.depth_anything_v2 import DepthAnythingV2Generator

        kwargs: dict = {}
        if model_id is not None:
            kwargs["model_id"] = model_id
        if device is not None:
            kwargs["device"] = device
        generator = DepthAnythingV2Generator(**kwargs)
    else:
        typer.echo(f"[ERROR] Unknown depth backend {backend!r}.", err=True)
        raise typer.Exit(code=1)

    typer.echo(
        f"[generate-depth] dataset={dataset} split={split} samples={len(adapter)} "
        f"backend={backend} output={output}"
    )
    stats = generate_depth_for_dataset(adapter, generator, output, force=force, shard_id=shard_id, num_shards=num_shards)
    typer.echo(
        f"[generate-depth] DONE  written={stats['frames_written']}  "
        f"skipped={stats['frames_skipped']}  trajectories={stats['trajectories']}"
    )


@app.command("probe-libero3")
def probe_libero3(
    data_dir: Optional[Path] = typer.Option(
        None, "--data-dir",
        help="Override libero3 feature-shards directory. Defaults to conf/paths.yaml.",
    ),
    ridge_only: bool = typer.Option(
        False, "--ridge-only", help="Skip MLP probe; report Ridge only (faster)."
    ),
    no_mlp: bool = typer.Option(
        False, "--no-mlp", help="Same as --ridge-only (kept for backwards compatibility)."
    ),
    lapa: bool = typer.Option(
        False, "--lapa", help="Also evaluate the on-the-fly LAPA RGB representations."
    ),
) -> None:
    """Run the grouped-by-video_id probe on pre-extracted libero3 feature shards.

    This is a thin wrapper around ``figures/probe_libero3_grouped.py``. It
    produces ``outputs/libero3_grouped_probe_<ts>/`` with a CSV of Ridge / MLP
    scores per representation mode (Track B in the paper).
    """
    import subprocess
    import sys as _sys
    script = Path(__file__).resolve().parents[2] / "figures" / "probe_libero3_grouped.py"
    if not script.exists():
        typer.echo(f"[probe-libero3] script not found: {script}", err=True)
        raise typer.Exit(code=1)
    args: list[str] = [_sys.executable, str(script)]
    if ridge_only or no_mlp:
        args.append("--ridge-only")
    if lapa:
        args.append("--lapa")
    if data_dir is not None:
        args += ["--data-dir", str(data_dir)]
    typer.echo(f"[probe-libero3] exec: {' '.join(args)}")
    subprocess.run(args, check=True)


if __name__ == "__main__":
    app()
