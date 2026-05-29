"""Reproducibility manifest for pipeline runs.

Every pipeline run writes a ``run_manifest.json`` file to its output directory.
The manifest captures:

- Run identity: ``run_id``, ``timestamp``.
- Dataset parameters: name, root, split.
- Feature-extractor parameters: model_type, embed_mode, seq_mode, checkpoint.
- Analysis settings: enabled analyses, selected targets.
- Outcome: status (``success`` / ``partial`` / ``failed``), sample counts,
  cache hits, warnings, errors.
- Environment: Python version, key package versions, git commit hash.

The manifest is intended to be human-readable JSON and is the single source of
truth for what happened in a run.  Analysis tools should not need to parse the
artifact files to reconstruct the run context.
"""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from lapa_geom.utils.io import ensure_dir, load_json, save_json

_MANIFEST_FILE = "run_manifest.json"
_ENVIRONMENT_FILE = "environment.txt"


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class RunManifest(BaseModel):
    """Full provenance record for a single pipeline run.

    Serialised as ``run_manifest.json`` in the run output directory.
    All fields are plain JSON types so the file can be parsed without importing
    the lapa_geom package.
    """

    # --- Identity ---
    run_id: str
    """Unique identifier for this run (timestamp-based by default)."""

    timestamp: str
    """UTC timestamp string (``YYYY-MM-DD__HH-MM-SS``) recorded at run start."""

    out_dir: str = ""
    """Absolute path to the run output directory."""

    # --- Dataset ---
    dataset_name: str
    data_root: str
    split: str

    # --- Feature extractor ---
    model_type: str
    embed_mode: str
    seq_mode: str
    checkpoint_path: Optional[str] = None
    checkpoint_url: Optional[str] = None

    # --- Analysis ---
    enabled_analyses: list[str] = Field(default_factory=list)
    selected_targets: list[str] = Field(default_factory=list)

    # --- Outcomes ---
    status: str = "pending"
    """``success`` | ``partial`` (GT ok, features failed) | ``failed`` | ``pending``."""

    n_samples: int = 0
    n_metrics_computed: int = 0
    n_features_extracted: int = 0

    # --- Cache ---
    metrics_cache_key: Optional[str] = None
    metrics_cache_hit: bool = False
    features_cache_key: Optional[str] = None
    features_cache_hit: bool = False

    # --- Ablation / depth stream ---
    ablation_mode: str = ""
    """FusionMode value string, e.g. ``'rgb_only'`` | ``'depth_only'`` | ``'rgb_depth'``."""

    depth_encoding: Optional[str] = None
    """DepthEncoding value string, or ``None`` when depth is not in use."""

    depth_checkpoint_path: Optional[str] = None
    """Path to the LAQ depth checkpoint ``.pt`` file used in this run, or ``None``."""

    depth_preprocessing_valid: bool = False
    """True iff depth preprocessing config was valid (model may still be unavailable)."""

    rgb_extraction_succeeded: bool = False
    """True iff at least one RGB feature vector was extracted in this run."""

    depth_extraction_succeeded: bool = False
    """True iff at least one depth feature vector was extracted in this run."""

    features_concatenated: bool = False
    """True iff RGB+Depth concatenation produced at least one feature vector."""

    # --- Analysis hyperparameters ---
    analysis_targets: list[str] = Field(default_factory=list)
    """Ground-truth targets used for probing/correlation."""

    test_frac: float = 0.2
    seed: int = 42
    ridge_alpha: float = 1.0
    mlp_hidden_dim: int = 64
    mlp_max_iter: int = 500
    mi_mode: str = "continuous_embedding"
    mi_n_bins: int = 4
    spearman_min_steps_per_trajectory: int = 4
    rsa_subsample_size: Optional[int] = 2000
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    umap_subsample_size: Optional[int] = None

    # --- Diagnostics ---
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    # --- Environment ---
    software_versions: dict[str, str] = Field(default_factory=dict)
    git_commit: Optional[str] = None
    notes: str = ""


# ---------------------------------------------------------------------------
# Environment collection
# ---------------------------------------------------------------------------


def collect_software_versions() -> dict[str, str]:
    """Collect versions of the Python interpreter and key packages.

    Returns:
        Dict mapping package name → version string.  Packages that cannot be
        queried (not installed or metadata absent) are silently omitted.
    """
    versions: dict[str, str] = {
        "python": sys.version,
    }
    _packages = (
        "numpy",
        "scikit-learn",
        "scipy",
        "pydantic",
        "typer",
        "umap-learn",
    )
    for pkg in _packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def collect_git_commit() -> Optional[str]:
    """Return the current HEAD commit hash, or ``None`` if unavailable.

    Uses ``git rev-parse HEAD``.  Silently returns ``None`` when git is not
    installed, the working directory is not a git repository, or the command
    times out.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Build helper
# ---------------------------------------------------------------------------


def build_manifest(
    *,
    run_id: str,
    timestamp: str,
    cfg: Any,  # PipelineConfig (avoids circular import)
    out_dir: Path,
    status: str = "pending",
    warnings: Optional[list[str]] = None,
    errors: Optional[list[str]] = None,
    n_samples: int = 0,
    n_metrics_computed: int = 0,
    n_features_extracted: int = 0,
    metrics_cache_key: Optional[str] = None,
    metrics_cache_hit: bool = False,
    features_cache_key: Optional[str] = None,
    features_cache_hit: bool = False,
    notes: str = "",
    ablation_mode: str = "",
    depth_encoding: Optional[str] = None,
    depth_checkpoint_path: Optional[str] = None,
    depth_preprocessing_valid: bool = False,
    rgb_extraction_succeeded: bool = False,
    depth_extraction_succeeded: bool = False,
    features_concatenated: bool = False,
    analysis_targets: Optional[list[str]] = None,
    test_frac: float = 0.2,
    seed: int = 42,
    ridge_alpha: float = 1.0,
    mlp_hidden_dim: int = 64,
    mlp_max_iter: int = 500,
    mi_mode: str = "continuous_embedding",
    mi_n_bins: int = 4,
    spearman_min_steps_per_trajectory: int = 4,
    rsa_subsample_size: Optional[int] = 2000,
    umap_n_neighbors: int = 15,
    umap_min_dist: float = 0.1,
    umap_subsample_size: Optional[int] = None,
) -> RunManifest:
    """Construct a :class:`RunManifest` from a completed or in-progress run.

    Args:
        run_id:                Unique run identifier.
        timestamp:             UTC run-start timestamp string.
        cfg:                   :class:`~lapa_geom.config.PipelineConfig` used for the run.
        out_dir:               Path to the run output directory.
        status:                Run outcome string.
        warnings:              Non-fatal diagnostic messages.
        errors:                Error messages (features unavailable, analysis failed, etc.).
        n_samples:             Total samples in the dataset (after stride/max_samples).
        n_metrics_computed:    Number of metrics successfully computed.
        n_features_extracted:  Number of feature vectors successfully extracted.
        metrics_cache_key:     SHA-256 hash of the metrics cache key (first 32 chars).
        metrics_cache_hit:     Whether metrics were loaded from cache.
        features_cache_key:    SHA-256 hash of the features cache key (first 32 chars).
        features_cache_hit:    Whether features were loaded from cache.
        notes:                 Free-text notes to embed in the manifest.

    Returns:
        A fully populated :class:`RunManifest` instance.
    """
    embed_mode = cfg.feature.embed_mode
    seq_mode = cfg.feature.seq_mode
    return RunManifest(
        run_id=run_id,
        timestamp=timestamp,
        out_dir=str(out_dir),
        dataset_name=cfg.dataset.name,
        data_root=str(cfg.dataset.root),
        split=cfg.dataset.split,
        model_type=cfg.feature.model_type,
        embed_mode=embed_mode.value if hasattr(embed_mode, "value") else str(embed_mode),
        seq_mode=seq_mode.value if hasattr(seq_mode, "value") else str(seq_mode),
        checkpoint_path=(
            str(cfg.feature.checkpoint_path)
            if cfg.feature.checkpoint_path is not None
            else None
        ),
        checkpoint_url=cfg.feature.checkpoint_url,
        enabled_analyses=list(cfg.analysis.enabled_analyses),
        selected_targets=list(cfg.analysis.targets),
        status=status,
        n_samples=n_samples,
        n_metrics_computed=n_metrics_computed,
        n_features_extracted=n_features_extracted,
        metrics_cache_key=metrics_cache_key,
        metrics_cache_hit=metrics_cache_hit,
        features_cache_key=features_cache_key,
        features_cache_hit=features_cache_hit,
        warnings=warnings or [],
        errors=errors or [],
        software_versions=collect_software_versions(),
        git_commit=collect_git_commit(),
        notes=notes,
        ablation_mode=ablation_mode,
        depth_encoding=depth_encoding,
        depth_checkpoint_path=depth_checkpoint_path,
        depth_preprocessing_valid=depth_preprocessing_valid,
        rgb_extraction_succeeded=rgb_extraction_succeeded,
        depth_extraction_succeeded=depth_extraction_succeeded,
        features_concatenated=features_concatenated,
        analysis_targets=analysis_targets or [],
        test_frac=test_frac,
        seed=seed,
        ridge_alpha=ridge_alpha,
        mlp_hidden_dim=mlp_hidden_dim,
        mlp_max_iter=mlp_max_iter,
        mi_mode=mi_mode,
        mi_n_bins=mi_n_bins,
        spearman_min_steps_per_trajectory=spearman_min_steps_per_trajectory,
        rsa_subsample_size=rsa_subsample_size,
        umap_n_neighbors=umap_n_neighbors,
        umap_min_dist=umap_min_dist,
        umap_subsample_size=umap_subsample_size,
    )


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------


def write_manifest(manifest: RunManifest, out_dir: Path) -> None:
    """Write *manifest* to ``run_manifest.json`` in *out_dir*.

    Also writes a human-readable ``environment.txt`` alongside it.

    Args:
        manifest: Populated :class:`RunManifest` instance.
        out_dir:  Run output directory (created if missing).
    """
    ensure_dir(out_dir)
    save_json(manifest.model_dump(), out_dir / _MANIFEST_FILE)

    lines: list[str] = [f"# Environment snapshot for run {manifest.run_id}", ""]
    for pkg, ver in manifest.software_versions.items():
        lines.append(f"{pkg}: {ver}")
    if manifest.git_commit:
        lines.append(f"git_commit: {manifest.git_commit}")
    (out_dir / _ENVIRONMENT_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_manifest(out_dir: Path) -> RunManifest:
    """Load a :class:`RunManifest` from ``run_manifest.json`` in *out_dir*.

    Args:
        out_dir: Run output directory containing ``run_manifest.json``.

    Returns:
        Deserialised :class:`RunManifest`.

    Raises:
        FileNotFoundError: If ``run_manifest.json`` does not exist.
    """
    data = load_json(out_dir / _MANIFEST_FILE)
    return RunManifest(**data)
