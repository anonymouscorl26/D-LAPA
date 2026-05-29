"""Experiment runner: orchestrates multiple analyses on aligned features + metrics.

This module provides :class:`AnalysisRunner`, which accepts an
:class:`~lapa_geom.analysis.base.AlignedData` bundle and a list of analysis
names, runs each configured analysis, and writes machine-readable outputs to a
timestamped directory.

Outputs written for each run
-----------------------------
``results.json``      Full :class:`~lapa_geom.analysis.schemas.AnalysisResults`
                      serialised as JSON.
``summary.csv``       Flat :class:`~lapa_geom.analysis.schemas.SummaryRow` table.
``run_manifest.json`` Reproducibility log (analyses, targets, config snapshot,
                      timestamp).
``umap_2d.csv``       Coordinate table written when ``'umap'`` is in *analyses*.
``rsa.csv``           Per-target RSA rows when ``'rsa'`` is in *analyses*.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from lapa_geom.analysis.base import AlignedData, extract_target
from lapa_geom.analysis.direction_probe import DirectionProbeAnalyzer
from lapa_geom.analysis.linear_probe import LinearProbeAnalyzer
from lapa_geom.analysis.mi import MIAnalyzer
from lapa_geom.analysis.mlp_probe import MLPProbeAnalyzer, run_probe_bundle
from lapa_geom.analysis.rsa import RSAAnalyzer
from lapa_geom.analysis.schemas import (
    AnalysisResults,
    DirectionProbeBundle,
    MIResult,
    ProbeBundle,
    RSAResult,
    SpearmanResult,
    SummaryRow,
    UMAPResult,
)
from lapa_geom.analysis.spearman import SpearmanAnalyzer
from lapa_geom.analysis.umap_vis import UMAPAnalyzer
from lapa_geom.config import AnalysisConfig
from lapa_geom.utils.io import ensure_dir, make_output_dir, save_csv, save_json
from lapa_geom.utils.timestamps import make_run_id, now_str

_VALID_ANALYSES = frozenset(
    {"spearman", "linear_probe", "mlp_probe", "mi", "rsa", "umap"}
)


def _one_hot_slots(X: np.ndarray, vocab_size: int = 8) -> np.ndarray:
    """One-hot encode a (N, n_slots) integer-code matrix.

    Used to expand ``post_vq_codes`` features (shape ``(N, 4)``, values in
    ``[0, vocab_size-1]``) into a ``(N, n_slots * vocab_size)`` float32 matrix
    that standard regression / distance probes can consume.

    Each slot's one-hot block occupies ``vocab_size`` contiguous columns:
    slot 0 → columns 0:vocab_size, slot 1 → columns vocab_size:2*vocab_size, …

    Args:
        X:          ``(N, n_slots)`` float32 array of integer codes.
        vocab_size: Number of code book entries.  Defaults to 8 (LAQ).

    Returns:
        ``(N, n_slots * vocab_size)`` float32 one-hot matrix.
    """
    N, n_slots = X.shape
    codes = X.astype(np.int32).clip(0, vocab_size - 1)
    out = np.zeros((N, n_slots * vocab_size), dtype=np.float32)
    for s in range(n_slots):
        out[np.arange(N), s * vocab_size + codes[:, s]] = 1.0
    return out


def _summary_rows_from_results(
    results: AnalysisResults,
    timestamp: str,
) -> list[dict]:
    """Flatten AnalysisResults into SummaryRow dicts for CSV writing."""
    rows: list[dict] = []
    meta = {
        "timestamp": timestamp,
        "model_type": results.model_type,
        "embed_mode": results.embed_mode,
        "seq_mode": results.seq_mode,
    }

    # Spearman rows
    if results.spearman:
        for sr in results.spearman:
            row = SummaryRow(
                **meta,
                target=sr.target_name,
                analysis="spearman",
                spearman_rho_global=sr.global_rho,
                spearman_rho_mean_trajectory=sr.mean_trajectory_rho,
                spearman_rho_std_trajectory=sr.std_trajectory_rho,
                n_trajectories=sr.n_trajectories,
            )
            rows.append(row.model_dump())

    # Probe bundle rows
    if results.probe_bundles:
        for pb in results.probe_bundles:
            row = SummaryRow(
                **meta,
                target=pb.target_name,
                analysis="probe",
                r2_linear=pb.linear.r2,
                mae_linear=pb.linear.mae,
                baseline_mae=pb.linear.baseline_mae,
                r2_mlp=pb.mlp.r2,
                mae_mlp=pb.mlp.mae,
                r2_gap=pb.r2_gap,
                n_train=pb.linear.n_train,
                n_test=pb.linear.n_test,
            )
            rows.append(row.model_dump())

    # MI rows
    if results.mi:
        for mir in results.mi:
            row = SummaryRow(
                **meta,
                target=mir.target_name,
                analysis="mi",
                mi_bits=mir.mi_bits,
                mi_mode=mir.mode,
            )
            rows.append(row.model_dump())

    # RSA rows
    if results.rsa:
        for rsa_r in results.rsa:
            row = SummaryRow(
                **meta,
                target=rsa_r.target_name,
                analysis="rsa",
                rsa_score=rsa_r.rsa_score,
                rsa_n_pairs=rsa_r.n_pairs,
                notes="supplementary",
            )
            rows.append(row.model_dump())

    # UMAP rows
    if results.umap:
        for ur in results.umap:
            row = SummaryRow(
                **meta,
                target=ur.target_name,
                analysis="umap",
                umap_n_samples=ur.n_samples,
            )
            rows.append(row.model_dump())

    # Direction probe rows
    if results.direction_probe:
        dpb = results.direction_probe
        lin = dpb.linear
        row_lin = SummaryRow(
            **meta,
            target=dpb.target_name,
            analysis="direction_probe",
            n_train=lin.n_train,
            n_test=lin.n_test,
            n_valid=dpb.n_valid,
            n_filtered=dpb.n_filtered,
            cosine_sim_linear=lin.cosine_sim_test,
            mean_angular_error_deg_linear=lin.mean_angular_error_deg_test,
            r2_linear=lin.r2_mean_test,
        )
        rows.append(row_lin.model_dump())
        mlp = dpb.mlp
        row_mlp = SummaryRow(
            **meta,
            target=dpb.target_name,
            analysis="direction_probe",
            n_train=mlp.n_train,
            n_test=mlp.n_test,
            n_valid=dpb.n_valid,
            n_filtered=dpb.n_filtered,
            cosine_sim_mlp=mlp.cosine_sim_test,
            mean_angular_error_deg_mlp=mlp.mean_angular_error_deg_test,
            r2_mlp=mlp.r2_mean_test,
        )
        rows.append(row_mlp.model_dump())

    return rows


class AnalysisRunner:
    """Orchestrate multiple analyses on :class:`~lapa_geom.analysis.base.AlignedData`.

    Usage::

        runner = AnalysisRunner()
        out_dir = Path("outputs") / "my_run"
        results = runner.run(aligned, targets=["translation_mag_mm"], analyses=["spearman", "mi"], cfg=cfg, out_dir=out_dir)

    The runner writes ``results.json``, ``summary.csv``, and
    ``run_manifest.json`` to *out_dir*.  Optional ``umap_2d.csv`` and
    ``rsa.csv`` are written when the respective analyses are requested.
    """

    def run(
        self,
        aligned: AlignedData,
        targets: list[str],
        analyses: list[str],
        cfg: AnalysisConfig,
        out_dir: Path,
        *,
        run_id: Optional[str] = None,
        model_type: str = "",
        embed_mode: str = "",
        seq_mode: str = "",
    ) -> AnalysisResults:
        """Run all requested analyses and write outputs to *out_dir*.

        Args:
            aligned:   Aligned feature matrix + metadata.
            targets:   List of target metric names, e.g.
                       ``['translation_mag_mm', 'gripper_disp_mm']``.
            analyses:  Subset of
                       ``{'spearman', 'linear_probe', 'mlp_probe', 'mi', 'rsa', 'umap'}``.
            cfg:       Full :class:`~lapa_geom.config.AnalysisConfig`.
            out_dir:   Directory to write outputs.  Created if missing.
            run_id:    Optional run identifier.  Auto-generated if not supplied.

        Returns:
            :class:`~lapa_geom.analysis.schemas.AnalysisResults`.

        Raises:
            ValueError: If any analysis name is not recognised.
        """
        unknown = set(analyses) - _VALID_ANALYSES
        if unknown:
            raise ValueError(
                f"AnalysisRunner.run: unknown analysis name(s): {sorted(unknown)}. "
                f"Valid choices: {sorted(_VALID_ANALYSES)}"
            )

        ensure_dir(out_dir)
        ts = now_str()
        effective_run_id = run_id or make_run_id()

        spearman_results: list[SpearmanResult] = []
        probe_bundles: list[ProbeBundle] = []
        mi_results: list[MIResult] = []
        rsa_results: list[RSAResult] = []
        umap_results: list[UMAPResult] = []
        all_umap_rows: list[dict] = []
        all_rsa_rows: list[dict] = []
        direction_probe_bundle: Optional[DirectionProbeBundle] = None

        # For discrete code modes (post_vq_codes), one-hot expand the raw
        # integer codes into a continuous binary matrix so that all probes and
        # distance metrics receive a meaningful float representation.
        # The stored artifact always contains the compact raw codes; expansion
        # only happens inside this runner for analysis purposes.
        # vocab_size=8 matches _LAQ_CODEBOOK_SIZE in _laq_runner.py.
        if embed_mode == "post_vq_codes":
            X_for_analysis = _one_hot_slots(aligned.X, vocab_size=8)
        else:
            X_for_analysis = aligned.X

        # ------------------------------------------------------------------
        # Per-target analyses
        # ------------------------------------------------------------------
        for target in targets:
            y = extract_target(aligned, target)

            # Skip targets where too few valid (non-NaN) samples exist — e.g.
            # optical_flow_mag is absent in the CALVIN debug split.
            n_valid = int(sum(1 for v in y if v == v))  # NaN != NaN
            if n_valid < 2:
                import warnings
                warnings.warn(
                    f"[AnalysisRunner] Skipping target '{target}': only {n_valid} "
                    "non-NaN samples (need >= 2). This target will be absent from results."
                )
                continue

            if "spearman" in analyses:
                try:
                    sr = SpearmanAnalyzer().compute(
                        X_for_analysis,
                        y,
                        aligned.trajectory_ids,
                        aligned.sample_ids,
                        min_steps=cfg.spearman_min_steps_per_trajectory,
                        target_name=target,
                        model_type=model_type,
                        embed_mode=embed_mode,
                        seq_mode=seq_mode,
                    )
                    spearman_results.append(sr)
                except ValueError as _exc:
                    import warnings
                    warnings.warn(f"[AnalysisRunner] Spearman skipped for '{target}': {_exc}")

            if "linear_probe" in analyses or "mlp_probe" in analyses:
                lin = LinearProbeAnalyzer().compute(
                    X_for_analysis,
                    y,
                    test_frac=cfg.test_frac,
                    seed=cfg.seed,
                    standardize=cfg.standardize,
                    alpha=cfg.ridge_alpha,
                    target_name=target,
                    model_type=model_type,
                    embed_mode=embed_mode,
                    seq_mode=seq_mode,
                )
                _mlp_sizes = tuple([cfg.mlp_hidden_dim] * cfg.mlp_n_hidden_layers)
                mlp = MLPProbeAnalyzer().compute(
                    X_for_analysis,
                    y,
                    test_frac=cfg.test_frac,
                    seed=cfg.seed,
                    standardize=cfg.standardize,
                    hidden_layer_sizes=_mlp_sizes,
                    max_iter=cfg.mlp_max_iter,
                    target_name=target,
                    model_type=model_type,
                    embed_mode=embed_mode,
                    seq_mode=seq_mode,
                )
                bundle = ProbeBundle(linear=lin, mlp=mlp, target_name=target, model_type=model_type, embed_mode=embed_mode, seq_mode=seq_mode)
                probe_bundles.append(bundle)

            if "mi" in analyses:
                mir = MIAnalyzer().compute(
                    X_for_analysis,
                    y,
                    mode=cfg.mi_mode.value,
                    n_bins=cfg.mi_n_bins,
                    seed=cfg.seed,
                    target_name=target,
                    model_type=model_type,
                    embed_mode=embed_mode,
                    seq_mode=seq_mode,
                )
                mi_results.append(mir)

            if "rsa" in analyses:
                rsa_r = RSAAnalyzer().compute(
                    X_for_analysis,
                    y,
                    subsample_size=cfg.rsa_subsample_size,
                    feature_metric=cfg.rsa_feature_metric,
                    target_metric=cfg.rsa_target_metric,
                    seed=cfg.seed,
                    target_name=target,
                    model_type=model_type,
                    embed_mode=embed_mode,
                    seq_mode=seq_mode,
                )
                rsa_results.append(rsa_r)
                all_rsa_rows.append(rsa_r.model_dump())

            if "umap" in analyses:
                umap_result, coord_rows = UMAPAnalyzer().compute(
                    X_for_analysis,
                    y,
                    trajectory_ids=aligned.trajectory_ids,
                    sample_ids=aligned.sample_ids,
                    target_name=target,
                    n_neighbors=cfg.umap_n_neighbors,
                    min_dist=cfg.umap_min_dist,
                    metric=cfg.umap_metric,
                    random_state=cfg.umap_random_state,
                    subsample_size=cfg.umap_subsample_size,
                    model_type=model_type,
                    embed_mode=embed_mode,
                    seq_mode=seq_mode,
                )
                csv_rel = f"umap_2d_{target}.csv"
                umap_csv_path = out_dir / csv_rel
                save_csv(coord_rows, umap_csv_path)
                umap_result = umap_result.model_copy(update={"csv_path": csv_rel})
                umap_results.append(umap_result)
                all_umap_rows.extend(coord_rows)

        # ------------------------------------------------------------------
        # Direction probe (multi-output; triggered by target name)
        # ------------------------------------------------------------------
        if "translation_direction_unit" in targets and (
            "linear_probe" in analyses or "mlp_probe" in analyses
        ):
            def _get_dir_component(field: str) -> np.ndarray:
                vals = []
                for sid in aligned.sample_ids:
                    v = getattr(aligned.metrics_by_id[sid], field, None)
                    vals.append(float("nan") if v is None else float(v))
                return np.array(vals, dtype=np.float32)

            dir_x = _get_dir_component("translation_dir_x")
            dir_y = _get_dir_component("translation_dir_y")
            dir_z = _get_dir_component("translation_dir_z")

            Y_all = np.stack([dir_x, dir_y, dir_z], axis=1)  # (N, 3)
            valid_mask = np.isfinite(Y_all).all(axis=1)
            n_dir_valid = int(valid_mask.sum())
            n_dir_filtered = int(len(valid_mask) - n_dir_valid)

            if n_dir_valid < 4:
                import warnings as _warnings
                _warnings.warn(
                    f"[AnalysisRunner] Direction probe skipped: only {n_dir_valid} valid "
                    "direction samples after epsilon filtering (need >= 4)."
                )
            else:
                X_dir = X_for_analysis[valid_mask]
                Y_dir = Y_all[valid_mask]

                _dir_mlp_sizes = tuple([cfg.mlp_hidden_dim] * cfg.mlp_n_hidden_layers)
                lin_dir, mlp_dir = DirectionProbeAnalyzer().compute(
                    X_dir,
                    Y_dir,
                    test_frac=cfg.test_frac,
                    seed=cfg.seed,
                    standardize=cfg.standardize,
                    alpha=cfg.ridge_alpha,
                    hidden_layer_sizes=_dir_mlp_sizes,
                    max_iter=cfg.mlp_max_iter,
                    target_name="translation_direction_unit",
                    model_type=model_type,
                    embed_mode=embed_mode,
                    seq_mode=seq_mode,
                )
                direction_probe_bundle = DirectionProbeBundle(
                    linear=lin_dir,
                    mlp=mlp_dir,
                    n_valid=n_dir_valid,
                    n_filtered=n_dir_filtered,
                    target_name="translation_direction_unit",
                    model_type=model_type,
                    embed_mode=embed_mode,
                    seq_mode=seq_mode,
                )

        # ------------------------------------------------------------------
        # Assemble results
        # ------------------------------------------------------------------
        results = AnalysisResults(
            run_id=effective_run_id,
            model_type=model_type,
            embed_mode=embed_mode,
            seq_mode=seq_mode,
            spearman=spearman_results or None,
            probe_bundles=probe_bundles or None,
            mi=mi_results or None,
            rsa=rsa_results or None,
            umap=umap_results or None,
            direction_probe=direction_probe_bundle,
        )

        # ------------------------------------------------------------------
        # Write outputs
        # ------------------------------------------------------------------
        save_json(results.model_dump(), out_dir / "results.json")

        summary_rows = _summary_rows_from_results(results, ts)
        if summary_rows:
            save_csv(summary_rows, out_dir / "summary.csv")

        if all_rsa_rows:
            save_csv(all_rsa_rows, out_dir / "rsa.csv")

        # run_manifest.json
        manifest = {
            "run_id": effective_run_id,
            "timestamp": ts,
            "analyses": sorted(analyses),
            "targets": list(targets),
            "n_samples": int(aligned.X.shape[0]),
            "feature_dim": int(aligned.X.shape[1]),
            "config": {
                "test_frac": cfg.test_frac,
                "seed": cfg.seed,
                "standardize": cfg.standardize,
                "ridge_alpha": cfg.ridge_alpha,
                "mlp_hidden_dim": cfg.mlp_hidden_dim,
                "mlp_n_hidden_layers": cfg.mlp_n_hidden_layers,
                "mlp_max_iter": cfg.mlp_max_iter,
                "mi_mode": cfg.mi_mode.value,
                "mi_n_bins": cfg.mi_n_bins,
                "rsa_subsample_size": cfg.rsa_subsample_size,
                "rsa_feature_metric": cfg.rsa_feature_metric,
                "rsa_target_metric": cfg.rsa_target_metric,
                "umap_n_neighbors": cfg.umap_n_neighbors,
                "umap_min_dist": cfg.umap_min_dist,
                "umap_metric": cfg.umap_metric,
                "umap_subsample_size": cfg.umap_subsample_size,
                "umap_random_state": cfg.umap_random_state,
            },
        }
        save_json(manifest, out_dir / "run_manifest.json")

        return results
