"""Aggregated reporting helpers for analysis results.

Provides flat row extraction, grouping utilities, and paper-ready summary
table construction from one or more :class:`~lapa_geom.analysis.schemas.AnalysisResults`
bundles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from lapa_geom.analysis.schemas import AnalysisResults
from lapa_geom.utils.io import save_csv


def flatten_results(results: AnalysisResults) -> list[dict]:
    """Flatten all sub-results into a list of dicts, one per entry.

    Each dict includes metadata fields (``run_id``, ``model_type``,
    ``embed_mode``, ``seq_mode``) plus analysis-specific fields.  The
    ``analysis`` key identifies which sub-result type each row came from.

    Args:
        results: A single :class:`~lapa_geom.analysis.schemas.AnalysisResults`.

    Returns:
        List of flat dicts, one per analysis result entry.
    """
    rows: list[dict] = []
    meta: dict = {
        "run_id": results.run_id,
        "model_type": results.model_type,
        "embed_mode": results.embed_mode,
        "seq_mode": results.seq_mode,
    }

    if results.spearman:
        for sr in results.spearman:
            rows.append(
                {
                    **meta,
                    "analysis": "spearman",
                    "target": sr.target_name,
                    "global_rho": sr.global_rho,
                    "global_p": sr.global_p,
                    "mean_trajectory_rho": sr.mean_trajectory_rho,
                    "std_trajectory_rho": sr.std_trajectory_rho,
                    "n_trajectories": sr.n_trajectories,
                }
            )

    if results.probe_bundles:
        for pb in results.probe_bundles:
            rows.append(
                {
                    **meta,
                    "analysis": "probe",
                    "target": pb.target_name,
                    "r2_linear": pb.linear.r2,
                    "mae_linear": pb.linear.mae,
                    "r2_mlp": pb.mlp.r2,
                    "mae_mlp": pb.mlp.mae,
                    "r2_gap": pb.r2_gap,
                    "n_train": pb.linear.n_train,
                    "n_test": pb.linear.n_test,
                }
            )

    if results.mi:
        for mir in results.mi:
            rows.append(
                {
                    **meta,
                    "analysis": "mi",
                    "target": mir.target_name,
                    "mi_bits": mir.mi_bits,
                    "mode": mir.mode,
                }
            )

    if results.rsa:
        for rsa_r in results.rsa:
            rows.append(
                {
                    **meta,
                    "analysis": "rsa",
                    "target": rsa_r.target_name,
                    "rsa_score": rsa_r.rsa_score,
                    "p_value": rsa_r.p_value,
                    "n_pairs": rsa_r.n_pairs,
                    "supplementary": rsa_r.supplementary,
                }
            )

    if results.umap:
        for ur in results.umap:
            rows.append(
                {
                    **meta,
                    "analysis": "umap",
                    "target": ur.target_name,
                    "n_samples": ur.n_samples,
                    "feature_dim": ur.feature_dim,
                    "csv_path": ur.csv_path,
                }
            )

    return rows


def group_by_model(rows: list[dict]) -> dict[str, list[dict]]:
    """Group flat result rows by ``model_type``.

    Args:
        rows: Output of :func:`flatten_results`.

    Returns:
        Dict mapping ``model_type`` → list of matching rows.
    """
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        key = str(row.get("model_type", ""))
        grouped.setdefault(key, []).append(row)
    return grouped


def group_by_analysis(rows: list[dict]) -> dict[str, list[dict]]:
    """Group flat result rows by ``analysis`` type.

    Args:
        rows: Output of :func:`flatten_results`.

    Returns:
        Dict mapping ``analysis`` → list of matching rows.
    """
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        key = str(row.get("analysis", ""))
        grouped.setdefault(key, []).append(row)
    return grouped


def best_per_target(
    rows: list[dict],
    metric: str = "r2_linear",
) -> dict[str, dict]:
    """Return the best-scoring row for each unique ``target``.

    Args:
        rows:   Flat rows from :func:`flatten_results`.
        metric: Key to maximise.  Missing or ``None`` values are treated as
                ``-inf`` so rows without the metric are never selected.

    Returns:
        Dict mapping ``target`` → best row dict.
    """
    best: dict[str, dict] = {}
    for row in rows:
        target = str(row.get("target", ""))
        value = row.get(metric)
        if value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if target not in best or value > float(best[target].get(metric, float("-inf"))):
            best[target] = row
    return best


def paper_summary_table(results_list: list[AnalysisResults]) -> list[dict]:
    """Build a paper-ready summary table with one row per (model, embed, target).

    Columns: ``model_type``, ``embed_mode``, ``seq_mode``, ``target``,
    ``r2_linear``, ``mae_linear``, ``r2_mlp``, ``r2_gap``,
    ``spearman_mean_trajectory``, ``mi_bits``, ``rsa_score``, ``notes``.

    RSA entries are annotated with ``notes='supplementary'``.

    Args:
        results_list: Multiple :class:`~lapa_geom.analysis.schemas.AnalysisResults`
                      bundles (e.g., one per model variant).

    Returns:
        List of flat dicts.
    """
    # Key: (model_type, embed_mode, seq_mode, target)
    combined: dict[tuple, dict] = {}

    for results in results_list:
        m = results.model_type
        e = results.embed_mode
        s = results.seq_mode

        def _key(target: str) -> tuple:
            return (m, e, s, target)

        def _ensure(target: str) -> dict:
            k = _key(target)
            if k not in combined:
                combined[k] = {
                    "model_type": m,
                    "embed_mode": e,
                    "seq_mode": s,
                    "target": target,
                    "r2_linear": None,
                    "mae_linear": None,
                    "r2_mlp": None,
                    "r2_gap": None,
                    "spearman_mean_trajectory": None,
                    "mi_bits": None,
                    "rsa_score": None,
                    "notes": "",
                }
            return combined[k]

        if results.probe_bundles:
            for pb in results.probe_bundles:
                r = _ensure(pb.target_name)
                r["r2_linear"] = pb.linear.r2
                r["mae_linear"] = pb.linear.mae
                r["r2_mlp"] = pb.mlp.r2
                r["r2_gap"] = pb.r2_gap

        if results.spearman:
            for sr in results.spearman:
                r = _ensure(sr.target_name)
                r["spearman_mean_trajectory"] = sr.mean_trajectory_rho

        if results.mi:
            for mir in results.mi:
                r = _ensure(mir.target_name)
                r["mi_bits"] = mir.mi_bits

        if results.rsa:
            for rsa_r in results.rsa:
                r = _ensure(rsa_r.target_name)
                r["rsa_score"] = rsa_r.rsa_score
                existing_notes = r.get("notes", "")
                r["notes"] = (
                    (existing_notes + "; " if existing_notes else "") + "rsa=supplementary"
                )

    return list(combined.values())


def save_paper_table(rows: list[dict], path: Path) -> None:
    """Write the paper summary table to a CSV file.

    Args:
        rows: Output of :func:`paper_summary_table`.
        path: Destination path.

    Raises:
        ValueError: If *rows* is empty.
    """
    if not rows:
        raise ValueError("save_paper_table: rows is empty.")
    save_csv(rows, path)
