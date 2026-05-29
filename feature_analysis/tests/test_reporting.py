"""Tests for analysis/reporting.py: flatten, group, paper table helpers."""

from __future__ import annotations

import numpy as np
import pytest

from lapa_geom.analysis.reporting import (
    best_per_target,
    flatten_results,
    group_by_analysis,
    group_by_model,
    paper_summary_table,
    save_paper_table,
)
from lapa_geom.analysis.schemas import (
    AnalysisResults,
    MIResult,
    ProbeBundle,
    ProbeResult,
    RSAResult,
    SpearmanResult,
    UMAPResult,
)


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------


def _make_probe_result(target: str = "trans", probe_type: str = "linear") -> ProbeResult:
    return ProbeResult(
        r2=0.5,
        mae=2.0,
        baseline_mae=3.5,
        n_train=48,
        n_test=12,
        feature_dim=8,
        target_name=target,
        probe_type=probe_type,
    )


def _make_probe_bundle(target: str = "trans") -> ProbeBundle:
    return ProbeBundle(
        linear=_make_probe_result(target, "linear"),
        mlp=_make_probe_result(target, "mlp"),
        target_name=target,
    )


def _make_spearman(target: str = "trans") -> SpearmanResult:
    return SpearmanResult(
        global_rho=0.4,
        global_p=0.001,
        mean_trajectory_rho=0.35,
        std_trajectory_rho=0.05,
        median_trajectory_rho=0.36,
        n_trajectories=5,
        min_steps_used=4,
        per_trajectory_rhos={"t0": (0.4, 0.01)},
        target_name=target,
    )


def _make_mi(target: str = "trans") -> MIResult:
    return MIResult(mi_bits=0.8, mode="continuous_embedding", target_name=target)


def _make_rsa(target: str = "trans") -> RSAResult:
    return RSAResult(
        rsa_score=0.3,
        p_value=0.05,
        n_pairs=190,
        target_name=target,
        supplementary=True,
    )


def _make_umap(target: str = "trans") -> UMAPResult:
    return UMAPResult(
        n_samples=60,
        feature_dim=8,
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        random_state=42,
        target_name=target,
    )


def _make_results(
    run_id: str = "run_1",
    model_type: str = "lapa_rgb",
    embed_mode: str = "post_vq",
    target: str = "translation_mag_mm",
) -> AnalysisResults:
    return AnalysisResults(
        run_id=run_id,
        model_type=model_type,
        embed_mode=embed_mode,
        spearman=[_make_spearman(target)],
        probe_bundles=[_make_probe_bundle(target)],
        mi=[_make_mi(target)],
        rsa=[_make_rsa(target)],
        umap=[_make_umap(target)],
    )


# ---------------------------------------------------------------------------
# flatten_results
# ---------------------------------------------------------------------------


def test_flatten_results_returns_list():
    results = _make_results()
    rows = flatten_results(results)
    assert isinstance(rows, list)
    assert len(rows) > 0


def test_flatten_results_includes_all_analyses():
    results = _make_results()
    rows = flatten_results(results)
    analyses_present = {r["analysis"] for r in rows}
    assert "spearman" in analyses_present
    assert "probe" in analyses_present
    assert "mi" in analyses_present
    assert "rsa" in analyses_present
    assert "umap" in analyses_present


def test_flatten_results_metadata_forwarded():
    results = _make_results(model_type="my_model", embed_mode="pre_vq")
    rows = flatten_results(results)
    for row in rows:
        assert row["model_type"] == "my_model"
        assert row["embed_mode"] == "pre_vq"
        assert row["run_id"] == "run_1"


def test_flatten_rsa_supplementary_present():
    results = _make_results()
    rows = flatten_results(results)
    rsa_rows = [r for r in rows if r["analysis"] == "rsa"]
    assert len(rsa_rows) == 1
    assert rsa_rows[0]["supplementary"] is True


def test_flatten_empty_analyses_returns_empty():
    results = AnalysisResults(run_id="r", model_type="m")
    rows = flatten_results(results)
    assert rows == []


# ---------------------------------------------------------------------------
# group_by_model
# ---------------------------------------------------------------------------


def test_group_by_model_keys():
    rows = [
        {"model_type": "a", "x": 1},
        {"model_type": "b", "x": 2},
        {"model_type": "a", "x": 3},
    ]
    grouped = group_by_model(rows)
    assert set(grouped.keys()) == {"a", "b"}
    assert len(grouped["a"]) == 2
    assert len(grouped["b"]) == 1


def test_group_by_model_empty():
    assert group_by_model([]) == {}


# ---------------------------------------------------------------------------
# group_by_analysis
# ---------------------------------------------------------------------------


def test_group_by_analysis_keys():
    rows = [
        {"analysis": "spearman", "v": 1},
        {"analysis": "mi", "v": 2},
        {"analysis": "spearman", "v": 3},
    ]
    grouped = group_by_analysis(rows)
    assert set(grouped.keys()) == {"spearman", "mi"}
    assert len(grouped["spearman"]) == 2


# ---------------------------------------------------------------------------
# best_per_target
# ---------------------------------------------------------------------------


def test_best_per_target_selects_highest():
    rows = [
        {"target": "trans", "r2_linear": 0.3},
        {"target": "trans", "r2_linear": 0.7},
        {"target": "trans", "r2_linear": 0.5},
    ]
    best = best_per_target(rows, metric="r2_linear")
    assert best["trans"]["r2_linear"] == pytest.approx(0.7)


def test_best_per_target_multiple_targets():
    rows = [
        {"target": "trans", "r2_linear": 0.6},
        {"target": "grip", "r2_linear": 0.4},
        {"target": "grip", "r2_linear": 0.9},
    ]
    best = best_per_target(rows, metric="r2_linear")
    assert best["trans"]["r2_linear"] == pytest.approx(0.6)
    assert best["grip"]["r2_linear"] == pytest.approx(0.9)


def test_best_per_target_skips_none_values():
    rows = [
        {"target": "trans", "r2_linear": None},
        {"target": "trans", "r2_linear": 0.5},
    ]
    best = best_per_target(rows, metric="r2_linear")
    assert best["trans"]["r2_linear"] == pytest.approx(0.5)


def test_best_per_target_empty():
    assert best_per_target([], metric="r2_linear") == {}


# ---------------------------------------------------------------------------
# paper_summary_table
# ---------------------------------------------------------------------------


def test_paper_summary_table_columns():
    results = _make_results()
    table = paper_summary_table([results])
    assert len(table) == 1
    row = table[0]
    expected_cols = {
        "model_type", "embed_mode", "seq_mode", "target",
        "r2_linear", "mae_linear", "r2_mlp", "r2_gap",
        "spearman_mean_trajectory", "mi_bits", "rsa_score", "notes",
    }
    assert expected_cols.issubset(row.keys())


def test_paper_summary_table_rsa_labelled_supplementary():
    results = _make_results()
    table = paper_summary_table([results])
    row = table[0]
    assert "supplementary" in row["notes"]


def test_paper_summary_table_multiple_models():
    r1 = _make_results(model_type="model_a")
    r2 = _make_results(model_type="model_b", run_id="run_2")
    table = paper_summary_table([r1, r2])
    model_types = {row["model_type"] for row in table}
    assert "model_a" in model_types
    assert "model_b" in model_types


def test_paper_summary_table_multiple_targets():
    results = AnalysisResults(
        run_id="r",
        model_type="m",
        spearman=[_make_spearman("trans"), _make_spearman("grip")],
    )
    table = paper_summary_table([results])
    targets_present = {row["target"] for row in table}
    assert "trans" in targets_present
    assert "grip" in targets_present


def test_paper_summary_table_empty():
    table = paper_summary_table([])
    assert table == []


# ---------------------------------------------------------------------------
# save_paper_table
# ---------------------------------------------------------------------------


def test_save_paper_table_writes_csv(tmp_path):
    results = _make_results()
    table = paper_summary_table([results])
    path = tmp_path / "paper.csv"
    save_paper_table(table, path)
    assert path.exists()
    text = path.read_text()
    assert "model_type" in text
    assert "r2_linear" in text


def test_save_paper_table_empty_raises(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        save_paper_table([], tmp_path / "empty.csv")
