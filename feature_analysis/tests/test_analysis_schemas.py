"""Tests for analysis/schemas.py result containers."""

from __future__ import annotations

import pytest

from lapa_geom.analysis.schemas import (
    AnalysisResults,
    MIResult,
    ProbeBundle,
    ProbeResult,
    SpearmanResult,
    SummaryRow,
)


# ---------------------------------------------------------------------------
# SpearmanResult
# ---------------------------------------------------------------------------


def _make_spearman(**kw) -> SpearmanResult:
    defaults = dict(
        global_rho=0.41,
        global_p=0.001,
        mean_trajectory_rho=0.38,
        std_trajectory_rho=0.05,
        median_trajectory_rho=0.39,
        n_trajectories=20,
        min_steps_used=4,
        per_trajectory_rhos={"traj0": (0.4, 0.01), "traj1": (0.36, 0.02)},
        target_name="translation_mag_mm",
    )
    defaults.update(kw)
    return SpearmanResult(**defaults)


def test_spearman_result_basic():
    sr = _make_spearman()
    assert sr.global_rho == pytest.approx(0.41)
    assert sr.n_trajectories == 20
    assert "traj0" in sr.per_trajectory_rhos


def test_spearman_result_json_roundtrip():
    sr = _make_spearman()
    d = sr.model_dump()
    sr2 = SpearmanResult(**d)
    assert sr2.global_rho == pytest.approx(sr.global_rho)


def test_spearman_result_defaults_empty_metadata():
    sr = _make_spearman()
    assert sr.model_type == ""
    assert sr.embed_mode == ""


# ---------------------------------------------------------------------------
# ProbeResult
# ---------------------------------------------------------------------------


def _make_probe(**kw) -> ProbeResult:
    defaults = dict(
        r2=0.39,
        mae=1.2,
        baseline_mae=2.0,
        n_train=80,
        n_test=20,
        feature_dim=64,
        target_name="translation_mag_mm",
        probe_type="linear",
    )
    defaults.update(kw)
    return ProbeResult(**defaults)


def test_probe_result_fields():
    pr = _make_probe()
    assert pr.r2 == pytest.approx(0.39)
    assert pr.n_train == 80
    assert pr.probe_type == "linear"


def test_probe_result_json_roundtrip():
    pr = _make_probe()
    pr2 = ProbeResult(**pr.model_dump())
    assert pr2.r2 == pytest.approx(pr.r2)


# ---------------------------------------------------------------------------
# ProbeBundle
# ---------------------------------------------------------------------------


def test_probe_bundle_r2_gap_computed():
    lin = _make_probe(r2=0.39, probe_type="linear")
    mlp = _make_probe(r2=0.45, probe_type="mlp")
    bundle = ProbeBundle(linear=lin, mlp=mlp, target_name="translation_mag_mm")
    assert bundle.r2_gap == pytest.approx(0.45 - 0.39, abs=1e-9)


def test_probe_bundle_r2_gap_in_serialised():
    lin = _make_probe(r2=0.30, probe_type="linear")
    mlp = _make_probe(r2=0.50, probe_type="mlp")
    bundle = ProbeBundle(linear=lin, mlp=mlp, target_name="x")
    d = bundle.model_dump()
    assert "r2_gap" in d
    assert d["r2_gap"] == pytest.approx(0.20, abs=1e-9)


def test_probe_bundle_negative_gap_allowed():
    lin = _make_probe(r2=0.50, probe_type="linear")
    mlp = _make_probe(r2=0.40, probe_type="mlp")
    bundle = ProbeBundle(linear=lin, mlp=mlp, target_name="x")
    assert bundle.r2_gap < 0


# ---------------------------------------------------------------------------
# MIResult
# ---------------------------------------------------------------------------


def test_mi_result_continuous():
    mi = MIResult(mi_bits=0.61, mode="continuous_embedding", target_name="depth_change_mag")
    assert mi.mi_bits == pytest.approx(0.61)
    assert mi.n_bins is None


def test_mi_result_token_identity():
    mi = MIResult(mi_bits=0.5, mode="token_identity", n_bins=4, target_name="x")
    assert mi.n_bins == 4


def test_mi_result_json_roundtrip():
    mi = MIResult(mi_bits=1.0, mode="continuous_embedding", target_name="y")
    mi2 = MIResult(**mi.model_dump())
    assert mi2.mi_bits == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# AnalysisResults
# ---------------------------------------------------------------------------


def test_analysis_results_empty():
    ar = AnalysisResults(run_id="test_run")
    assert ar.spearman is None
    assert ar.probe_bundles is None
    assert ar.mi is None


def test_analysis_results_with_data():
    sr = _make_spearman()
    ar = AnalysisResults(run_id="r1", spearman=[sr])
    d = ar.model_dump()
    assert d["spearman"][0]["global_rho"] == pytest.approx(0.41)


# ---------------------------------------------------------------------------
# SummaryRow
# ---------------------------------------------------------------------------


def test_summary_row_defaults():
    row = SummaryRow()
    assert row.timestamp == ""
    assert row.r2_linear is None
    assert row.mi_bits is None


def test_summary_row_fields():
    row = SummaryRow(
        timestamp="2025-01-01__12-00-00",
        model_type="lapa_rgb",
        target="translation_mag_mm",
        analysis="probe_bundle",
        n_train=80,
        n_test=20,
        r2_linear=0.39,
        r2_mlp=0.45,
        r2_gap=0.06,
    )
    assert row.r2_gap == pytest.approx(0.06)
    assert row.n_train == 80


def test_summary_row_all_required_columns_present():
    expected = {
        "timestamp", "model_type", "embed_mode", "seq_mode",
        "target", "analysis", "n_train", "n_test",
        "r2_linear", "mae_linear", "baseline_mae",
        "r2_mlp", "mae_mlp", "r2_gap",
        "spearman_rho_global", "spearman_rho_mean_trajectory",
        "spearman_rho_std_trajectory", "n_trajectories",
        "mi_bits", "mi_mode", "notes",
    }
    fields = set(SummaryRow.model_fields.keys())
    missing = expected - fields
    assert not missing, f"Missing fields in SummaryRow: {missing}"
