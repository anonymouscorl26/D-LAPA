"""Tests for AnalysisRunner: orchestrates analyses and writes output files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lapa_geom.analysis.base import AlignedData
from lapa_geom.analysis.runner import AnalysisRunner
from lapa_geom.analysis.schemas import AnalysisResults
from lapa_geom.config import AnalysisConfig


# ---------------------------------------------------------------------------
# Minimal stubs
# ---------------------------------------------------------------------------


class _FakeMetrics:
    def __init__(self, sample_id: str, value: float = 1.0):
        self.sample_id = sample_id
        self.translation_mag_mm = value
        self.gripper_disp_mm = value * 0.5
        self.depth_change_mag = None
        self.optical_flow_mag = None
        self.translation_mag_m = value / 1000.0
        self.gripper_disp_m = value / 2000.0
        self.z_translation_delta = None
        self.gripper_delta_signed = None


def _make_aligned(n: int = 60, feature_dim: int = 8, seed: int = 0) -> AlignedData:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, feature_dim)).astype(np.float32)
    sample_ids = [f"s{i:04d}" for i in range(n)]
    traj_ids = [f"traj_{i // 10}" for i in range(n)]
    metrics_by_id = {
        f"s{i:04d}": _FakeMetrics(f"s{i:04d}", value=float(rng.uniform(0, 100)))
        for i in range(n)
    }
    return AlignedData(
        X=X,
        sample_ids=sample_ids,
        trajectory_ids=traj_ids,
        metrics_by_id=metrics_by_id,
    )


def _cfg(**kw) -> AnalysisConfig:
    defaults = dict(
        test_frac=0.2,
        seed=42,
        mlp_max_iter=50,
        rsa_subsample_size=20,
    )
    defaults.update(kw)
    return AnalysisConfig(**defaults)


# ---------------------------------------------------------------------------
# Basic run
# ---------------------------------------------------------------------------


def test_runner_returns_analysis_results(tmp_path):
    aligned = _make_aligned()
    cfg = _cfg()
    results = AnalysisRunner().run(
        aligned,
        targets=["translation_mag_mm"],
        analyses=["spearman"],
        cfg=cfg,
        out_dir=tmp_path / "run1",
    )
    assert isinstance(results, AnalysisResults)


def test_runner_spearman_populated(tmp_path):
    aligned = _make_aligned()
    results = AnalysisRunner().run(
        aligned,
        targets=["translation_mag_mm"],
        analyses=["spearman"],
        cfg=_cfg(),
        out_dir=tmp_path / "run1",
    )
    assert results.spearman is not None
    assert len(results.spearman) == 1
    assert results.spearman[0].target_name == "translation_mag_mm"


def test_runner_probes_populated(tmp_path):
    aligned = _make_aligned()
    results = AnalysisRunner().run(
        aligned,
        targets=["translation_mag_mm"],
        analyses=["linear_probe", "mlp_probe"],
        cfg=_cfg(),
        out_dir=tmp_path / "run1",
    )
    assert results.probe_bundles is not None
    assert len(results.probe_bundles) == 1


def test_runner_mi_populated(tmp_path):
    aligned = _make_aligned()
    results = AnalysisRunner().run(
        aligned,
        targets=["translation_mag_mm"],
        analyses=["mi"],
        cfg=_cfg(),
        out_dir=tmp_path / "run1",
    )
    assert results.mi is not None
    assert len(results.mi) == 1


def test_runner_rsa_populated(tmp_path):
    aligned = _make_aligned()
    results = AnalysisRunner().run(
        aligned,
        targets=["translation_mag_mm"],
        analyses=["rsa"],
        cfg=_cfg(),
        out_dir=tmp_path / "run1",
    )
    assert results.rsa is not None
    assert len(results.rsa) == 1
    assert results.rsa[0].supplementary is True


def test_runner_umap_populated(tmp_path):
    aligned = _make_aligned()
    results = AnalysisRunner().run(
        aligned,
        targets=["translation_mag_mm"],
        analyses=["umap"],
        cfg=_cfg(),
        out_dir=tmp_path / "run1",
    )
    assert results.umap is not None
    assert len(results.umap) == 1


# ---------------------------------------------------------------------------
# Multiple targets
# ---------------------------------------------------------------------------


def test_runner_multiple_targets(tmp_path):
    aligned = _make_aligned()
    results = AnalysisRunner().run(
        aligned,
        targets=["translation_mag_mm", "gripper_disp_mm"],
        analyses=["spearman"],
        cfg=_cfg(),
        out_dir=tmp_path / "run1",
    )
    assert results.spearman is not None
    assert len(results.spearman) == 2


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------


def test_runner_writes_results_json(tmp_path):
    aligned = _make_aligned()
    out_dir = tmp_path / "run1"
    AnalysisRunner().run(
        aligned,
        targets=["translation_mag_mm"],
        analyses=["spearman"],
        cfg=_cfg(),
        out_dir=out_dir,
    )
    results_file = out_dir / "results.json"
    assert results_file.exists()
    data = json.loads(results_file.read_text())
    assert "run_id" in data


def test_runner_writes_summary_csv(tmp_path):
    aligned = _make_aligned()
    out_dir = tmp_path / "run1"
    AnalysisRunner().run(
        aligned,
        targets=["translation_mag_mm"],
        analyses=["spearman"],
        cfg=_cfg(),
        out_dir=out_dir,
    )
    csv_file = out_dir / "summary.csv"
    assert csv_file.exists()
    text = csv_file.read_text()
    assert "spearman" in text


def test_runner_writes_manifest(tmp_path):
    aligned = _make_aligned()
    out_dir = tmp_path / "run1"
    AnalysisRunner().run(
        aligned,
        targets=["translation_mag_mm"],
        analyses=["spearman", "mi"],
        cfg=_cfg(),
        out_dir=out_dir,
    )
    manifest_file = out_dir / "run_manifest.json"
    assert manifest_file.exists()
    manifest = json.loads(manifest_file.read_text())
    assert "timestamp" in manifest
    assert "analyses" in manifest
    assert "targets" in manifest
    assert "spearman" in manifest["analyses"]


def test_runner_manifest_contains_targets(tmp_path):
    aligned = _make_aligned()
    out_dir = tmp_path / "run1"
    AnalysisRunner().run(
        aligned,
        targets=["translation_mag_mm", "gripper_disp_mm"],
        analyses=["spearman"],
        cfg=_cfg(),
        out_dir=out_dir,
    )
    manifest = json.loads((out_dir / "run_manifest.json").read_text())
    assert "translation_mag_mm" in manifest["targets"]
    assert "gripper_disp_mm" in manifest["targets"]


def test_runner_writes_umap_csv(tmp_path):
    aligned = _make_aligned()
    out_dir = tmp_path / "run1"
    AnalysisRunner().run(
        aligned,
        targets=["translation_mag_mm"],
        analyses=["umap"],
        cfg=_cfg(),
        out_dir=out_dir,
    )
    umap_files = list(out_dir.glob("umap_2d_*.csv"))
    assert len(umap_files) == 1
    text = umap_files[0].read_text()
    assert "umap_x" in text


def test_runner_writes_rsa_csv(tmp_path):
    aligned = _make_aligned()
    out_dir = tmp_path / "run1"
    AnalysisRunner().run(
        aligned,
        targets=["translation_mag_mm"],
        analyses=["rsa"],
        cfg=_cfg(),
        out_dir=out_dir,
    )
    assert (out_dir / "rsa.csv").exists()
    text = (out_dir / "rsa.csv").read_text()
    assert "rsa_score" in text


# ---------------------------------------------------------------------------
# Manifest config snapshot
# ---------------------------------------------------------------------------


def test_runner_manifest_config_snapshot(tmp_path):
    aligned = _make_aligned()
    out_dir = tmp_path / "run1"
    cfg = _cfg(seed=99, test_frac=0.3)
    AnalysisRunner().run(
        aligned, targets=["translation_mag_mm"], analyses=["spearman"],
        cfg=cfg, out_dir=out_dir,
    )
    manifest = json.loads((out_dir / "run_manifest.json").read_text())
    assert manifest["config"]["seed"] == 99
    assert manifest["config"]["test_frac"] == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_runner_unknown_analysis_raises():
    aligned = _make_aligned()
    with pytest.raises(ValueError, match="unknown analysis"):
        AnalysisRunner().run(
            aligned,
            targets=["translation_mag_mm"],
            analyses=["bogus_analysis"],
            cfg=_cfg(),
            out_dir=Path("/tmp/should_not_be_created"),
        )


def test_runner_run_id_forwarded(tmp_path):
    aligned = _make_aligned()
    out_dir = tmp_path / "custom_run"
    results = AnalysisRunner().run(
        aligned,
        targets=["translation_mag_mm"],
        analyses=["spearman"],
        cfg=_cfg(),
        out_dir=out_dir,
        run_id="my_custom_run_id",
    )
    assert results.run_id == "my_custom_run_id"
