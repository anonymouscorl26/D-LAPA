"""CLI smoke tests for the 'analyse' command (Pass 5)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from lapa_geom.cli import app

runner = CliRunner()


def _write_features_json(path: Path, n: int = 60, feature_dim: int = 8, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n):
        traj_id = f"traj_{i // 10}"
        records.append({
            "sample_id": f"s{i:04d}",
            "features": rng.standard_normal(feature_dim).astype(float).tolist(),
            "embed_mode": "post_vq",
            "seq_mode": "per_step",
            "dataset_name": "synthetic",
            "model_type": "test_model",
            "metadata": {"trajectory_id": traj_id},
        })
    path.write_text(json.dumps(records))


def _write_metrics_json(path: Path, n: int = 60, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n):
        records.append({
            "sample_id": f"s{i:04d}",
            "dataset_name": "synthetic",
            "translation_mag_mm": float(rng.uniform(0, 100)),
            "translation_mag_m": float(rng.uniform(0, 0.1)),
            "gripper_disp_mm": float(rng.uniform(0, 50)),
            "gripper_disp_m": float(rng.uniform(0, 0.05)),
            "depth_change_mag": float(rng.uniform(0, 1)),
            "z_translation_delta": None,
            "gripper_delta_signed": None,
            "optical_flow_mag": None,
            "depth_change_unit": "native",
            "metadata": {},
        })
    path.write_text(json.dumps(records))


@pytest.fixture
def tmp_inputs(tmp_path):
    fv_path = tmp_path / "features.json"
    m_path = tmp_path / "metrics.json"
    _write_features_json(fv_path)
    _write_metrics_json(m_path)
    return fv_path, m_path, tmp_path


def test_analyse_command_exits_zero(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    result = runner.invoke(app, [
        "analyse",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out / "outputs"),
        "--model-type", "test_model",
        "--targets", "translation_mag_mm",
        "--analyses", "spearman,linear_probe,mlp_probe,mi",
        "--mlp-max-iter", "50",
    ])
    assert result.exit_code == 0, result.output


def test_analyse_writes_results_json(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    out_dir = out / "outputs"
    runner.invoke(app, [
        "analyse",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out_dir),
        "--targets", "translation_mag_mm",
        "--analyses", "linear_probe",
    ])
    result_files = list(out_dir.rglob("results.json"))
    assert len(result_files) == 1
    data = json.loads(result_files[0].read_text())
    assert "run_id" in data


def test_analyse_writes_summary_csv(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    out_dir = out / "outputs"
    runner.invoke(app, [
        "analyse",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out_dir),
        "--targets", "translation_mag_mm",
        "--analyses", "linear_probe",
    ])
    csv_files = list(out_dir.rglob("summary.csv"))
    assert len(csv_files) == 1
    text = csv_files[0].read_text()
    assert "r2_linear" in text


def test_analyse_writes_config_json(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    out_dir = out / "outputs"
    runner.invoke(app, [
        "analyse",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out_dir),
        "--targets", "translation_mag_mm",
        "--analyses", "spearman",
    ])
    config_files = list(out_dir.rglob("config.json"))
    assert len(config_files) == 1
    cfg = json.loads(config_files[0].read_text())
    assert "targets" in cfg


def test_analyse_spearman_only(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    out_dir = out / "outputs"
    result = runner.invoke(app, [
        "analyse",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out_dir),
        "--targets", "translation_mag_mm",
        "--analyses", "spearman",
        "--min-traj-steps", "4",
    ])
    assert result.exit_code == 0


def test_analyse_mi_token_identity_mode(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    out_dir = out / "outputs"
    result = runner.invoke(app, [
        "analyse",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out_dir),
        "--targets", "translation_mag_mm",
        "--analyses", "mi",
        "--mi-mode", "token_identity",
        "--mi-n-bins", "4",
    ])
    assert result.exit_code == 0


def test_analyse_multiple_targets(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    out_dir = out / "outputs"
    result = runner.invoke(app, [
        "analyse",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out_dir),
        "--targets", "translation_mag_mm,gripper_disp_mm",
        "--analyses", "linear_probe",
    ])
    assert result.exit_code == 0
    csv_files = list(out_dir.rglob("summary.csv"))
    text = csv_files[0].read_text()
    # Should have header + at least 2 rows
    lines = [l for l in text.strip().splitlines() if l]
    assert len(lines) >= 3  # header + 2 targets


def test_analyse_invalid_target_skipped(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    out_dir = out / "outputs"
    result = runner.invoke(app, [
        "analyse",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out_dir),
        "--targets", "not_a_real_target",
        "--analyses", "linear_probe",
    ])
    # Should exit cleanly (SKIP message) but not crash
    assert result.exit_code == 0


# ---------------------------------------------------------------------------
# sweep command (Pass 6)
# ---------------------------------------------------------------------------


def test_sweep_exits_zero(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    result = runner.invoke(app, [
        "sweep",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out / "sweep_out"),
        "--targets", "translation_mag_mm",
        "--analyses", "spearman",
    ])
    assert result.exit_code == 0, result.output


def test_sweep_writes_results_json(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    out_dir = out / "sweep_out"
    runner.invoke(app, [
        "sweep",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out_dir),
        "--targets", "translation_mag_mm",
        "--analyses", "spearman",
    ])
    result_files = list(out_dir.rglob("results.json"))
    assert len(result_files) == 1
    data = json.loads(result_files[0].read_text())
    assert "run_id" in data


def test_sweep_writes_manifest(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    out_dir = out / "sweep_out"
    runner.invoke(app, [
        "sweep",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out_dir),
        "--targets", "translation_mag_mm",
        "--analyses", "spearman",
    ])
    manifest_files = list(out_dir.rglob("run_manifest.json"))
    assert len(manifest_files) == 1
    manifest = json.loads(manifest_files[0].read_text())
    assert "timestamp" in manifest
    assert "spearman" in manifest["analyses"]


def test_sweep_rsa_included(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    out_dir = out / "sweep_rsa"
    result = runner.invoke(app, [
        "sweep",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out_dir),
        "--targets", "translation_mag_mm",
        "--analyses", "rsa",
        "--rsa-subsample", "20",
    ])
    assert result.exit_code == 0, result.output
    rsa_files = list(out_dir.rglob("rsa.csv"))
    assert len(rsa_files) == 1


def test_sweep_multiple_analyses(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    out_dir = out / "sweep_multi"
    result = runner.invoke(app, [
        "sweep",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out_dir),
        "--targets", "translation_mag_mm",
        "--analyses", "spearman,linear_probe,mlp_probe,mi,rsa",
    ])
    assert result.exit_code == 0, result.output


# ---------------------------------------------------------------------------
# umap command (Pass 6)
# ---------------------------------------------------------------------------


def test_umap_command_exits_zero(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    result = runner.invoke(app, [
        "umap",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out / "umap_out"),
        "--target", "translation_mag_mm",
        "--seed", "42",
    ])
    assert result.exit_code == 0, result.output


def test_umap_command_writes_csv(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    out_dir = out / "umap_out"
    runner.invoke(app, [
        "umap",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out_dir),
        "--target", "translation_mag_mm",
    ])
    csv_files = list(out_dir.rglob("umap_2d_*.csv"))
    assert len(csv_files) == 1
    text = csv_files[0].read_text()
    assert "umap_x" in text
    assert "umap_y" in text


def test_umap_command_writes_result_json(tmp_inputs):
    fv_path, m_path, out = tmp_inputs
    out_dir = out / "umap_out2"
    runner.invoke(app, [
        "umap",
        "--features-json", str(fv_path),
        "--metrics-json", str(m_path),
        "--output-dir", str(out_dir),
        "--target", "translation_mag_mm",
    ])
    json_files = list(out_dir.rglob("umap_result.json"))
    assert len(json_files) == 1
    data = json.loads(json_files[0].read_text())
    assert "n_samples" in data
    assert "feature_dim" in data

