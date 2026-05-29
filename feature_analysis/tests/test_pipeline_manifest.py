"""Tests for pipeline/manifest.py — RunManifest serialisation and provenance."""

from __future__ import annotations

from pathlib import Path

import pytest

from lapa_geom.config import DatasetConfig, FeatureConfig, PipelineConfig
from lapa_geom.pipeline.manifest import (
    RunManifest,
    build_manifest,
    load_manifest,
    write_manifest,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_cfg(targets: list[str] | None = None) -> PipelineConfig:
    cfg = PipelineConfig(
        dataset=DatasetConfig(name="calvin", root=Path("/tmp/fake"), split="train"),
        feature=FeatureConfig(model_type="lapa_rgb"),
    )
    if targets is not None:
        cfg.analysis.targets = targets
    return cfg


def _make_manifest(
    out_dir: Path,
    *,
    status: str = "success",
    warnings: list[str] | None = None,
    errors: list[str] | None = None,
    n_samples: int = 60,
    n_metrics: int = 60,
    n_features: int = 60,
) -> RunManifest:
    cfg = _make_cfg()
    return build_manifest(
        run_id="test_run_001",
        timestamp="2026-04-26__12-00-00",
        cfg=cfg,
        out_dir=out_dir,
        status=status,
        warnings=warnings,
        errors=errors,
        n_samples=n_samples,
        n_metrics_computed=n_metrics,
        n_features_extracted=n_features,
    )


# ---------------------------------------------------------------------------
# Round-trip serialisation
# ---------------------------------------------------------------------------


def test_manifest_write_and_load_roundtrip(tmp_path: Path) -> None:
    m = _make_manifest(tmp_path)
    write_manifest(m, tmp_path)
    m2 = load_manifest(tmp_path)
    assert m2.run_id == m.run_id
    assert m2.timestamp == m.timestamp


def test_manifest_json_numeric_fields_preserved(tmp_path: Path) -> None:
    m = _make_manifest(tmp_path, n_samples=99, n_metrics=88, n_features=77)
    write_manifest(m, tmp_path)
    m2 = load_manifest(tmp_path)
    assert m2.n_samples == 99
    assert m2.n_metrics_computed == 88
    assert m2.n_features_extracted == 77


def test_manifest_file_is_valid_json(tmp_path: Path) -> None:
    import json

    m = _make_manifest(tmp_path)
    write_manifest(m, tmp_path)
    data = json.loads((tmp_path / "run_manifest.json").read_text())
    assert isinstance(data, dict)
    assert "run_id" in data
    assert "status" in data


# ---------------------------------------------------------------------------
# Required fields
# ---------------------------------------------------------------------------


def test_manifest_dataset_fields(tmp_path: Path) -> None:
    m = _make_manifest(tmp_path)
    write_manifest(m, tmp_path)
    m2 = load_manifest(tmp_path)
    assert m2.dataset_name == "calvin"
    assert m2.split == "train"
    assert m2.data_root == "/tmp/fake"


def test_manifest_feature_fields(tmp_path: Path) -> None:
    m = _make_manifest(tmp_path)
    write_manifest(m, tmp_path)
    m2 = load_manifest(tmp_path)
    assert m2.model_type == "lapa_rgb"
    assert m2.embed_mode == "post_vq"
    assert m2.seq_mode == "per_step"


def test_manifest_status_field(tmp_path: Path) -> None:
    m = _make_manifest(tmp_path, status="success")
    write_manifest(m, tmp_path)
    assert load_manifest(tmp_path).status == "success"


def test_manifest_warnings_and_errors_are_lists(tmp_path: Path) -> None:
    m = _make_manifest(tmp_path)
    write_manifest(m, tmp_path)
    m2 = load_manifest(tmp_path)
    assert isinstance(m2.warnings, list)
    assert isinstance(m2.errors, list)


def test_manifest_software_versions_is_dict(tmp_path: Path) -> None:
    m = _make_manifest(tmp_path)
    write_manifest(m, tmp_path)
    m2 = load_manifest(tmp_path)
    assert isinstance(m2.software_versions, dict)
    # Python version should always be present
    assert "python" in m2.software_versions


# ---------------------------------------------------------------------------
# Honest partial and failed states
# ---------------------------------------------------------------------------


def test_partial_failure_status_preserved(tmp_path: Path) -> None:
    w = ["Feature extraction unavailable: model package not installed."]
    m = _make_manifest(tmp_path, status="partial", warnings=w, n_features=0)
    write_manifest(m, tmp_path)
    m2 = load_manifest(tmp_path)
    assert m2.status == "partial"
    assert m2.n_features_extracted == 0
    assert any("Feature extraction" in msg for msg in m2.warnings)


def test_failed_status_with_errors(tmp_path: Path) -> None:
    e = ["Dataset root does not exist: /nonexistent"]
    m = _make_manifest(
        tmp_path, status="failed", errors=e, n_metrics=0, n_features=0
    )
    write_manifest(m, tmp_path)
    m2 = load_manifest(tmp_path)
    assert m2.status == "failed"
    assert len(m2.errors) == 1
    assert "does not exist" in m2.errors[0]


# ---------------------------------------------------------------------------
# Cache fields
# ---------------------------------------------------------------------------


def test_manifest_cache_hit_fields_default_false(tmp_path: Path) -> None:
    m = _make_manifest(tmp_path)
    assert m.metrics_cache_hit is False
    assert m.features_cache_hit is False


def test_manifest_cache_hit_fields_can_be_true(tmp_path: Path) -> None:
    cfg = _make_cfg()
    m = build_manifest(
        run_id="r1",
        timestamp="2026-01-01__00-00-00",
        cfg=cfg,
        out_dir=tmp_path,
        metrics_cache_hit=True,
        features_cache_hit=True,
        metrics_cache_key="abc123",
        features_cache_key="def456",
    )
    write_manifest(m, tmp_path)
    m2 = load_manifest(tmp_path)
    assert m2.metrics_cache_hit is True
    assert m2.features_cache_hit is True
    assert m2.metrics_cache_key == "abc123"
    assert m2.features_cache_key == "def456"


# ---------------------------------------------------------------------------
# Selected targets
# ---------------------------------------------------------------------------


def test_manifest_selected_targets_preserved(tmp_path: Path) -> None:
    cfg = _make_cfg(targets=["translation_mag_mm"])
    m = build_manifest(
        run_id="r",
        timestamp="2026-01-01__00-00-00",
        cfg=cfg,
        out_dir=tmp_path,
    )
    write_manifest(m, tmp_path)
    m2 = load_manifest(tmp_path)
    assert "translation_mag_mm" in m2.selected_targets


# ---------------------------------------------------------------------------
# environment.txt
# ---------------------------------------------------------------------------


def test_environment_txt_is_written(tmp_path: Path) -> None:
    m = _make_manifest(tmp_path)
    write_manifest(m, tmp_path)
    env_file = tmp_path / "environment.txt"
    assert env_file.exists()
    text = env_file.read_text()
    assert "python" in text.lower()


def test_environment_txt_has_run_id_comment(tmp_path: Path) -> None:
    m = _make_manifest(tmp_path)
    write_manifest(m, tmp_path)
    text = (tmp_path / "environment.txt").read_text()
    assert m.run_id in text


# ---------------------------------------------------------------------------
# FileNotFoundError when manifest absent
# ---------------------------------------------------------------------------


def test_load_manifest_raises_when_file_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path)
