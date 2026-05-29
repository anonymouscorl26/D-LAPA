"""Tests for pipeline/artifacts.py — feature and metric artifact serialisation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lapa_geom.features.base import FeatureVector
from lapa_geom.metrics.gt_computer import GroundTruthMetrics
from lapa_geom.pipeline.artifacts import (
    load_features_artifact,
    load_metrics_artifact,
    save_features_artifact,
    save_metrics_artifact,
)


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

N = 12
D = 16


def _make_feature_vectors(n: int = N, d: int = D) -> list[FeatureVector]:
    rng = np.random.default_rng(0)
    fvs: list[FeatureVector] = []
    for i in range(n):
        fv = FeatureVector(
            features=rng.standard_normal(d).astype(np.float32),
            embed_mode="post_vq",
            seq_mode="per_step",
            sample_id=f"s{i:04d}",
            dataset_name="synthetic",
            model_type="mock_model",
            metadata={"trajectory_id": f"traj_{i // 4}"},
        )
        fvs.append(fv)
    return fvs


def _make_metrics(n: int = N) -> list[GroundTruthMetrics]:
    rng = np.random.default_rng(1)
    result: list[GroundTruthMetrics] = []
    for i in range(n):
        m = GroundTruthMetrics(
            sample_id=f"s{i:04d}",
            dataset_name="synthetic",
            translation_mag_m=float(rng.uniform(0, 0.05)),
            translation_mag_mm=float(rng.uniform(0, 50)),
            z_translation_delta=float(rng.uniform(-0.02, 0.02)),
            gripper_disp_m=float(rng.uniform(0, 0.01)),
            gripper_disp_mm=float(rng.uniform(0, 10)),
            gripper_delta_signed=float(rng.uniform(-0.01, 0.01)),
            depth_change_mag=None,  # missing modality — should round-trip as None
            optical_flow_mag=None,
        )
        result.append(m)
    return result


# ---------------------------------------------------------------------------
# Feature artifact tests
# ---------------------------------------------------------------------------


def test_save_and_load_feature_artifact_roundtrip(tmp_path: Path) -> None:
    fvs = _make_feature_vectors()
    save_features_artifact(fvs, tmp_path)
    loaded = load_features_artifact(tmp_path)
    assert len(loaded) == N


def test_feature_artifact_sample_ids_preserved(tmp_path: Path) -> None:
    fvs = _make_feature_vectors()
    save_features_artifact(fvs, tmp_path)
    loaded = load_features_artifact(tmp_path)
    assert [fv.sample_id for fv in loaded] == [fv.sample_id for fv in fvs]


def test_feature_artifact_feature_values_preserved(tmp_path: Path) -> None:
    fvs = _make_feature_vectors()
    save_features_artifact(fvs, tmp_path)
    loaded = load_features_artifact(tmp_path)
    for orig, reloaded in zip(fvs, loaded):
        np.testing.assert_array_almost_equal(orig.features, reloaded.features, decimal=5)


def test_feature_artifact_trajectory_ids_preserved(tmp_path: Path) -> None:
    fvs = _make_feature_vectors()
    save_features_artifact(fvs, tmp_path)
    loaded = load_features_artifact(tmp_path)
    for orig, reloaded in zip(fvs, loaded):
        assert reloaded.metadata.get("trajectory_id") == orig.metadata.get(
            "trajectory_id"
        )


def test_feature_artifact_model_metadata_preserved(tmp_path: Path) -> None:
    fvs = _make_feature_vectors()
    save_features_artifact(fvs, tmp_path)
    loaded = load_features_artifact(tmp_path)
    assert loaded[0].model_type == "mock_model"
    assert loaded[0].embed_mode == "post_vq"
    assert loaded[0].seq_mode == "per_step"
    assert loaded[0].dataset_name == "synthetic"


def test_feature_artifact_creates_npz_and_json(tmp_path: Path) -> None:
    fvs = _make_feature_vectors()
    save_features_artifact(fvs, tmp_path)
    assert (tmp_path / "features.npz").exists()
    assert (tmp_path / "features_meta.json").exists()


def test_feature_artifact_empty_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        save_features_artifact([], tmp_path)


def test_load_feature_artifact_missing_npz_raises(tmp_path: Path) -> None:
    # Only write the sidecar, not the npz
    import json

    (tmp_path / "features_meta.json").write_text(json.dumps({"sample_ids": []}))
    with pytest.raises(FileNotFoundError):
        load_features_artifact(tmp_path)


def test_load_feature_artifact_missing_meta_raises(tmp_path: Path) -> None:
    fvs = _make_feature_vectors(1)
    save_features_artifact(fvs, tmp_path)
    (tmp_path / "features_meta.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_features_artifact(tmp_path)


# ---------------------------------------------------------------------------
# Metric artifact tests
# ---------------------------------------------------------------------------


def test_save_and_load_metric_artifact_roundtrip(tmp_path: Path) -> None:
    metrics = _make_metrics()
    save_metrics_artifact(metrics, tmp_path)
    loaded = load_metrics_artifact(tmp_path)
    assert len(loaded) == N


def test_metric_artifact_sample_ids_preserved(tmp_path: Path) -> None:
    metrics = _make_metrics()
    save_metrics_artifact(metrics, tmp_path)
    loaded = load_metrics_artifact(tmp_path)
    assert [m.sample_id for m in loaded] == [m.sample_id for m in metrics]


def test_metric_artifact_float_values_preserved(tmp_path: Path) -> None:
    metrics = _make_metrics()
    save_metrics_artifact(metrics, tmp_path)
    loaded = load_metrics_artifact(tmp_path)
    for orig, reloaded in zip(metrics, loaded):
        if orig.translation_mag_mm is not None:
            assert abs(reloaded.translation_mag_mm - orig.translation_mag_mm) < 1e-5
        if orig.gripper_disp_mm is not None:
            assert abs(reloaded.gripper_disp_mm - orig.gripper_disp_mm) < 1e-5


def test_metric_artifact_none_fields_roundtrip(tmp_path: Path) -> None:
    """None fields (missing modalities) must survive CSV round-trip as None."""
    metrics = _make_metrics()
    save_metrics_artifact(metrics, tmp_path)
    loaded = load_metrics_artifact(tmp_path)
    for reloaded in loaded:
        assert reloaded.depth_change_mag is None
        assert reloaded.optical_flow_mag is None


def test_metric_artifact_creates_csv_and_json(tmp_path: Path) -> None:
    metrics = _make_metrics()
    save_metrics_artifact(metrics, tmp_path)
    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "metrics_meta.json").exists()


def test_metric_artifact_empty_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        save_metrics_artifact([], tmp_path)


def test_load_metric_artifact_missing_csv_raises(tmp_path: Path) -> None:
    import json

    (tmp_path / "metrics_meta.json").write_text(json.dumps({}))
    with pytest.raises(FileNotFoundError):
        load_metrics_artifact(tmp_path)


def test_load_metric_artifact_missing_meta_raises(tmp_path: Path) -> None:
    metrics = _make_metrics(1)
    save_metrics_artifact(metrics, tmp_path)
    (tmp_path / "metrics_meta.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_metrics_artifact(tmp_path)


def test_metric_artifact_depth_change_unit_default(tmp_path: Path) -> None:
    metrics = _make_metrics(1)
    save_metrics_artifact(metrics, tmp_path)
    loaded = load_metrics_artifact(tmp_path)
    assert loaded[0].depth_change_unit == "native"
