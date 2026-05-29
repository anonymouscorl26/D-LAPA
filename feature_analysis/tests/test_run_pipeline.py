"""Integration tests for PipelineRunner (end-to-end pipeline).

All tests use lightweight mock factories — no real CALVIN dataset is required.
The mock adapter yields deterministic synthetic FramePairSample objects.
The mock extractor produces deterministic random FeatureVectors.
The failing extractor simulates the honest NotImplementedError from LapaRgbExtractor.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest

from lapa_geom.config import (
    AnalysisConfig,
    CacheConfig,
    DatasetConfig,
    FeatureConfig,
    MetricConfig,
    OutputConfig,
    PipelineConfig,
)
from lapa_geom.data.base import BaseDatasetAdapter
from lapa_geom.data.sample import FramePairSample
from lapa_geom.features.base import BaseFeatureExtractor, FeatureVector
from lapa_geom.metrics.gt_computer import GroundTruthComputer
from lapa_geom.pipeline.artifacts import load_features_artifact, load_metrics_artifact
from lapa_geom.pipeline.manifest import load_manifest
from lapa_geom.pipeline.run_pipeline import (
    PipelineError,
    PipelineResult,
    PipelineRunner,
    PipelineStatus,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

N = 30  # number of synthetic samples
FEATURE_DIM = 8
_TRAJ_SIZE = 10  # samples per trajectory


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------


def _make_sample(i: int) -> FramePairSample:
    rng = np.random.default_rng(i)
    robot_obs = rng.uniform(-1.0, 1.0, size=15).astype(np.float32)
    delta = rng.uniform(-0.01, 0.01, size=15).astype(np.float32)
    return FramePairSample(
        rgb_t=rng.integers(0, 255, (32, 32, 3), dtype=np.uint8),
        rgb_t1=rng.integers(0, 255, (32, 32, 3), dtype=np.uint8),
        trajectory_id=f"traj_{i // _TRAJ_SIZE}",
        timestep=i % _TRAJ_SIZE,
        dataset_name="synthetic",
        sample_id=f"s{i:04d}",
        robot_obs_t=robot_obs,
        robot_obs_t1=(robot_obs + delta),
    )


# ---------------------------------------------------------------------------
# Mock adapter
# ---------------------------------------------------------------------------


class _MockAdapter(BaseDatasetAdapter):
    """Yields N deterministic FramePairSamples without touching disk."""

    def __init__(self, cfg: DatasetConfig, n: int = N) -> None:
        super().__init__(cfg)
        self._n = n

    def __len__(self) -> int:
        return self._n

    def __iter__(self) -> Iterator[FramePairSample]:
        for i in range(self._n):
            yield _make_sample(i)

    def validate(self) -> bool:
        return True

    @property
    def dataset_name(self) -> str:
        return self.config.name


def _mock_adapter_factory(cfg: DatasetConfig) -> _MockAdapter:
    return _MockAdapter(cfg)


# ---------------------------------------------------------------------------
# Mock extractor (succeeds)
# ---------------------------------------------------------------------------


class _MockExtractor(BaseFeatureExtractor):
    MODEL_TYPE = "mock_model"

    def load(self) -> None:
        self._model = "loaded"

    def extract(self, sample: FramePairSample) -> FeatureVector:
        rng = np.random.default_rng(int(sample.sample_id[1:]))
        feats = rng.standard_normal(FEATURE_DIM).astype(np.float32)
        return FeatureVector(
            features=feats,
            embed_mode="post_vq",
            seq_mode="per_step",
            sample_id=sample.sample_id,
            dataset_name=sample.dataset_name,
            model_type=self.MODEL_TYPE,
            metadata={"trajectory_id": sample.trajectory_id},
        )

    @property
    def feature_dim(self) -> int:
        return FEATURE_DIM

    @property
    def model_type(self) -> str:
        return self.MODEL_TYPE


def _mock_extractor_factory(cfg: FeatureConfig) -> _MockExtractor:
    return _MockExtractor(cfg)


# ---------------------------------------------------------------------------
# Failing extractor (simulates missing LAPA package)
# ---------------------------------------------------------------------------


class _FailingExtractor(BaseFeatureExtractor):
    MODEL_TYPE = "unavailable_model"

    def load(self) -> None:
        raise NotImplementedError(
            "Model package 'lapa' is not installed. "
            "Install it to enable feature extraction."
        )

    def extract(self, sample: FramePairSample) -> FeatureVector:
        raise NotImplementedError("Not loaded.")

    @property
    def feature_dim(self) -> int:
        raise NotImplementedError()

    @property
    def model_type(self) -> str:
        return self.MODEL_TYPE


def _failing_extractor_factory(cfg: FeatureConfig) -> _FailingExtractor:
    return _FailingExtractor(cfg)


# ---------------------------------------------------------------------------
# Config factory
# ---------------------------------------------------------------------------


def _make_cfg(
    tmp_path: Path,
    *,
    use_cache: bool = False,
    strict: bool = True,
    analyses: list[str] | None = None,
    targets: list[str] | None = None,
    force_recompute: bool = False,
) -> PipelineConfig:
    (tmp_path / "dataset").mkdir(exist_ok=True)
    return PipelineConfig(
        dataset=DatasetConfig(
            name="synthetic",
            root=tmp_path / "dataset",
            split="train",
        ),
        feature=FeatureConfig(model_type="mock_model"),
        metric=MetricConfig(compute_depth_change=False, compute_optical_flow=False),
        analysis=AnalysisConfig(
            enabled_analyses=analyses or ["spearman"],
            targets=targets or ["translation_mag_mm"],
            mlp_max_iter=20,
        ),
        output=OutputConfig(root=tmp_path / "outputs"),
        cache=CacheConfig(
            enabled=use_cache,
            force_recompute=force_recompute,
            cache_root=tmp_path / "cache",
        ),
        strict_pipeline=strict,
    )


def _runner(*, fail: bool = False) -> PipelineRunner:
    extractor_factory = _failing_extractor_factory if fail else _mock_extractor_factory
    return PipelineRunner(
        adapter_factory=_mock_adapter_factory,
        extractor_factory=extractor_factory,
    )


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------


def test_pipeline_success_status(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    result = _runner().run(cfg)
    assert result.status == PipelineStatus.SUCCESS


def test_pipeline_success_sample_counts(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    result = _runner().run(cfg)
    assert result.n_samples == N
    assert result.n_metrics_computed == N
    assert result.n_features_extracted == N


def test_pipeline_writes_run_manifest(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    result = _runner().run(cfg)
    manifest_path = result.out_dir / "run_manifest.json"
    assert manifest_path.exists()
    data = json.loads(manifest_path.read_text())
    assert data["status"] == "success"
    assert data["n_samples"] == N


def test_pipeline_writes_metrics_artifact(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    result = _runner().run(cfg)
    assert (result.out_dir / "metrics" / "metrics.csv").exists()


def test_pipeline_writes_features_artifact(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    result = _runner().run(cfg)
    assert (result.out_dir / "features" / "features.npz").exists()


def test_pipeline_writes_environment_txt(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    result = _runner().run(cfg)
    assert (result.out_dir / "environment.txt").exists()


def test_pipeline_returns_analysis_results(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    result = _runner().run(cfg)
    assert result.analysis_results is not None


def test_pipeline_sample_ids_consistent_across_metrics_and_features(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path)
    result = _runner().run(cfg)

    metrics_list = load_metrics_artifact(result.out_dir / "metrics")
    feature_list = load_features_artifact(result.out_dir / "features")

    metric_ids = {m.sample_id for m in metrics_list}
    feature_ids = {fv.sample_id for fv in feature_list}
    expected = {f"s{i:04d}" for i in range(N)}

    assert metric_ids == expected
    assert feature_ids == expected


# ---------------------------------------------------------------------------
# Invalid dataset root
# ---------------------------------------------------------------------------


def test_pipeline_raises_on_missing_dataset_root(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        dataset=DatasetConfig(
            name="synthetic",
            root=tmp_path / "DOES_NOT_EXIST",
            split="train",
        ),
        feature=FeatureConfig(model_type="mock_model"),
        output=OutputConfig(root=tmp_path / "outputs"),
    )
    with pytest.raises(PipelineError, match="does not exist"):
        _runner().run(cfg)


# ---------------------------------------------------------------------------
# Feature extraction failure — partial / failed
# ---------------------------------------------------------------------------


def test_pipeline_partial_when_features_fail_permissive(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, strict=False)
    result = _runner(fail=True).run(cfg)
    assert result.status == PipelineStatus.PARTIAL
    assert result.n_features_extracted == 0
    assert result.n_metrics_computed == N
    assert len(result.errors) > 0


def test_pipeline_failed_when_features_fail_strict(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, strict=True)
    result = _runner(fail=True).run(cfg)
    assert result.status == PipelineStatus.FAILED
    assert result.n_features_extracted == 0


def test_pipeline_partial_manifest_honest(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, strict=False)
    result = _runner(fail=True).run(cfg)
    m = load_manifest(result.out_dir)
    assert m.status == "partial"
    assert m.n_features_extracted == 0
    assert m.n_metrics_computed == N


def test_pipeline_failed_manifest_honest(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, strict=True)
    result = _runner(fail=True).run(cfg)
    m = load_manifest(result.out_dir)
    assert m.status == "failed"
    assert len(m.errors) > 0
    assert any("lapa" in e.lower() or "not installed" in e.lower() for e in m.errors)


def test_pipeline_partial_no_features_artifact(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, strict=False)
    result = _runner(fail=True).run(cfg)
    assert not (result.out_dir / "features").exists()


def test_pipeline_partial_metrics_artifact_still_written(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, strict=False)
    result = _runner(fail=True).run(cfg)
    assert (result.out_dir / "metrics" / "metrics.csv").exists()


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


def test_pipeline_cache_miss_on_first_run(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, use_cache=True)
    result = _runner().run(cfg, run_id="run1")
    assert result.metrics_cache_hit is False
    assert result.features_cache_hit is False


def test_pipeline_cache_hit_on_second_run(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, use_cache=True)
    r = _runner()
    r.run(cfg, run_id="run1")
    result = r.run(cfg, run_id="run2")
    assert result.metrics_cache_hit is True
    assert result.features_cache_hit is True


def test_pipeline_cache_hit_preserves_sample_count(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, use_cache=True)
    r = _runner()
    r.run(cfg, run_id="run1")
    result = r.run(cfg, run_id="run2")
    assert result.n_metrics_computed == N
    assert result.n_features_extracted == N


def test_pipeline_force_recompute_ignores_cache(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, use_cache=True)
    r = _runner()
    r.run(cfg, run_id="run1")
    # Second run with force_recompute
    cfg.cache.force_recompute = True
    result = r.run(cfg, run_id="run2")
    assert result.metrics_cache_hit is False
    assert result.features_cache_hit is False


def test_pipeline_cache_writes_to_cache_dir(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, use_cache=True)
    _runner().run(cfg, run_id="run1")
    cache_root = tmp_path / "cache"
    assert cache_root.exists()
    metrics_cache = list((cache_root / "metrics").iterdir())
    features_cache = list((cache_root / "features").iterdir())
    assert len(metrics_cache) > 0
    assert len(features_cache) > 0


# ---------------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------------


def test_pipeline_run_id_in_output_dir(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    result = _runner().run(cfg, run_id="my_run_001")
    assert "my_run_001" in str(result.out_dir)


def test_pipeline_auto_run_id_contains_dataset_name(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    result = _runner().run(cfg)
    assert "synthetic" in result.run_id


def test_pipeline_each_run_has_unique_output_dir(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    r = _runner()
    r1 = r.run(cfg, run_id="runA")
    r2 = r.run(cfg, run_id="runB")
    assert r1.out_dir != r2.out_dir
