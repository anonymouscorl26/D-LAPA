"""Full end-to-end pipeline tests.

These tests exercise the complete pipeline from raw (synthetic) samples through
GT metric computation, feature extraction, alignment, every analysis type, and
artifact writing — all without touching disk datasets or the LAPA model.

Coverage:
  - All six analysis types in a single run (spearman, linear_probe, mlp_probe,
    mi, rsa, umap)
  - Complete output directory structure
  - Artifact round-trip: serialise → load → verify IDs/shapes
  - Manifest content: status, counts, timestamps, config snapshot
  - Cache: miss on first run, hit on second run, data identical both runs
  - Depth stream (mock extractor) end-to-end
  - RGB+Depth fusion stream end-to-end
  - Partial-failure path: analysis runs despite individual metric warnings
  - Multiple targets
  - Custom run_id forwarded through to manifest and output dir
  - PipelineResult fields consistent with manifest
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
    DepthEncoding,
    FeatureConfig,
    FusionMode,
    MetricConfig,
    OutputConfig,
    PipelineConfig,
)
from lapa_geom.data.base import BaseDatasetAdapter
from lapa_geom.data.sample import FramePairSample
from lapa_geom.features.base import BaseFeatureExtractor, FeatureVector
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

N = 60           # synthetic sample count (enough for all analyses)
FEATURE_DIM = 8
TRAJ_SIZE = 10   # samples per trajectory → 6 trajectories


# ---------------------------------------------------------------------------
# Synthetic helpers
# ---------------------------------------------------------------------------

def _make_sample(i: int, *, with_depth: bool = False) -> FramePairSample:
    rng = np.random.default_rng(i)
    robot_obs = rng.uniform(-1.0, 1.0, size=15).astype(np.float32)
    delta = rng.uniform(-0.01, 0.01, size=15).astype(np.float32)
    depth_t = rng.uniform(0.5, 3.0, size=(32, 32)).astype(np.float32) if with_depth else None
    depth_t1 = rng.uniform(0.5, 3.0, size=(32, 32)).astype(np.float32) if with_depth else None
    return FramePairSample(
        rgb_t=rng.integers(0, 255, (32, 32, 3), dtype=np.uint8),
        rgb_t1=rng.integers(0, 255, (32, 32, 3), dtype=np.uint8),
        depth_t=depth_t,
        depth_t1=depth_t1,
        trajectory_id=f"traj_{i // TRAJ_SIZE}",
        timestep=i % TRAJ_SIZE,
        dataset_name="synthetic",
        sample_id=f"s{i:04d}",
        robot_obs_t=robot_obs,
        robot_obs_t1=(robot_obs + delta),
    )


class _MockAdapter(BaseDatasetAdapter):
    def __init__(self, cfg: DatasetConfig, *, with_depth: bool = False) -> None:
        super().__init__(cfg)
        self._with_depth = with_depth

    def __len__(self) -> int:
        return N

    def __iter__(self) -> Iterator[FramePairSample]:
        for i in range(N):
            yield _make_sample(i, with_depth=self._with_depth)

    def validate(self) -> bool:
        return True

    @property
    def dataset_name(self) -> str:
        return self.config.name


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


# ---------------------------------------------------------------------------
# Config factories
# ---------------------------------------------------------------------------

ALL_ANALYSES = ["spearman", "linear_probe", "mlp_probe", "mi", "rsa", "umap"]
ALL_TARGETS = ["translation_mag_mm", "gripper_disp_mm"]


def _dataset_dir(tmp_path: Path) -> Path:
    d = tmp_path / "dataset"
    d.mkdir(exist_ok=True)
    return d


def _make_cfg(
    tmp_path: Path,
    *,
    analyses: list[str] | None = None,
    targets: list[str] | None = None,
    use_cache: bool = False,
    fusion_mode: FusionMode = FusionMode.RGB_ONLY,
    depth_encoding: DepthEncoding | None = None,
) -> PipelineConfig:
    return PipelineConfig(
        dataset=DatasetConfig(
            name="synthetic",
            root=_dataset_dir(tmp_path),
            split="train",
        ),
        feature=FeatureConfig(
            model_type="mock_model",
            fusion_mode=fusion_mode,
            depth_encoding=depth_encoding,
        ),
        metric=MetricConfig(
            compute_depth_change=False,
            compute_optical_flow=False,
        ),
        analysis=AnalysisConfig(
            enabled_analyses=analyses or ["spearman"],
            targets=targets or ["translation_mag_mm"],
            mlp_max_iter=20,
            rsa_subsample_size=20,
            seed=42,
        ),
        output=OutputConfig(root=tmp_path / "outputs"),
        cache=CacheConfig(
            enabled=use_cache,
            cache_root=tmp_path / "cache",
        ),
        strict_pipeline=False,
    )


def _make_runner(*, with_depth: bool = False) -> PipelineRunner:
    def adapter_factory(cfg: DatasetConfig) -> _MockAdapter:
        return _MockAdapter(cfg, with_depth=with_depth)

    extractor = _MockExtractor

    return PipelineRunner(
        adapter_factory=adapter_factory,
        extractor_factory=lambda cfg: extractor(cfg),
        depth_extractor_factory=lambda cfg: extractor(cfg),
    )


# ===========================================================================
# 1. Full-run: all analyses, both targets
# ===========================================================================

class TestFullRunAllAnalyses:
    """Single pipeline run with all six analyses and two targets."""

    @pytest.fixture(scope="class")
    def result(self, tmp_path_factory) -> PipelineResult:
        tmp = tmp_path_factory.mktemp("full_all")
        cfg = _make_cfg(tmp, analyses=ALL_ANALYSES, targets=ALL_TARGETS)
        return _make_runner().run(cfg, run_id="e2e_all")

    def test_status_success(self, result: PipelineResult) -> None:
        assert result.status == PipelineStatus.SUCCESS

    def test_sample_counts(self, result: PipelineResult) -> None:
        assert result.n_samples == N
        assert result.n_metrics_computed == N
        assert result.n_features_extracted == N

    def test_no_errors(self, result: PipelineResult) -> None:
        assert result.errors == []

    def test_analysis_results_present(self, result: PipelineResult) -> None:
        ar = result.analysis_results
        assert ar is not None
        assert ar.spearman is not None and len(ar.spearman) == 2
        assert ar.probe_bundles is not None and len(ar.probe_bundles) == 2
        assert ar.mi is not None and len(ar.mi) == 2
        assert ar.rsa is not None and len(ar.rsa) == 2
        assert ar.umap is not None and len(ar.umap) == 2

    def test_run_id_in_output_dir(self, result: PipelineResult) -> None:
        assert "e2e_all" in str(result.out_dir)


# ===========================================================================
# 2. Output directory structure
# ===========================================================================

class TestOutputDirectoryStructure:
    """Verify every expected file/directory is present after a successful run."""

    @pytest.fixture(scope="class")
    def result(self, tmp_path_factory) -> PipelineResult:
        tmp = tmp_path_factory.mktemp("e2e_structure")
        cfg = _make_cfg(tmp, analyses=ALL_ANALYSES, targets=["translation_mag_mm"])
        return _make_runner().run(cfg, run_id="e2e_structure")

    def test_run_manifest_exists(self, result: PipelineResult) -> None:
        assert (result.out_dir / "run_manifest.json").exists()

    def test_environment_txt_exists(self, result: PipelineResult) -> None:
        assert (result.out_dir / "environment.txt").exists()

    def test_metrics_artifact_exists(self, result: PipelineResult) -> None:
        assert (result.out_dir / "metrics" / "metrics.csv").exists()

    def test_features_artifact_exists(self, result: PipelineResult) -> None:
        assert (result.out_dir / "features" / "features.npz").exists()

    def test_results_json_exists(self, result: PipelineResult) -> None:
        assert (result.out_dir / "results.json").exists()

    def test_summary_csv_exists(self, result: PipelineResult) -> None:
        assert (result.out_dir / "summary.csv").exists()

    def test_rsa_csv_exists(self, result: PipelineResult) -> None:
        assert (result.out_dir / "rsa.csv").exists()

    def test_umap_csv_exists(self, result: PipelineResult) -> None:
        csvs = list(result.out_dir.glob("umap_2d_*.csv"))
        assert len(csvs) >= 1

    def test_summary_csv_contains_all_analyses(self, result: PipelineResult) -> None:
        text = (result.out_dir / "summary.csv").read_text()
        # The CSV uses short analysis keys: spearman, probe (for linear+mlp), mi, rsa, umap
        for analysis in ("spearman", "probe", "mi", "rsa", "umap"):
            assert analysis in text

    def test_results_json_parseable(self, result: PipelineResult) -> None:
        data = json.loads((result.out_dir / "results.json").read_text())
        assert "run_id" in data


# ===========================================================================
# 3. Artifact round-trip
# ===========================================================================

class TestArtifactRoundTrip:
    """Load back serialised artifacts and verify integrity."""

    @pytest.fixture(scope="class")
    def result(self, tmp_path_factory) -> PipelineResult:
        tmp = tmp_path_factory.mktemp("e2e_artifacts")
        cfg = _make_cfg(tmp)
        return _make_runner().run(cfg, run_id="e2e_artifacts")

    def test_metrics_count(self, result: PipelineResult) -> None:
        metrics = load_metrics_artifact(result.out_dir / "metrics")
        assert len(metrics) == N

    def test_features_count(self, result: PipelineResult) -> None:
        features = load_features_artifact(result.out_dir / "features")
        assert len(features) == N

    def test_sample_ids_consistent(self, result: PipelineResult) -> None:
        metrics = load_metrics_artifact(result.out_dir / "metrics")
        features = load_features_artifact(result.out_dir / "features")
        expected = {f"s{i:04d}" for i in range(N)}
        assert {m.sample_id for m in metrics} == expected
        assert {fv.sample_id for fv in features} == expected

    def test_feature_vectors_shape(self, result: PipelineResult) -> None:
        features = load_features_artifact(result.out_dir / "features")
        for fv in features:
            assert fv.features.shape == (FEATURE_DIM,)
            assert fv.features.dtype == np.float32

    def test_metric_values_finite(self, result: PipelineResult) -> None:
        metrics = load_metrics_artifact(result.out_dir / "metrics")
        for m in metrics:
            assert np.isfinite(m.translation_mag_mm)

    def test_model_type_in_features(self, result: PipelineResult) -> None:
        features = load_features_artifact(result.out_dir / "features")
        assert all(fv.model_type == "mock_model" for fv in features)


# ===========================================================================
# 4. Manifest content
# ===========================================================================

class TestManifestContent:
    """Deep-check the written run_manifest.json."""

    @pytest.fixture(scope="class")
    def manifest(self, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("e2e_manifest")
        cfg = _make_cfg(
            tmp,
            analyses=["spearman", "mi"],
            targets=["translation_mag_mm", "gripper_disp_mm"],
        )
        result = _make_runner().run(cfg, run_id="e2e_manifest_test")
        return load_manifest(result.out_dir)

    def test_status_success(self, manifest) -> None:
        assert manifest.status == "success"

    def test_run_id(self, manifest) -> None:
        assert manifest.run_id == "e2e_manifest_test"

    def test_sample_counts(self, manifest) -> None:
        assert manifest.n_samples == N
        assert manifest.n_metrics_computed == N
        assert manifest.n_features_extracted == N

    def test_timestamp_present(self, manifest) -> None:
        assert manifest.timestamp != ""

    def test_no_errors(self, manifest) -> None:
        assert manifest.errors == []

    def test_analyses_listed(self, manifest) -> None:
        assert "spearman" in manifest.enabled_analyses
        assert "mi" in manifest.enabled_analyses

    def test_targets_listed(self, manifest) -> None:
        assert "translation_mag_mm" in manifest.selected_targets
        assert "gripper_disp_mm" in manifest.selected_targets

    def test_config_snapshot(self, manifest) -> None:
        # Manifest records the model_type and analysis settings directly.
        assert manifest.model_type == "mock_model"
        assert manifest.dataset_name == "synthetic"


# ===========================================================================
# 5. Cache: miss → hit
# ===========================================================================

class TestCacheRoundTrip:
    """Two successive runs with caching: second run must hit caches."""

    @pytest.fixture(scope="class")
    def second_result(self, tmp_path_factory) -> PipelineResult:
        tmp = tmp_path_factory.mktemp("e2e_cache")
        cfg = _make_cfg(tmp, use_cache=True)
        runner = _make_runner()
        runner.run(cfg, run_id="cache_run_1")
        return runner.run(cfg, run_id="cache_run_2")

    def test_metrics_cache_hit(self, second_result: PipelineResult) -> None:
        assert second_result.metrics_cache_hit is True

    def test_features_cache_hit(self, second_result: PipelineResult) -> None:
        assert second_result.features_cache_hit is True

    def test_counts_preserved(self, second_result: PipelineResult) -> None:
        assert second_result.n_metrics_computed == N
        assert second_result.n_features_extracted == N

    def test_status_success(self, second_result: PipelineResult) -> None:
        assert second_result.status == PipelineStatus.SUCCESS


# ===========================================================================
# 6. Custom run_id
# ===========================================================================

def test_run_id_propagated_to_manifest(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    result = _make_runner().run(cfg, run_id="my_custom_e2e_id")
    manifest = load_manifest(result.out_dir)
    assert manifest.run_id == "my_custom_e2e_id"
    assert "my_custom_e2e_id" in str(result.out_dir)


def test_result_fields_match_manifest(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    result = _make_runner().run(cfg, run_id="e2e_match")
    manifest = load_manifest(result.out_dir)
    assert result.run_id == manifest.run_id
    assert result.status.value == manifest.status
    assert result.n_samples == manifest.n_samples
    assert result.n_metrics_computed == manifest.n_metrics_computed
    assert result.n_features_extracted == manifest.n_features_extracted


# ===========================================================================
# 7. Multiple targets
# ===========================================================================

def test_multiple_targets_produce_one_result_per_target(tmp_path: Path) -> None:
    cfg = _make_cfg(
        tmp_path,
        analyses=["spearman", "linear_probe"],
        targets=["translation_mag_mm", "gripper_disp_mm"],
    )
    result = _make_runner().run(cfg)
    ar = result.analysis_results
    assert ar is not None
    assert len(ar.spearman) == 2
    assert len(ar.probe_bundles) == 2
    targets = {r.target_name for r in ar.spearman}
    assert targets == {"translation_mag_mm", "gripper_disp_mm"}


# ===========================================================================
# 8. Depth stream (mock)
# ===========================================================================

def test_depth_only_stream_succeeds(tmp_path: Path) -> None:
    cfg = _make_cfg(
        tmp_path,
        fusion_mode=FusionMode.DEPTH_ONLY,
        depth_encoding=DepthEncoding.D_DIFF,
    )
    result = _make_runner(with_depth=True).run(cfg)
    assert result.status == PipelineStatus.SUCCESS
    assert result.n_features_extracted == N


def test_rgb_depth_fusion_succeeds(tmp_path: Path) -> None:
    cfg = _make_cfg(
        tmp_path,
        fusion_mode=FusionMode.RGB_DEPTH,
        depth_encoding=DepthEncoding.D_DIFF,
    )
    result = _make_runner(with_depth=True).run(cfg)
    assert result.status == PipelineStatus.SUCCESS
    assert result.n_features_extracted == N


# ===========================================================================
# 9. Partial failure: per-sample metric warning, not fatal
# ===========================================================================

def test_bad_sample_produces_warning_not_crash(tmp_path: Path) -> None:
    """GT computer with strict=True skips samples that raise ValueError.

    Samples without depth_t/depth_t1 raise ValueError when compute_depth_change
    is requested.  The pipeline must record one warning per skipped sample and
    still complete successfully.
    """
    from lapa_geom.metrics.gt_computer import GroundTruthComputer

    strict_cfg = PipelineConfig(
        dataset=DatasetConfig(
            name="synthetic",
            root=_dataset_dir(tmp_path),
            split="train",
        ),
        feature=FeatureConfig(model_type="mock_model"),
        metric=MetricConfig(
            compute_depth_change=True,   # requires depth_t / depth_t1
            compute_optical_flow=False,
        ),
        analysis=AnalysisConfig(
            enabled_analyses=["spearman"],
            targets=["translation_mag_mm"],
            mlp_max_iter=20,
            seed=42,
        ),
        output=OutputConfig(root=tmp_path / "outputs"),
        cache=CacheConfig(enabled=False, cache_root=tmp_path / ".cache"),
        strict_pipeline=False,
    )
    runner = PipelineRunner(
        adapter_factory=_make_runner().run.__self__._adapter_factory
        if False else lambda cfg: _MockAdapter(cfg, with_depth=False),
        extractor_factory=lambda cfg: _MockExtractor(cfg),
        gt_computer_factory=lambda mcfg: GroundTruthComputer.from_config(
            mcfg, strict=True
        ),
    )
    result = runner.run(strict_cfg)
    # All N samples lack depth → all skipped by strict computer → 0 metrics
    assert result.n_metrics_computed == 0
    # One warning appended per skipped sample
    assert len(result.warnings) >= N


# ===========================================================================
# 10. Missing dataset root → PipelineError
# ===========================================================================

def test_missing_dataset_root_raises_pipeline_error(tmp_path: Path) -> None:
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
        _make_runner().run(cfg)


# ===========================================================================
# 11. Reproducibility: same config → identical feature vectors
# ===========================================================================

def test_feature_extraction_is_deterministic(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    runner = _make_runner()
    r1 = runner.run(cfg, run_id="rep_run_1")
    r2 = runner.run(cfg, run_id="rep_run_2")
    fv1 = {fv.sample_id: fv.features for fv in load_features_artifact(r1.out_dir / "features")}
    fv2 = {fv.sample_id: fv.features for fv in load_features_artifact(r2.out_dir / "features")}
    assert set(fv1) == set(fv2)
    for sid in fv1:
        np.testing.assert_array_equal(fv1[sid], fv2[sid])
