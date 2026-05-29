"""Tests for PipelineRunner with ablation mode integration (Pass 8).

Covers:
  - Cache keys differ with different ablation_mode / depth_encoding
  - Manifest includes ablation fields
  - DEPTH_ONLY: depth extractor fails → strict=False → PARTIAL, strict=True → FAILED
  - RGB_DEPTH: depth fails → permissive fallback to RGB-only
  - depth_preprocessing_valid=True when depth_encoding is set
  - features_concatenated in manifest reflects actual concatenation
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
    EmbedMode,
    FeatureConfig,
    FusionMode,
    MetricConfig,
    OutputConfig,
    PipelineConfig,
    SeqMode,
)
from lapa_geom.data.base import BaseDatasetAdapter
from lapa_geom.data.sample import FramePairSample
from lapa_geom.features.base import BaseFeatureExtractor, FeatureVector
from lapa_geom.pipeline.cache import make_features_cache_key
from lapa_geom.pipeline.manifest import load_manifest
from lapa_geom.pipeline.run_pipeline import PipelineRunner, PipelineStatus


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

N = 20
FEATURE_DIM = 8


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------


def _make_sample(i: int) -> FramePairSample:
    rng = np.random.default_rng(i)
    robot_obs = rng.uniform(-1.0, 1.0, size=15).astype(np.float32)
    delta = rng.uniform(-0.01, 0.01, size=15).astype(np.float32)
    return FramePairSample(
        rgb_t=rng.integers(0, 255, (16, 16, 3), dtype=np.uint8),
        rgb_t1=rng.integers(0, 255, (16, 16, 3), dtype=np.uint8),
        trajectory_id=f"traj_{i // 10}",
        timestep=i % 10,
        dataset_name="synthetic",
        sample_id=f"s{i:04d}",
        robot_obs_t=robot_obs,
        robot_obs_t1=(robot_obs + delta),
    )


class _MockAdapter(BaseDatasetAdapter):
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
# Mock extractors
# ---------------------------------------------------------------------------


class _SuccessExtractor(BaseFeatureExtractor):
    MODEL_TYPE = "mock"

    def __init__(self, cfg: FeatureConfig, dim: int = FEATURE_DIM) -> None:
        super().__init__(cfg)
        self._dim = dim

    def load(self) -> None:
        self._model = "ok"

    def extract(self, sample: FramePairSample) -> FeatureVector:
        rng = np.random.default_rng(int(sample.sample_id[1:]))
        return FeatureVector(
            features=rng.standard_normal(self._dim).astype(np.float32),
            embed_mode="post_vq",
            seq_mode="per_step",
            sample_id=sample.sample_id,
            dataset_name="synthetic",
            model_type=self.MODEL_TYPE,
        )

    @property
    def feature_dim(self) -> int:
        return self._dim

    @property
    def model_type(self) -> str:
        return self.MODEL_TYPE


class _FailingExtractor(BaseFeatureExtractor):
    MODEL_TYPE = "failing"

    def load(self) -> None:
        raise NotImplementedError("Model not installed.")

    def extract(self, sample: FramePairSample) -> FeatureVector:
        raise NotImplementedError()

    @property
    def feature_dim(self) -> int:
        raise NotImplementedError()

    @property
    def model_type(self) -> str:
        return self.MODEL_TYPE


# ---------------------------------------------------------------------------
# Config helper
# ---------------------------------------------------------------------------


def _cfg(
    tmp_path: Path,
    *,
    fusion_mode: FusionMode = FusionMode.RGB_ONLY,
    depth_encoding: DepthEncoding | None = None,
    strict: bool = True,
    use_cache: bool = False,
) -> PipelineConfig:
    (tmp_path / "ds").mkdir(exist_ok=True)
    return PipelineConfig(
        dataset=DatasetConfig(
            name="synthetic",
            root=tmp_path / "ds",
            split="train",
        ),
        feature=FeatureConfig(
            model_type="mock",
            fusion_mode=fusion_mode,
            depth_encoding=depth_encoding,
        ),
        metric=MetricConfig(compute_depth_change=False, compute_optical_flow=False),
        analysis=AnalysisConfig(
            enabled_analyses=["spearman"],
            targets=["translation_mag_mm"],
        ),
        output=OutputConfig(root=tmp_path / "out"),
        cache=CacheConfig(
            enabled=use_cache,
            cache_root=tmp_path / "cache",
        ),
        strict_pipeline=strict,
    )


# ---------------------------------------------------------------------------
# Cache key differentiation
# ---------------------------------------------------------------------------


class TestCacheKeyDifferentiation:
    def test_ablation_mode_changes_key(self) -> None:
        ds = DatasetConfig(name="calvin", root=Path("/tmp"), split="train")
        f_rgb = FeatureConfig(model_type="mock", fusion_mode=FusionMode.RGB_ONLY)
        f_depth = FeatureConfig(model_type="mock", fusion_mode=FusionMode.DEPTH_ONLY)
        key_rgb = make_features_cache_key(ds, f_rgb)
        key_depth = make_features_cache_key(ds, f_depth)
        assert key_rgb.key_hash != key_depth.key_hash

    def test_depth_encoding_changes_key(self) -> None:
        ds = DatasetConfig(name="calvin", root=Path("/tmp"), split="train")
        f1 = FeatureConfig(
            model_type="mock",
            fusion_mode=FusionMode.DEPTH_ONLY,
            depth_encoding=DepthEncoding.D_DIFF,
        )
        f2 = FeatureConfig(
            model_type="mock",
            fusion_mode=FusionMode.DEPTH_ONLY,
            depth_encoding=DepthEncoding.D_CONCAT,
        )
        key1 = make_features_cache_key(ds, f1)
        key2 = make_features_cache_key(ds, f2)
        assert key1.key_hash != key2.key_hash


# ---------------------------------------------------------------------------
# Manifest ablation fields
# ---------------------------------------------------------------------------


class TestManifestAblationFields:
    def test_manifest_has_ablation_mode(self, tmp_path: Path) -> None:
        cfg = _cfg(tmp_path, fusion_mode=FusionMode.RGB_ONLY)
        runner = PipelineRunner(
            adapter_factory=_mock_adapter_factory,
            extractor_factory=lambda c: _SuccessExtractor(c),
        )
        result = runner.run(cfg)
        m = load_manifest(result.out_dir)
        assert m.ablation_mode == "rgb_only"

    def test_manifest_rgb_extraction_succeeded(self, tmp_path: Path) -> None:
        cfg = _cfg(tmp_path, fusion_mode=FusionMode.RGB_ONLY)
        runner = PipelineRunner(
            adapter_factory=_mock_adapter_factory,
            extractor_factory=lambda c: _SuccessExtractor(c),
        )
        result = runner.run(cfg)
        m = load_manifest(result.out_dir)
        assert m.rgb_extraction_succeeded

    def test_manifest_depth_preprocessing_valid_when_encoding_set(
        self, tmp_path: Path
    ) -> None:
        cfg = _cfg(
            tmp_path,
            fusion_mode=FusionMode.DEPTH_ONLY,
            depth_encoding=DepthEncoding.D_DIFF,
            strict=False,
        )
        runner = PipelineRunner(
            adapter_factory=_mock_adapter_factory,
            extractor_factory=lambda c: _SuccessExtractor(c),
            depth_extractor_factory=lambda c: _FailingExtractor(c),
        )
        result = runner.run(cfg)
        m = load_manifest(result.out_dir)
        assert m.depth_preprocessing_valid


# ---------------------------------------------------------------------------
# DEPTH_ONLY failure scenarios
# ---------------------------------------------------------------------------


class TestDepthOnlyFailure:
    def test_depth_fails_strict_is_failed(self, tmp_path: Path) -> None:
        cfg = _cfg(
            tmp_path,
            fusion_mode=FusionMode.DEPTH_ONLY,
            depth_encoding=DepthEncoding.D_DIFF,
            strict=True,
        )
        runner = PipelineRunner(
            adapter_factory=_mock_adapter_factory,
            extractor_factory=lambda c: _SuccessExtractor(c),
            depth_extractor_factory=lambda c: _FailingExtractor(c),
        )
        result = runner.run(cfg)
        assert result.status == PipelineStatus.FAILED

    def test_depth_fails_permissive_is_partial(self, tmp_path: Path) -> None:
        cfg = _cfg(
            tmp_path,
            fusion_mode=FusionMode.DEPTH_ONLY,
            depth_encoding=DepthEncoding.D_DIFF,
            strict=False,
        )
        runner = PipelineRunner(
            adapter_factory=_mock_adapter_factory,
            extractor_factory=lambda c: _SuccessExtractor(c),
            depth_extractor_factory=lambda c: _FailingExtractor(c),
        )
        result = runner.run(cfg)
        assert result.status == PipelineStatus.PARTIAL

    def test_depth_fails_errors_recorded(self, tmp_path: Path) -> None:
        cfg = _cfg(
            tmp_path,
            fusion_mode=FusionMode.DEPTH_ONLY,
            depth_encoding=DepthEncoding.D_DIFF,
            strict=False,
        )
        runner = PipelineRunner(
            adapter_factory=_mock_adapter_factory,
            extractor_factory=lambda c: _SuccessExtractor(c),
            depth_extractor_factory=lambda c: _FailingExtractor(c),
        )
        result = runner.run(cfg)
        assert result.errors


# ---------------------------------------------------------------------------
# RGB_DEPTH fallback scenario
# ---------------------------------------------------------------------------


class TestRgbDepthFallback:
    def test_depth_fails_permissive_fallback_to_rgb(self, tmp_path: Path) -> None:
        cfg = _cfg(
            tmp_path,
            fusion_mode=FusionMode.RGB_DEPTH,
            depth_encoding=DepthEncoding.D_DIFF,
            strict=False,
        )
        runner = PipelineRunner(
            adapter_factory=_mock_adapter_factory,
            extractor_factory=lambda c: _SuccessExtractor(c),
            depth_extractor_factory=lambda c: _FailingExtractor(c),
        )
        result = runner.run(cfg)
        # Permissive: falls back to RGB-only → features extracted → PARTIAL or SUCCESS
        assert result.status in (PipelineStatus.PARTIAL, PipelineStatus.SUCCESS)
        assert result.warnings  # fallback warning present

    def test_features_concatenated_false_when_depth_fails(self, tmp_path: Path) -> None:
        cfg = _cfg(
            tmp_path,
            fusion_mode=FusionMode.RGB_DEPTH,
            depth_encoding=DepthEncoding.D_DIFF,
            strict=False,
        )
        runner = PipelineRunner(
            adapter_factory=_mock_adapter_factory,
            extractor_factory=lambda c: _SuccessExtractor(c),
            depth_extractor_factory=lambda c: _FailingExtractor(c),
        )
        result = runner.run(cfg)
        m = load_manifest(result.out_dir)
        assert not m.features_concatenated
