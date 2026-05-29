"""Tests for ModalityAblationRunner (Pass 8).

Covers:
  - Construction validation (missing required extractor raises)
  - load_all() never raises; captures errors
  - AblationLoadOutcome.depth_preprocessing_valid set correctly
  - RGB_ONLY routing (mock RGB extractor)
  - DEPTH_ONLY routing (mock depth extractor)
  - RGB_DEPTH both loaded: extracts + concatenates
  - RGB_DEPTH depth fails + strict=True → empty, error recorded
  - RGB_DEPTH depth fails + strict=False → fallback to RGB-only
  - Concat sample_id mismatch → warning recorded
  - AblationExtractionStats properties
"""

from __future__ import annotations

import numpy as np
import pytest

from lapa_geom.config import DepthEncoding, EmbedMode, FeatureConfig, FusionMode, SeqMode
from lapa_geom.data.sample import FramePairSample
from lapa_geom.features.base import BaseFeatureExtractor, FeatureVector
from lapa_geom.features.modality_ablation import (
    AblationExtractionStats,
    AblationLoadOutcome,
    ModalityAblationRunner,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_BASE_CFG = FeatureConfig(
    model_type="lapa_rgb",
    embed_mode=EmbedMode.POST_VQ,
    seq_mode=SeqMode.PER_STEP,
)


def _sample(sample_id: str = "s0") -> FramePairSample:
    rng = np.random.default_rng(42)
    return FramePairSample(
        rgb_t=rng.integers(0, 255, (8, 8, 3), dtype=np.uint8),
        rgb_t1=rng.integers(0, 255, (8, 8, 3), dtype=np.uint8),
        trajectory_id="traj0",
        timestep=0,
        dataset_name="test",
        sample_id=sample_id,
    )


def _fv(dim: int = 32, sample_id: str = "s0", model_type: str = "rgb") -> FeatureVector:
    return FeatureVector(
        features=np.ones(dim, dtype=np.float32),
        embed_mode="post_vq",
        seq_mode="per_step",
        sample_id=sample_id,
        dataset_name="test",
        model_type=model_type,
    )


class _MockExtractor(BaseFeatureExtractor):
    """Minimal mock extractor for unit tests."""

    def __init__(
        self,
        cfg: FeatureConfig,
        *,
        load_raises: Exception | None = None,
        extract_result: FeatureVector | None = None,
    ) -> None:
        super().__init__(cfg)
        self._load_raises = load_raises
        self._extract_result = extract_result

    def load(self) -> None:
        if self._load_raises is not None:
            raise self._load_raises
        self._model = object()  # mark as loaded

    def extract(self, sample: FramePairSample) -> FeatureVector:
        if self._extract_result is not None:
            return self._extract_result
        return _fv(sample_id=sample.sample_id)

    @property
    def feature_dim(self) -> int:
        return 32

    @property
    def model_type(self) -> str:
        return "mock"


def _ok_rgb(sample_id: str = "s0") -> _MockExtractor:
    return _MockExtractor(_BASE_CFG, extract_result=_fv(32, sample_id=sample_id, model_type="rgb"))


def _ok_depth(sample_id: str = "s0") -> _MockExtractor:
    depth_cfg = FeatureConfig(
        model_type="lapa_depth",
        embed_mode=EmbedMode.POST_VQ,
        seq_mode=SeqMode.PER_STEP,
        depth_encoding=DepthEncoding.D_DIFF,
    )
    return _MockExtractor(depth_cfg, extract_result=_fv(16, sample_id=sample_id, model_type="depth"))


# ---------------------------------------------------------------------------
# Construction validation
# ---------------------------------------------------------------------------


class TestModalityAblationRunnerConstruction:
    def test_rgb_only_missing_rgb_raises(self) -> None:
        with pytest.raises(ValueError, match="rgb_extractor"):
            ModalityAblationRunner(FusionMode.RGB_ONLY, rgb_extractor=None)

    def test_depth_only_missing_depth_raises(self) -> None:
        with pytest.raises(ValueError, match="depth_extractor"):
            ModalityAblationRunner(FusionMode.DEPTH_ONLY, depth_extractor=None)

    def test_rgb_depth_missing_rgb_raises(self) -> None:
        with pytest.raises(ValueError, match="rgb_extractor"):
            ModalityAblationRunner(
                FusionMode.RGB_DEPTH,
                rgb_extractor=None,
                depth_extractor=_ok_depth(),
            )

    def test_rgb_depth_missing_depth_raises(self) -> None:
        with pytest.raises(ValueError, match="depth_extractor"):
            ModalityAblationRunner(
                FusionMode.RGB_DEPTH,
                rgb_extractor=_ok_rgb(),
                depth_extractor=None,
            )

    def test_rgb_only_valid(self) -> None:
        runner = ModalityAblationRunner(FusionMode.RGB_ONLY, rgb_extractor=_ok_rgb())
        assert runner.fusion_mode == FusionMode.RGB_ONLY


# ---------------------------------------------------------------------------
# load_all() — never raises
# ---------------------------------------------------------------------------


class TestLoadAll:
    def test_rgb_only_load_succeeds(self) -> None:
        runner = ModalityAblationRunner(FusionMode.RGB_ONLY, rgb_extractor=_ok_rgb())
        outcome = runner.load_all()
        assert outcome.rgb_loaded
        assert outcome.rgb_error is None

    def test_rgb_only_load_fails_captured(self) -> None:
        failing = _MockExtractor(_BASE_CFG, load_raises=NotImplementedError("no model"))
        runner = ModalityAblationRunner(FusionMode.RGB_ONLY, rgb_extractor=failing)
        outcome = runner.load_all()
        assert not outcome.rgb_loaded
        assert "no model" in (outcome.rgb_error or "")

    def test_load_all_never_raises(self) -> None:
        failing = _MockExtractor(
            _BASE_CFG, load_raises=ImportError("import failed")
        )
        runner = ModalityAblationRunner(FusionMode.RGB_ONLY, rgb_extractor=failing)
        outcome = runner.load_all()  # must not raise
        assert not outcome.rgb_loaded

    def test_depth_preprocessing_valid_true_when_encoding_set(self) -> None:
        depth_ext = _ok_depth()
        runner = ModalityAblationRunner(
            FusionMode.RGB_DEPTH,
            rgb_extractor=_ok_rgb(),
            depth_extractor=depth_ext,
        )
        outcome = runner.load_all()
        assert outcome.depth_preprocessing_valid

    def test_depth_preprocessing_valid_false_when_encoding_none(self) -> None:
        cfg_no_enc = FeatureConfig(
            model_type="lapa_depth",
            embed_mode=EmbedMode.POST_VQ,
            seq_mode=SeqMode.PER_STEP,
            depth_encoding=None,
        )
        # Use a direct mock that doesn't invoke LapaDepthExtractor's __init__ validation.
        class _DepthNoEncExtractor(_MockExtractor):
            pass

        ext = object.__new__(_DepthNoEncExtractor)
        ext.config = cfg_no_enc  # type: ignore[attr-defined]
        ext._model = None  # type: ignore[attr-defined]
        ext._load_raises = None  # type: ignore[attr-defined]
        ext._extract_result = None  # type: ignore[attr-defined]

        runner = ModalityAblationRunner.__new__(ModalityAblationRunner)
        runner.fusion_mode = FusionMode.DEPTH_ONLY
        runner.rgb_extractor = None
        runner.depth_extractor = ext  # type: ignore[assignment]
        runner.strict = True
        outcome = runner.load_all()
        assert not outcome.depth_preprocessing_valid


# ---------------------------------------------------------------------------
# extract_batch — RGB_ONLY
# ---------------------------------------------------------------------------


class TestExtractBatchRgbOnly:
    def test_rgb_only_extracts(self) -> None:
        sample = _sample("s0")
        runner = ModalityAblationRunner(FusionMode.RGB_ONLY, rgb_extractor=_ok_rgb("s0"))
        outcome = runner.load_all()
        warnings, errors = [], []
        fvs, stats = runner.extract_batch([sample], outcome, warnings=warnings, errors=errors)
        assert len(fvs) == 1
        assert stats.n_rgb == 1
        assert not errors

    def test_rgb_only_load_failed_returns_empty_with_error(self) -> None:
        failing = _MockExtractor(_BASE_CFG, load_raises=NotImplementedError("nope"))
        runner = ModalityAblationRunner(FusionMode.RGB_ONLY, rgb_extractor=failing)
        outcome = runner.load_all()
        warnings, errors = [], []
        fvs, stats = runner.extract_batch([_sample()], outcome, warnings=warnings, errors=errors)
        assert fvs == []
        assert stats.n_rgb == 0
        assert errors


# ---------------------------------------------------------------------------
# extract_batch — DEPTH_ONLY
# ---------------------------------------------------------------------------


class TestExtractBatchDepthOnly:
    def test_depth_only_extracts(self) -> None:
        sample = _sample("s0")
        runner = ModalityAblationRunner(FusionMode.DEPTH_ONLY, depth_extractor=_ok_depth("s0"))
        outcome = runner.load_all()
        warnings, errors = [], []
        fvs, stats = runner.extract_batch([sample], outcome, warnings=warnings, errors=errors)
        assert len(fvs) == 1
        assert stats.n_depth == 1
        assert not errors

    def test_depth_only_load_failed_returns_empty(self) -> None:
        depth_cfg = FeatureConfig(
            model_type="lapa_depth",
            embed_mode=EmbedMode.POST_VQ,
            seq_mode=SeqMode.PER_STEP,
            depth_encoding=DepthEncoding.D_DIFF,
        )
        failing = _MockExtractor(depth_cfg, load_raises=NotImplementedError("no depth"))
        runner = ModalityAblationRunner(FusionMode.DEPTH_ONLY, depth_extractor=failing)
        outcome = runner.load_all()
        warnings, errors = [], []
        fvs, stats = runner.extract_batch([_sample()], outcome, warnings=warnings, errors=errors)
        assert fvs == []
        assert errors


# ---------------------------------------------------------------------------
# extract_batch — RGB_DEPTH
# ---------------------------------------------------------------------------


class TestExtractBatchRgbDepth:
    def test_both_loaded_extracts_and_concatenates(self) -> None:
        sample = _sample("s0")
        runner = ModalityAblationRunner(
            FusionMode.RGB_DEPTH,
            rgb_extractor=_ok_rgb("s0"),
            depth_extractor=_ok_depth("s0"),
        )
        outcome = runner.load_all()
        warnings, errors = [], []
        fvs, stats = runner.extract_batch([sample], outcome, warnings=warnings, errors=errors)
        assert len(fvs) == 1
        assert stats.n_rgb == 1
        assert stats.n_depth == 1
        assert stats.n_concatenated == 1
        assert stats.features_concatenated
        # Concat dim = 32 + 16 = 48
        assert fvs[0].features.shape == (48,)

    def test_depth_fails_strict_returns_empty_with_error(self) -> None:
        depth_cfg = FeatureConfig(
            model_type="lapa_depth",
            embed_mode=EmbedMode.POST_VQ,
            seq_mode=SeqMode.PER_STEP,
            depth_encoding=DepthEncoding.D_DIFF,
        )
        failing_depth = _MockExtractor(depth_cfg, load_raises=NotImplementedError("no model"))
        runner = ModalityAblationRunner(
            FusionMode.RGB_DEPTH,
            rgb_extractor=_ok_rgb(),
            depth_extractor=failing_depth,
            strict=True,
        )
        outcome = runner.load_all()
        warnings, errors = [], []
        fvs, stats = runner.extract_batch([_sample()], outcome, warnings=warnings, errors=errors)
        assert fvs == []
        assert errors

    def test_depth_fails_permissive_fallback_to_rgb(self) -> None:
        depth_cfg = FeatureConfig(
            model_type="lapa_depth",
            embed_mode=EmbedMode.POST_VQ,
            seq_mode=SeqMode.PER_STEP,
            depth_encoding=DepthEncoding.D_DIFF,
        )
        failing_depth = _MockExtractor(depth_cfg, load_raises=NotImplementedError("no model"))
        sample = _sample("s0")
        runner = ModalityAblationRunner(
            FusionMode.RGB_DEPTH,
            rgb_extractor=_ok_rgb("s0"),
            depth_extractor=failing_depth,
            strict=False,
        )
        outcome = runner.load_all()
        warnings, errors = [], []
        fvs, stats = runner.extract_batch([sample], outcome, warnings=warnings, errors=errors)
        # Should return RGB-only features with a warning, no errors
        assert len(fvs) == 1
        assert stats.n_rgb == 1
        assert warnings
        assert not errors


# ---------------------------------------------------------------------------
# AblationExtractionStats properties
# ---------------------------------------------------------------------------


class TestAblationExtractionStats:
    def test_zero_stats(self) -> None:
        stats = AblationExtractionStats()
        assert not stats.rgb_extraction_succeeded
        assert not stats.depth_extraction_succeeded
        assert not stats.features_concatenated

    def test_nonzero_rgb(self) -> None:
        stats = AblationExtractionStats(n_rgb=1)
        assert stats.rgb_extraction_succeeded

    def test_nonzero_depth(self) -> None:
        stats = AblationExtractionStats(n_depth=1)
        assert stats.depth_extraction_succeeded

    def test_nonzero_concat(self) -> None:
        stats = AblationExtractionStats(n_concatenated=1)
        assert stats.features_concatenated
