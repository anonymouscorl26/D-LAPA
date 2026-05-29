"""Tests for LapaDepthExtractor (LAQ integration, Pass 9).

Covers:
  - Construction succeeds with or without depth_encoding (LAQ does not require it)
  - load() raises FileNotFoundError when no depth_checkpoint_path configured
  - extract() raises ValueError when depth frames absent from sample
  - extract() raises RuntimeError when model not loaded (not NotImplementedError)
  - RuntimeError message mentions model weights
"""

from __future__ import annotations

import numpy as np
import pytest

from lapa_geom.config import DepthEncoding, EmbedMode, FeatureConfig, FusionMode, SeqMode
from lapa_geom.data.sample import FramePairSample
from lapa_geom.features.lapa_depth_extractor import LapaDepthExtractor


def _depth_cfg(
    encoding: DepthEncoding | None = None,
    depth_checkpoint_path=None,
) -> FeatureConfig:
    return FeatureConfig(
        model_type="lapa_depth",
        embed_mode=EmbedMode.POST_VQ,
        seq_mode=SeqMode.PER_STEP,
        depth_encoding=encoding,
        fusion_mode=FusionMode.DEPTH_ONLY,
        depth_checkpoint_path=depth_checkpoint_path,
    )


def _depth_sample(*, has_depth: bool = True) -> FramePairSample:
    rng = np.random.default_rng(0)
    kwargs = dict(
        rgb_t=rng.integers(0, 255, (16, 16, 3), dtype=np.uint8),
        rgb_t1=rng.integers(0, 255, (16, 16, 3), dtype=np.uint8),
        trajectory_id="traj0",
        timestep=0,
        dataset_name="test",
        sample_id="s0",
    )
    if has_depth:
        kwargs["depth_t"] = rng.random((16, 16)).astype(np.float32)
        kwargs["depth_t1"] = rng.random((16, 16)).astype(np.float32)
    return FramePairSample(**kwargs)


# ---------------------------------------------------------------------------
# Construction validation
# ---------------------------------------------------------------------------


class TestLapaDepthExtractorConstruction:
    def test_constructs_without_depth_encoding(self) -> None:
        """LAQ does not require depth_encoding; construction must succeed without it."""
        extractor = LapaDepthExtractor(_depth_cfg(encoding=None))
        assert extractor.model_type == "lapa_depth"

    def test_constructs_with_depth_encoding(self) -> None:
        """depth_encoding may still be set (forwarded to config) without error."""
        for enc in DepthEncoding:
            extractor = LapaDepthExtractor(_depth_cfg(encoding=enc))
            assert extractor.config.depth_encoding == enc

    def test_is_not_loaded_initially(self) -> None:
        extractor = LapaDepthExtractor(_depth_cfg())
        assert not extractor.is_loaded


# ---------------------------------------------------------------------------
# load() — honest failure when no checkpoint configured
# ---------------------------------------------------------------------------


class TestLapaDepthExtractorLoad:
    def test_load_raises_file_not_found_when_no_checkpoint(self) -> None:
        """load() must raise FileNotFoundError when depth_checkpoint_path is None."""
        extractor = LapaDepthExtractor(_depth_cfg())
        with pytest.raises(FileNotFoundError, match="depth checkpoint"):
            extractor.load()

    def test_load_raises_file_not_found_for_missing_file(self, tmp_path) -> None:
        """load() must raise FileNotFoundError for a non-existent .pt path."""
        extractor = LapaDepthExtractor(
            _depth_cfg(depth_checkpoint_path=tmp_path / "does_not_exist.pt")
        )
        with pytest.raises(FileNotFoundError):
            extractor.load()


# ---------------------------------------------------------------------------
# extract() — model absent / depth fields absent
# ---------------------------------------------------------------------------


class TestLapaDepthExtractorExtract:
    def test_missing_depth_raises_value_error(self) -> None:
        extractor = LapaDepthExtractor(_depth_cfg())
        sample = _depth_sample(has_depth=False)
        with pytest.raises(ValueError, match="depth_t"):
            extractor.extract(sample)

    def test_model_none_raises_runtime_error(self) -> None:
        """When _model is None, extract() raises RuntimeError (not FileNotFoundError)."""
        extractor = LapaDepthExtractor(_depth_cfg())
        sample = _depth_sample()
        with pytest.raises(RuntimeError, match="load()"):
            extractor.extract(sample)

    def test_runtime_error_mentions_model_weights(self) -> None:
        extractor = LapaDepthExtractor(_depth_cfg())
        sample = _depth_sample()
        with pytest.raises(RuntimeError) as exc_info:
            extractor.extract(sample)
        assert "model" in str(exc_info.value).lower() or "load" in str(exc_info.value).lower()

