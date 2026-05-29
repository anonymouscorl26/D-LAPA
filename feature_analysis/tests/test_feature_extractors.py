"""Tests for the feature extraction layer (Pass 4).

Covers:
  - FeatureVector schema (new fields: dataset_name, model_type, metadata, feature_dim)
  - BaseFeatureExtractor interface (is_loaded property)
  - LapaRgbExtractor config, load/extract failure modes
  - LapaDepthExtractor config, depth modality validation, load failure
  - FusedFeatureExtractor constructor validation
  - concat_features helper
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lapa_geom.config import DepthEncoding, EmbedMode, FeatureConfig, FusionMode, SeqMode
from lapa_geom.data.sample import FramePairSample
from lapa_geom.features.base import BaseFeatureExtractor, FeatureVector
from lapa_geom.features.fusion import FusedFeatureExtractor, concat_features
from lapa_geom.features.lapa_depth_extractor import LapaDepthExtractor
from lapa_geom.features.lapa_rgb_extractor import LapaRgbExtractor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rgb_sample() -> FramePairSample:
    """Synthetic FramePairSample with RGB only (no depth)."""
    rng = np.random.default_rng(42)
    return FramePairSample(
        rgb_t=rng.integers(0, 255, (64, 64, 3), dtype=np.uint8),
        rgb_t1=rng.integers(0, 255, (64, 64, 3), dtype=np.uint8),
        trajectory_id="traj0",
        timestep=0,
        dataset_name="test",
        sample_id="test-0",
    )


def _depth_sample() -> FramePairSample:
    """Synthetic FramePairSample with RGB + depth."""
    rng = np.random.default_rng(7)
    return FramePairSample(
        rgb_t=rng.integers(0, 255, (64, 64, 3), dtype=np.uint8),
        rgb_t1=rng.integers(0, 255, (64, 64, 3), dtype=np.uint8),
        depth_t=rng.random((64, 64)).astype(np.float32),
        depth_t1=rng.random((64, 64)).astype(np.float32),
        trajectory_id="traj1",
        timestep=1,
        dataset_name="test",
        sample_id="test-1",
    )


def _make_fv(dim: int = 64, sample_id: str = "s0", model_type: str = "m") -> FeatureVector:
    return FeatureVector(
        features=np.ones(dim, dtype=np.float32),
        embed_mode="post_vq",
        seq_mode="per_step",
        sample_id=sample_id,
        dataset_name="test",
        model_type=model_type,
    )


# ---------------------------------------------------------------------------
# FeatureVector
# ---------------------------------------------------------------------------


class TestFeatureVector:
    def test_basic_fields(self) -> None:
        arr = np.zeros(128, dtype=np.float32)
        fv = FeatureVector(
            features=arr,
            embed_mode="pre_vq",
            seq_mode="mean",
            sample_id="s1",
            dataset_name="calvin",
            model_type="lapa_rgb",
            metadata={"ckpt": "model.pth"},
        )
        assert fv.embed_mode == "pre_vq"
        assert fv.seq_mode == "mean"
        assert fv.sample_id == "s1"
        assert fv.dataset_name == "calvin"
        assert fv.model_type == "lapa_rgb"
        assert fv.metadata == {"ckpt": "model.pth"}

    def test_feature_dim_property(self) -> None:
        fv = _make_fv(dim=256)
        assert fv.feature_dim == 256

    def test_feature_dim_2d(self) -> None:
        fv = FeatureVector(
            features=np.zeros((10, 64), dtype=np.float32),
            embed_mode="post_vq",
            seq_mode="per_step",
            sample_id="s0",
        )
        assert fv.feature_dim == 64

    def test_metadata_defaults_to_empty_dict(self) -> None:
        fv = FeatureVector(
            features=np.zeros(32), embed_mode="post_vq", seq_mode="last", sample_id="x"
        )
        assert fv.metadata == {}
        assert fv.dataset_name == ""
        assert fv.model_type == ""

    def test_repr_contains_shape_and_model_type(self) -> None:
        fv = _make_fv(dim=64, model_type="lapa_rgb")
        r = repr(fv)
        assert "64" in r
        assert "lapa_rgb" in r

    def test_metadata_is_not_shared_between_instances(self) -> None:
        fv1 = _make_fv()
        fv2 = _make_fv()
        fv1.metadata["key"] = "val"
        assert "key" not in fv2.metadata


# ---------------------------------------------------------------------------
# BaseFeatureExtractor.is_loaded
# ---------------------------------------------------------------------------


class TestIsLoaded:
    def test_is_loaded_false_before_load(self) -> None:
        ext = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
        assert ext.is_loaded is False

    def test_is_loaded_false_when_model_is_none(self) -> None:
        ext = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
        ext._model = None
        assert ext.is_loaded is False

    def test_is_loaded_true_when_model_set_to_sentinel(self) -> None:
        ext = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
        ext._model = object()  # simulate successful load
        assert ext.is_loaded is True


# ---------------------------------------------------------------------------
# LapaRgbExtractor
# ---------------------------------------------------------------------------


class TestLapaRgbExtractor:
    def test_is_subclass_of_base(self) -> None:
        assert issubclass(LapaRgbExtractor, BaseFeatureExtractor)

    def test_model_type_property(self) -> None:
        ext = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
        assert ext.model_type == "lapa_rgb"

    def test_is_loaded_false_on_init(self) -> None:
        ext = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
        assert not ext.is_loaded

    def test_extract_raises_runtime_error_before_load(self) -> None:
        ext = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
        with pytest.raises(RuntimeError, match="load()"):
            ext.extract(_rgb_sample())

    def test_feature_dim_raises_before_load(self) -> None:
        ext = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
        with pytest.raises(NotImplementedError):
            _ = ext.feature_dim

    def test_load_raises_file_not_found_for_missing_checkpoint(self, tmp_path: Path) -> None:
        cfg = FeatureConfig(
            model_type="lapa_rgb",
            checkpoint_path=tmp_path / "nonexistent.pth",
        )
        ext = LapaRgbExtractor(cfg)
        with pytest.raises(FileNotFoundError):
            ext.load()

    def test_load_raises_not_implemented_or_file_not_found_when_no_checkpoint(self) -> None:
        """Without a checkpoint or URL, load() should fail with FileNotFoundError."""
        ext = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
        with pytest.raises(FileNotFoundError):
            ext.load()

    def test_load_raises_not_implemented_with_existing_checkpoint(
        self, tmp_path: Path
    ) -> None:
        """With a resolvable checkpoint, load() should fail on the model import (NotImplementedError)."""
        # Build the expected directory layout so checkpoint validation passes.
        (tmp_path / "tokenizer.model").write_bytes(b"fake")
        (tmp_path / "vqgan").mkdir()
        (tmp_path / "params").mkdir()
        cfg = FeatureConfig(model_type="lapa_rgb", checkpoint_path=tmp_path)
        ext = LapaRgbExtractor(cfg)
        with pytest.raises((NotImplementedError, ValueError)):
            ext.load()

    def test_config_fields_passed_through(self) -> None:
        cfg = FeatureConfig(
            model_type="lapa_rgb",
            embed_mode=EmbedMode.PRE_VQ,
            seq_mode=SeqMode.MEAN,
            device="cpu",
        )
        ext = LapaRgbExtractor(cfg)
        assert ext.config.embed_mode == EmbedMode.PRE_VQ
        assert ext.config.seq_mode == SeqMode.MEAN


# ---------------------------------------------------------------------------
# LapaDepthExtractor
# ---------------------------------------------------------------------------


class TestLapaDepthExtractor:
    def test_is_subclass_of_base(self) -> None:
        assert issubclass(LapaDepthExtractor, BaseFeatureExtractor)

    def test_constructs_without_depth_encoding(self) -> None:
        """LapaDepthExtractor no longer requires depth_encoding at construction time."""
        ext = LapaDepthExtractor(FeatureConfig(model_type="lapa_depth"))
        assert not ext.is_loaded

    def test_model_type_property(self) -> None:
        cfg = FeatureConfig(model_type="lapa_depth", depth_encoding=DepthEncoding.D_DIFF)
        assert LapaDepthExtractor(cfg).model_type == "lapa_depth"

    def test_is_loaded_false_on_init(self) -> None:
        cfg = FeatureConfig(model_type="lapa_depth", depth_encoding=DepthEncoding.D_CONCAT)
        assert not LapaDepthExtractor(cfg).is_loaded

    def test_all_supported_encodings_accepted(self) -> None:
        for enc in (DepthEncoding.D_CONCAT, DepthEncoding.D_DIFF, DepthEncoding.D_NORMAL):
            cfg = FeatureConfig(model_type="lapa_depth", depth_encoding=enc)
            ext = LapaDepthExtractor(cfg)
            assert ext.config.depth_encoding == enc

    def test_extract_raises_value_error_without_depth_fields(self) -> None:
        cfg = FeatureConfig(model_type="lapa_depth", depth_encoding=DepthEncoding.D_DIFF)
        ext = LapaDepthExtractor(cfg)
        ext._model = object()  # bypass load guard
        with pytest.raises(ValueError, match="depth"):
            ext.extract(_rgb_sample())  # rgb-only sample, no depth

    def test_extract_raises_runtime_error_before_load(self) -> None:
        cfg = FeatureConfig(model_type="lapa_depth", depth_encoding=DepthEncoding.D_DIFF)
        ext = LapaDepthExtractor(cfg)
        # depth sample but not loaded
        with pytest.raises(RuntimeError, match="load()"):
            ext.extract(_depth_sample())

    def test_load_raises_file_not_found_when_no_depth_checkpoint_configured(self) -> None:
        """load() raises FileNotFoundError when depth_checkpoint_path is None."""
        cfg = FeatureConfig(model_type="lapa_depth")
        with pytest.raises(FileNotFoundError, match="depth checkpoint"):
            LapaDepthExtractor(cfg).load()

    def test_load_raises_file_not_found_for_missing_pt_file(
        self, tmp_path: Path
    ) -> None:
        """load() raises FileNotFoundError when the specified .pt file doesn't exist."""
        cfg = FeatureConfig(
            model_type="lapa_depth",
            depth_checkpoint_path=tmp_path / "missing.pt",
        )
        with pytest.raises(FileNotFoundError):
            LapaDepthExtractor(cfg).load()


# ---------------------------------------------------------------------------
# FusedFeatureExtractor
# ---------------------------------------------------------------------------


class TestFusedFeatureExtractor:
    def _make_rgb_ext(self) -> LapaRgbExtractor:
        return LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))

    def _make_depth_ext(self) -> LapaDepthExtractor:
        return LapaDepthExtractor(
            FeatureConfig(model_type="lapa_depth", depth_encoding=DepthEncoding.D_DIFF)
        )

    def test_rgb_only_requires_rgb_extractor(self) -> None:
        with pytest.raises(ValueError, match="rgb_extractor"):
            FusedFeatureExtractor(FusionMode.RGB_ONLY, rgb_extractor=None)

    def test_depth_only_requires_depth_extractor(self) -> None:
        with pytest.raises(ValueError, match="depth_extractor"):
            FusedFeatureExtractor(FusionMode.DEPTH_ONLY, depth_extractor=None)

    def test_rgb_depth_requires_both(self) -> None:
        with pytest.raises(ValueError):
            FusedFeatureExtractor(
                FusionMode.RGB_DEPTH, rgb_extractor=self._make_rgb_ext(), depth_extractor=None
            )

    def test_rgb_only_valid_construction(self) -> None:
        fused = FusedFeatureExtractor(FusionMode.RGB_ONLY, rgb_extractor=self._make_rgb_ext())
        assert fused.fusion_mode == FusionMode.RGB_ONLY

    def test_depth_only_valid_construction(self) -> None:
        fused = FusedFeatureExtractor(
            FusionMode.DEPTH_ONLY, depth_extractor=self._make_depth_ext()
        )
        assert fused.fusion_mode == FusionMode.DEPTH_ONLY

    def test_rgb_depth_valid_construction(self) -> None:
        fused = FusedFeatureExtractor(
            FusionMode.RGB_DEPTH,
            rgb_extractor=self._make_rgb_ext(),
            depth_extractor=self._make_depth_ext(),
        )
        assert fused.fusion_mode == FusionMode.RGB_DEPTH

    def test_load_propagates_to_rgb_extractor(self) -> None:
        rgb_ext = self._make_rgb_ext()
        fused = FusedFeatureExtractor(FusionMode.RGB_ONLY, rgb_extractor=rgb_ext)
        # load() should delegate to rgb_ext.load() which raises FileNotFoundError
        with pytest.raises(FileNotFoundError):
            fused.load()

    def test_extract_rgb_only_delegates_and_raises_runtime(self) -> None:
        fused = FusedFeatureExtractor(FusionMode.RGB_ONLY, rgb_extractor=self._make_rgb_ext())
        with pytest.raises(RuntimeError, match="load()"):
            fused.extract(_rgb_sample())


# ---------------------------------------------------------------------------
# concat_features
# ---------------------------------------------------------------------------


class TestConcatFeatures:
    def test_concatenates_features(self) -> None:
        fv_a = _make_fv(dim=64, sample_id="s0", model_type="lapa_rgb")
        fv_b = _make_fv(dim=128, sample_id="s0", model_type="lapa_depth")
        fused = concat_features(fv_a, fv_b)
        assert fused.features.shape == (192,)

    def test_model_type_is_composite(self) -> None:
        fv_a = _make_fv(dim=64, sample_id="s0", model_type="lapa_rgb")
        fv_b = _make_fv(dim=64, sample_id="s0", model_type="lapa_depth")
        fused = concat_features(fv_a, fv_b)
        assert "lapa_rgb" in fused.model_type
        assert "lapa_depth" in fused.model_type

    def test_sample_id_preserved(self) -> None:
        fv_a = _make_fv(sample_id="abc", model_type="lapa_rgb")
        fv_b = _make_fv(sample_id="abc", model_type="lapa_depth")
        assert concat_features(fv_a, fv_b).sample_id == "abc"

    def test_mismatched_sample_ids_raises_value_error(self) -> None:
        fv_a = _make_fv(sample_id="s0")
        fv_b = _make_fv(sample_id="s1")
        with pytest.raises(ValueError, match="sample_id"):
            concat_features(fv_a, fv_b)

    def test_metadata_merged(self) -> None:
        fv_a = _make_fv(sample_id="s0")
        fv_a.metadata["a"] = 1
        fv_b = _make_fv(sample_id="s0")
        fv_b.metadata["b"] = 2
        fused = concat_features(fv_a, fv_b)
        assert fused.metadata["a"] == 1
        assert fused.metadata["b"] == 2

    def test_metadata_b_wins_on_collision(self) -> None:
        fv_a = _make_fv(sample_id="s0")
        fv_a.metadata["key"] = "from_a"
        fv_b = _make_fv(sample_id="s0")
        fv_b.metadata["key"] = "from_b"
        fused = concat_features(fv_a, fv_b)
        assert fused.metadata["key"] == "from_b"

    def test_feature_dim_is_sum(self) -> None:
        fv_a = _make_fv(dim=50)
        fv_a.sample_id = "s0"
        fv_b = _make_fv(dim=75)
        fv_b.sample_id = "s0"
        fused = concat_features(fv_a, fv_b)
        assert fused.feature_dim == 125
