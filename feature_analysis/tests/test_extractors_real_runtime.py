"""Extractor integration tests against the real LAPA runtime.

Marked ``@pytest.mark.lapa_runtime`` and ``@pytest.mark.integration``.

RGB extractor tests are skipped unless:
  - ``latent_pretraining`` is importable
  - ``LAPA_CHECKPOINT_DIR`` env var points to a valid LAPA-7B directory

Depth extractor (LAQ) tests are skipped unless:
  - ``laq_model`` is importable (requires the laq/ source on sys.path)
  - ``LAQ_CHECKPOINT_PATH`` env var points to a ``vae.*.pt`` file

Run locally once checkpoints are available::

    LAPA_CHECKPOINT_DIR=/data/checkpoints/LAPA-7B-openx \\
    LAQ_CHECKPOINT_PATH=/home/linhkastner/lapa/LAPA/laq/results/vae.25000.pt \\
        pytest tests/test_extractors_real_runtime.py -m lapa_runtime -v

CI must NOT run these tests — ensure CI excludes ``-m lapa_runtime``.
No automatic checkpoint download.  No mocked inference results.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from lapa_geom.config import DepthEncoding, EmbedMode, FeatureConfig, SeqMode
from lapa_geom.data.sample import FramePairSample
from lapa_geom.features.lapa_depth_extractor import LapaDepthExtractor
from lapa_geom.features.lapa_rgb_extractor import LapaRgbExtractor
from lapa_geom.utils.runtime_checks import (
    is_lapa_runtime_available,
    validate_lapa_checkpoint_dir,
)


# ---------------------------------------------------------------------------
# Skip conditions — RGB (LAPA-7B)
# ---------------------------------------------------------------------------

_RUNTIME_AVAILABLE = is_lapa_runtime_available()

_CHECKPOINT_DIR_ENV = "LAPA_CHECKPOINT_DIR"
_checkpoint_path_raw = os.environ.get(_CHECKPOINT_DIR_ENV, "")
_CHECKPOINT_DIR: Path | None = Path(_checkpoint_path_raw) if _checkpoint_path_raw else None

_CHECKPOINT_VALID = (
    _CHECKPOINT_DIR is not None
    and validate_lapa_checkpoint_dir(_CHECKPOINT_DIR).is_valid
)

_SKIP_RUNTIME = pytest.mark.skipif(
    not _RUNTIME_AVAILABLE,
    reason=(
        "LAPA runtime not installed.  "
        "Install latent_pretraining and run with -m lapa_runtime."
    ),
)
_SKIP_CHECKPOINT = pytest.mark.skipif(
    not _CHECKPOINT_VALID,
    reason=(
        f"No valid checkpoint found.  "
        f"Set {_CHECKPOINT_DIR_ENV}=/path/to/LAPA-7B-openx with "
        "tokenizer.model, vqgan/, and params/ present."
    ),
)


# ---------------------------------------------------------------------------
# Skip conditions — Depth (LAQ)
# ---------------------------------------------------------------------------

_LAQ_CHECKPOINT_ENV = "LAQ_CHECKPOINT_PATH"
_laq_path_raw = os.environ.get(_LAQ_CHECKPOINT_ENV, "")
_LAQ_CHECKPOINT: Path | None = Path(_laq_path_raw) if _laq_path_raw else None
_LAQ_CHECKPOINT_EXISTS = _LAQ_CHECKPOINT is not None and _LAQ_CHECKPOINT.exists()


def _is_laq_importable() -> bool:
    from lapa_geom.features._laq_runner import _ensure_laq_on_syspath  # noqa: PLC0415
    _ensure_laq_on_syspath()
    try:
        import laq_model  # noqa: F401, PLC0415
        return True
    except ImportError:
        return False


_LAQ_IMPORTABLE = _is_laq_importable()

_SKIP_LAQ_IMPORT = pytest.mark.skipif(
    not _LAQ_IMPORTABLE,
    reason=(
        "laq_model is not importable.  "
        "Activate the lapa conda env or ensure laq/ is on sys.path."
    ),
)
_SKIP_LAQ_CHECKPOINT = pytest.mark.skipif(
    not _LAQ_CHECKPOINT_EXISTS,
    reason=(
        f"No LAQ checkpoint found.  "
        f"Set {_LAQ_CHECKPOINT_ENV}=/path/to/vae.25000.pt."
    ),
)


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------


def _rgb_sample(h: int = 256, w: int = 256) -> FramePairSample:
    rng = np.random.default_rng(42)
    return FramePairSample(
        rgb_t=rng.integers(0, 255, (h, w, 3), dtype=np.uint8),
        rgb_t1=rng.integers(0, 255, (h, w, 3), dtype=np.uint8),
        trajectory_id="traj0",
        timestep=0,
        dataset_name="synthetic",
        sample_id="synth-rgb-0",
    )


def _depth_sample(h: int = 256, w: int = 256) -> FramePairSample:
    rng = np.random.default_rng(7)
    return FramePairSample(
        rgb_t=rng.integers(0, 255, (h, w, 3), dtype=np.uint8),
        rgb_t1=rng.integers(0, 255, (h, w, 3), dtype=np.uint8),
        depth_t=rng.random((h, w)).astype(np.float32),
        depth_t1=rng.random((h, w)).astype(np.float32),
        trajectory_id="traj1",
        timestep=0,
        dataset_name="synthetic",
        sample_id="synth-depth-0",
    )


def _rgb_cfg(embed_mode: EmbedMode = EmbedMode.POST_VQ) -> FeatureConfig:
    assert _CHECKPOINT_DIR is not None
    return FeatureConfig(
        model_type="lapa_rgb",
        embed_mode=embed_mode,
        seq_mode=SeqMode.PER_STEP,
        checkpoint_path=_CHECKPOINT_DIR,
    )


def _depth_cfg(embed_mode: EmbedMode = EmbedMode.POST_VQ) -> FeatureConfig:
    assert _LAQ_CHECKPOINT is not None
    return FeatureConfig(
        model_type="lapa_depth",
        embed_mode=embed_mode,
        seq_mode=SeqMode.PER_STEP,
        depth_checkpoint_path=_LAQ_CHECKPOINT,
    )


# ---------------------------------------------------------------------------
# LapaRgbExtractor — load
# ---------------------------------------------------------------------------


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
def test_rgb_extractor_load_succeeds() -> None:
    """LapaRgbExtractor.load() must succeed with a valid checkpoint."""
    extractor = LapaRgbExtractor(_rgb_cfg())
    assert not extractor.is_loaded
    extractor.load()
    assert extractor.is_loaded


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
def test_rgb_extractor_feature_dim_post_vq() -> None:
    """feature_dim == 4 after load() with post_vq embed_mode."""
    extractor = LapaRgbExtractor(_rgb_cfg(EmbedMode.POST_VQ))
    extractor.load()
    assert extractor.feature_dim == 4


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
def test_rgb_extractor_feature_dim_pre_vq() -> None:
    """feature_dim == 256 after load() with pre_vq embed_mode."""
    extractor = LapaRgbExtractor(_rgb_cfg(EmbedMode.PRE_VQ))
    extractor.load()
    assert extractor.feature_dim == 256


# ---------------------------------------------------------------------------
# LapaRgbExtractor — extract
# ---------------------------------------------------------------------------


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
def test_rgb_extractor_extract_post_vq_shape() -> None:
    """extract() with post_vq returns FeatureVector with features shape (4,)."""
    from lapa_geom.features.base import FeatureVector

    extractor = LapaRgbExtractor(_rgb_cfg(EmbedMode.POST_VQ))
    extractor.load()
    result = extractor.extract(_rgb_sample())

    assert isinstance(result, FeatureVector)
    assert result.features.shape == (4,)
    assert result.features.dtype == np.float32


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
def test_rgb_extractor_extract_pre_vq_shape() -> None:
    """extract() with pre_vq returns FeatureVector with features shape (256,)."""
    from lapa_geom.features.base import FeatureVector

    extractor = LapaRgbExtractor(_rgb_cfg(EmbedMode.PRE_VQ))
    extractor.load()
    result = extractor.extract(_rgb_sample())

    assert isinstance(result, FeatureVector)
    assert result.features.shape == (256,)
    assert result.features.dtype == np.float32


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
def test_rgb_extractor_extract_returns_correct_model_type() -> None:
    extractor = LapaRgbExtractor(_rgb_cfg())
    extractor.load()
    result = extractor.extract(_rgb_sample())
    assert result.model_type == "lapa_rgb"


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
def test_rgb_extractor_extract_deterministic() -> None:
    """Two extract() calls on the same sample must return identical features."""
    extractor = LapaRgbExtractor(_rgb_cfg())
    extractor.load()
    sample = _rgb_sample()
    r1 = extractor.extract(sample)
    r2 = extractor.extract(sample)
    np.testing.assert_array_equal(r1.features, r2.features)


# ---------------------------------------------------------------------------
# LapaDepthExtractor — load (LAQ, real checkpoint)
# ---------------------------------------------------------------------------


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_LAQ_IMPORT
@_SKIP_LAQ_CHECKPOINT
def test_depth_extractor_load_succeeds() -> None:
    """LapaDepthExtractor.load() must succeed with a valid LAQ checkpoint."""
    extractor = LapaDepthExtractor(_depth_cfg())
    assert not extractor.is_loaded
    extractor.load()
    assert extractor.is_loaded


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_LAQ_IMPORT
@_SKIP_LAQ_CHECKPOINT
def test_depth_extractor_feature_dim_post_vq() -> None:
    """LAQ post_vq → feature_dim == 4 (code_seq_len)."""
    extractor = LapaDepthExtractor(_depth_cfg(EmbedMode.POST_VQ))
    extractor.load()
    assert extractor.feature_dim == 4


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_LAQ_IMPORT
@_SKIP_LAQ_CHECKPOINT
def test_depth_extractor_feature_dim_pre_vq() -> None:
    """LAQ pre_vq → feature_dim == 1024 (encoder dim)."""
    extractor = LapaDepthExtractor(_depth_cfg(EmbedMode.PRE_VQ))
    extractor.load()
    assert extractor.feature_dim == 1024


# ---------------------------------------------------------------------------
# LapaDepthExtractor — extract (LAQ, real checkpoint)
# ---------------------------------------------------------------------------


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_LAQ_IMPORT
@_SKIP_LAQ_CHECKPOINT
def test_depth_extractor_extract_post_vq_shape() -> None:
    """extract() post_vq returns FeatureVector with features shape (4,)."""
    from lapa_geom.features.base import FeatureVector  # noqa: PLC0415

    extractor = LapaDepthExtractor(_depth_cfg(EmbedMode.POST_VQ))
    extractor.load()
    result = extractor.extract(_depth_sample())

    assert isinstance(result, FeatureVector)
    assert result.features.shape == (4,)
    assert result.features.dtype == np.float32
    assert result.model_type == "lapa_depth"


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_LAQ_IMPORT
@_SKIP_LAQ_CHECKPOINT
def test_depth_extractor_extract_pre_vq_shape() -> None:
    """extract() pre_vq returns FeatureVector with features shape (1024,)."""
    from lapa_geom.features.base import FeatureVector  # noqa: PLC0415

    extractor = LapaDepthExtractor(_depth_cfg(EmbedMode.PRE_VQ))
    extractor.load()
    result = extractor.extract(_depth_sample())

    assert isinstance(result, FeatureVector)
    assert result.features.shape == (1024,)
    assert result.features.dtype == np.float32


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_LAQ_IMPORT
@_SKIP_LAQ_CHECKPOINT
def test_depth_extractor_extract_post_vq_indices_in_range() -> None:
    """Post-VQ indices must lie in {0, …, codebook_size-1} = {0, …, 7}."""
    extractor = LapaDepthExtractor(_depth_cfg(EmbedMode.POST_VQ))
    extractor.load()
    result = extractor.extract(_depth_sample())
    assert result.features.min() >= 0.0
    assert result.features.max() <= 7.0


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_LAQ_IMPORT
@_SKIP_LAQ_CHECKPOINT
def test_depth_extractor_extract_deterministic() -> None:
    """Two extract() calls on the same depth sample must return identical features."""
    extractor = LapaDepthExtractor(_depth_cfg())
    extractor.load()
    sample = _depth_sample()
    r1 = extractor.extract(sample)
    r2 = extractor.extract(sample)
    np.testing.assert_array_equal(r1.features, r2.features)


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_LAQ_IMPORT
@_SKIP_LAQ_CHECKPOINT
def test_depth_extractor_missing_depth_raises_value_error_even_after_load() -> None:
    """ValueError on missing depth must be raised before any model call."""
    extractor = LapaDepthExtractor(_depth_cfg())
    extractor.load()

    no_depth = FramePairSample(
        rgb_t=np.zeros((64, 64, 3), dtype=np.uint8),
        rgb_t1=np.zeros((64, 64, 3), dtype=np.uint8),
        trajectory_id="t",
        timestep=0,
        dataset_name="test",
        sample_id="nd-0",
    )
    with pytest.raises(ValueError):
        extractor.extract(no_depth)


# ---------------------------------------------------------------------------
# RGB + Depth concatenated (both checkpoints required)
# ---------------------------------------------------------------------------


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
@_SKIP_LAQ_IMPORT
@_SKIP_LAQ_CHECKPOINT
def test_rgb_depth_concat_shape() -> None:
    """RGB (4-dim post_vq) + Depth (4-dim post_vq) concatenates to (8,)."""
    from lapa_geom.features.fusion import concat_features  # noqa: PLC0415

    assert _CHECKPOINT_DIR is not None
    assert _LAQ_CHECKPOINT is not None

    rgb_cfg = FeatureConfig(
        model_type="lapa_rgb",
        embed_mode=EmbedMode.POST_VQ,
        seq_mode=SeqMode.PER_STEP,
        checkpoint_path=_CHECKPOINT_DIR,
    )
    depth_cfg = FeatureConfig(
        model_type="lapa_depth",
        embed_mode=EmbedMode.POST_VQ,
        seq_mode=SeqMode.PER_STEP,
        depth_checkpoint_path=_LAQ_CHECKPOINT,
    )
    rgb_ext = LapaRgbExtractor(rgb_cfg)
    depth_ext = LapaDepthExtractor(depth_cfg)
    rgb_ext.load()
    depth_ext.load()

    sample = _depth_sample()  # has both rgb and depth
    fv_rgb = rgb_ext.extract(sample)
    fv_depth = depth_ext.extract(sample)

    fv_concat = concat_features(fv_rgb, fv_depth)
    assert fv_concat.features.shape == (8,)
    assert fv_concat.model_type == "lapa_rgb+lapa_depth"


# ---------------------------------------------------------------------------
# Error paths (belt-and-suspenders with real runtime)
# ---------------------------------------------------------------------------


@pytest.mark.lapa_runtime
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
def test_rgb_extractor_extract_before_load_raises_runtime_error() -> None:
    assert _CHECKPOINT_DIR is not None
    extractor = LapaRgbExtractor(
        FeatureConfig(
            model_type="lapa_rgb",
            embed_mode=EmbedMode.POST_VQ,
            seq_mode=SeqMode.PER_STEP,
            checkpoint_path=_CHECKPOINT_DIR,
        )
    )
    with pytest.raises(RuntimeError, match="load()"):
        extractor.extract(_rgb_sample())
