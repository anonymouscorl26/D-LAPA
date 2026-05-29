"""Real LAPA runtime integration tests.

These tests are marked ``@pytest.mark.lapa_runtime`` and ``@pytest.mark.integration``.
They are SKIPPED unless:

  1. The ``latent_pretraining`` package is importable (runtime installed).
  2. The env var ``LAPA_CHECKPOINT_DIR`` points to a valid checkpoint directory.

To run locally once LAPA is installed::

    LAPA_CHECKPOINT_DIR=/data/checkpoints/LAPA-7B-openx \\
        pytest tests/test_lapa_runtime_integration.py -m lapa_runtime -v

CI must NOT run these tests.  Ensure CI config excludes ``-m lapa_runtime``.
Do NOT add auto-download logic here.  The checkpoint must already exist on disk.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from lapa_geom.utils.runtime_checks import (
    is_lapa_runtime_available,
    validate_lapa_checkpoint_dir,
)


# ---------------------------------------------------------------------------
# Skip conditions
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
        f"Set {_CHECKPOINT_DIR_ENV}=/path/to/LAPA-7B-openx and ensure "
        "tokenizer.model, vqgan/, params/ are present."
    ),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tiny_rgb_uint8(h: int = 256, w: int = 256) -> np.ndarray:
    """Return a deterministic (H, W, 3) uint8 image."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Runtime availability — these run whenever the marker is selected,
# but skip cleanly when the runtime is absent.
# ---------------------------------------------------------------------------


@pytest.mark.lapa_runtime
@_SKIP_RUNTIME
def test_latent_pretraining_importable() -> None:
    """Verify latent_pretraining is importable with its key sub-modules."""
    from latent_pretraining.inference import LAPAInference  # noqa: F401
    from latent_pretraining.delta_llama import VideoLLaMAConfig  # noqa: F401

    assert LAPAInference is not None
    assert VideoLLaMAConfig is not None


@pytest.mark.lapa_runtime
@_SKIP_RUNTIME
def test_tux_importable() -> None:
    """Verify tux (LAPA's JAX utilities) is importable."""
    from tux import JaxDistributedConfig, set_random_seed  # noqa: F401

    assert JaxDistributedConfig is not None


# ---------------------------------------------------------------------------
# build_lapa_inference — requires runtime + checkpoint
# ---------------------------------------------------------------------------


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
def test_build_lapa_inference_returns_model() -> None:
    """build_lapa_inference() must return a non-None object with .inference()."""
    from lapa_geom.features._lapa_runner import build_lapa_inference

    assert _CHECKPOINT_DIR is not None  # narrowed for type checker
    model = build_lapa_inference(_CHECKPOINT_DIR)
    assert model is not None
    assert hasattr(model, "inference"), "LAPAInference must expose .inference()"


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
def test_build_lapa_inference_model_has_vqgan() -> None:
    """The built model must expose the inner DeltaSampler for pre_vq extraction."""
    from lapa_geom.features._lapa_runner import build_lapa_inference

    assert _CHECKPOINT_DIR is not None
    model = build_lapa_inference(_CHECKPOINT_DIR)
    # DeltaSampler is accessible as model.model
    assert hasattr(model, "model"), "LAPAInference must expose inner .model (DeltaSampler)"
    sampler = model.model
    assert hasattr(sampler, "_read_process_vision"), (
        "DeltaSampler must expose ._read_process_vision() for pre_vq extraction"
    )


# ---------------------------------------------------------------------------
# extract_post_vq — requires runtime + checkpoint
# ---------------------------------------------------------------------------


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
def test_extract_post_vq_shape_and_dtype() -> None:
    """extract_post_vq must return a (4,) float32 array."""
    from lapa_geom.features._lapa_runner import build_lapa_inference, extract_post_vq
    from lapa_geom.features._lapa_runner import TOKENS_PER_DELTA

    assert _CHECKPOINT_DIR is not None
    model = build_lapa_inference(_CHECKPOINT_DIR)
    image = _tiny_rgb_uint8()
    result = extract_post_vq(model, image)

    assert isinstance(result, np.ndarray), "Must return numpy array"
    assert result.shape == (TOKENS_PER_DELTA,), f"Expected ({TOKENS_PER_DELTA},), got {result.shape}"
    assert result.dtype == np.float32, f"Expected float32, got {result.dtype}"


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
def test_extract_post_vq_values_in_range() -> None:
    """Action tokens from extract_post_vq must be in the discrete range {0, …, 7}."""
    from lapa_geom.features._lapa_runner import build_lapa_inference, extract_post_vq

    assert _CHECKPOINT_DIR is not None
    model = build_lapa_inference(_CHECKPOINT_DIR)
    result = extract_post_vq(model, _tiny_rgb_uint8())
    assert np.all(result >= 0) and np.all(result <= 7), (
        f"Token values must be in {{0,...,7}}, got: {result}"
    )


# ---------------------------------------------------------------------------
# extract_pre_vq — requires runtime + checkpoint
# ---------------------------------------------------------------------------


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
def test_extract_pre_vq_shape_and_dtype() -> None:
    """extract_pre_vq must return a (256,) float32 array."""
    from lapa_geom.features._lapa_runner import build_lapa_inference, extract_pre_vq
    from lapa_geom.features._lapa_runner import VQGAN_TOKENS_PER_FRAME

    assert _CHECKPOINT_DIR is not None
    model = build_lapa_inference(_CHECKPOINT_DIR)
    result = extract_pre_vq(model, _tiny_rgb_uint8())

    assert isinstance(result, np.ndarray)
    assert result.shape == (VQGAN_TOKENS_PER_FRAME,), (
        f"Expected ({VQGAN_TOKENS_PER_FRAME},), got {result.shape}"
    )
    assert result.dtype == np.float32


@pytest.mark.lapa_runtime
@pytest.mark.integration
@_SKIP_RUNTIME
@_SKIP_CHECKPOINT
def test_extract_pre_vq_deterministic() -> None:
    """extract_pre_vq must return the same tokens for the same input image."""
    from lapa_geom.features._lapa_runner import build_lapa_inference, extract_pre_vq

    assert _CHECKPOINT_DIR is not None
    model = build_lapa_inference(_CHECKPOINT_DIR)
    image = _tiny_rgb_uint8()
    result_a = extract_pre_vq(model, image)
    result_b = extract_pre_vq(model, image)
    np.testing.assert_array_equal(result_a, result_b)


# ---------------------------------------------------------------------------
# depth_encoding_to_uint8_rgb — pure numpy, no runtime needed
# ---------------------------------------------------------------------------


@pytest.mark.lapa_runtime
def test_depth_encoding_to_uint8_rgb_d_diff() -> None:
    """depth_encoding_to_uint8_rgb handles a 3-channel D_DIFF tensor."""
    from lapa_geom.features._lapa_runner import depth_encoding_to_uint8_rgb

    rng = np.random.default_rng(1)
    encoded = rng.standard_normal((3, 64, 64)).astype(np.float32)
    result = depth_encoding_to_uint8_rgb(encoded)
    assert result.shape == (64, 64, 3)
    assert result.dtype == np.uint8


@pytest.mark.lapa_runtime
def test_depth_encoding_to_uint8_rgb_d_concat_padded() -> None:
    """depth_encoding_to_uint8_rgb pads a 2-channel D_CONCAT tensor."""
    from lapa_geom.features._lapa_runner import depth_encoding_to_uint8_rgb

    rng = np.random.default_rng(2)
    encoded = rng.standard_normal((2, 32, 32)).astype(np.float32)
    result = depth_encoding_to_uint8_rgb(encoded)
    assert result.shape == (32, 32, 3)
    # Third channel must be all zeros (padding)
    assert np.all(result[:, :, 2] == 0)


@pytest.mark.lapa_runtime
def test_depth_encoding_to_uint8_rgb_d_normal_truncated() -> None:
    """depth_encoding_to_uint8_rgb uses first 3 channels of a 6-channel D_NORMAL tensor."""
    from lapa_geom.features._lapa_runner import depth_encoding_to_uint8_rgb

    rng = np.random.default_rng(3)
    encoded = rng.standard_normal((6, 16, 16)).astype(np.float32)
    result = depth_encoding_to_uint8_rgb(encoded)
    assert result.shape == (16, 16, 3)
    assert result.dtype == np.uint8
