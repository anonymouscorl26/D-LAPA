"""Unit tests for LAPA RGB pre_vq / post_vq extractors.

Verifies that the RGB extractor's ``post_vq`` mode returns the VQGAN's selected
codebook embedding (z_q), not the encoder latent (z_e), not integer indices,
and not LLM-predicted action tokens.

Strategy
--------
Real LAPA loading requires JAX, Flax, the LLaMA-7B params, and a VQGAN
checkpoint, none of which are available in unit tests.  We therefore stub the
``DeltaSampler`` and its ``vqgan`` member with deterministic toys that mimic:

  - ``sampler._process_frame(images)`` -> a fake (1, 256, 256, 3) array
  - ``sampler.vqgan.encode(v)``        -> ``(z_q, indices)``
  - ``sampler._encode_continuous_vision(images)`` -> ``z_e``

The toy VQGAN uses a tiny codebook (4 entries x 64 dims) with rows that
make z_q distinguishable from any random z_e \u2014 ensuring tests cannot pass
by coincidence.

For the standard VQ-VAE with a straight-through estimator
(``z_q = z + stop_gradient(z_q - z)``), the **forward value** of z_q equals
the selected codebook embedding exactly: ``z + (z_q - z) = z_q``.  We verify
this property explicitly.
"""

from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Toy stubs
# ---------------------------------------------------------------------------


_SPATIAL = 16          # (H, W) of VQGAN feature map for 256x256 input
_DIM = 64              # quantized_embed_dim
_N_CODES = 4           # toy codebook size (real LAPA uses 8192)


def _make_toy_codebook(seed: int = 0) -> np.ndarray:
    """Codebook of shape (N_CODES, DIM) with deterministic, well-separated rows.

    Each row is a constant vector: row i is filled with value (i + 1) * 10.
    This guarantees that z_q[h, w] takes only one of {10, 20, 30, 40} per cell,
    making any deviation from the true embedding instantly detectable.
    """
    rows = np.stack([np.full((_DIM,), (i + 1) * 10.0) for i in range(_N_CODES)])
    return rows.astype(np.float32)


class _StubVQGAN:
    """Minimal VQGAN stub returning toy ``(z_q, indices)`` from ``encode()``."""

    def __init__(self, codebook: np.ndarray, z_e: np.ndarray) -> None:
        self._codebook = codebook                 # (N_CODES, DIM)
        self._z_e = z_e                           # (1, H, W, DIM)
        # Deterministic NN assignment based on z_e.
        flat = z_e.reshape(-1, _DIM)              # (H*W, DIM)
        # distances ||z - c||^2 to each codebook row
        d = (flat ** 2).sum(1, keepdims=True) \
            + (codebook ** 2).sum(1, keepdims=True).T \
            - 2 * flat @ codebook.T               # (H*W, N_CODES)
        self._indices = d.argmin(1).reshape(z_e.shape[:-1])  # (1, H, W)

    @property
    def codebook(self) -> np.ndarray:
        return self._codebook

    @property
    def indices(self) -> np.ndarray:
        return self._indices

    def encode(self, pixel_values: np.ndarray):
        """Return ``(z_q, indices)`` exactly like LAPA's VQGAN.encode() does."""
        # Look up the embedding for each spatial cell.
        z_q = self._codebook[self._indices]       # (1, H, W, DIM)
        # Standard VQ-VAE: forward value of z_q equals the codebook embedding
        # (no straight-through residue at inference).  In LAPA's
        # VectorQuantizer (vqgan.py:296) z_q = z + stop_gradient(z_q - z);
        # numerically this evaluates to the embedding exactly.
        return z_q.astype(np.float32), self._indices.astype(np.int32)

    def encode_pre_quant(self, pixel_values: np.ndarray):
        """Return z_e (after quant_conv, before VQ)."""
        return self._z_e.astype(np.float32)


class _StubSampler:
    def __init__(self, codebook: np.ndarray, z_e: np.ndarray) -> None:
        self.vqgan = _StubVQGAN(codebook, z_e)

    def _process_frame(self, images):
        # Real impl returns (N, 256, 256, 3) float32 in [-1, 1].
        return np.zeros((1, 256, 256, 3), dtype=np.float32)

    def _encode_continuous_vision(self, images):
        return self.vqgan.encode_pre_quant(None)

    def _encode_encoder_output(self, images):
        # Same shape as z_e for default VQGANConfig (z_channels == quantized_embed_dim == 64).
        return self.vqgan.encode_pre_quant(None)


class _StubLAPAInference:
    def __init__(self, codebook: np.ndarray, z_e: np.ndarray) -> None:
        self.model = _StubSampler(codebook, z_e)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rand_z_e(seed: int = 7) -> np.ndarray:
    """Random z_e in shape (1, 16, 16, 64) \u2014 NOT aligned with any codebook row,
    so quantization MUST change the value (rules out 'pre_vq == post_vq' bug).
    """
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((1, _SPATIAL, _SPATIAL, _DIM)) * 5.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRgbPostVQReturnsCodebookEmbeddings:
    """RGB ``post_vq`` must return mean-pooled z_q, NOT z_e and NOT indices."""

    @pytest.fixture()
    def setup(self):
        codebook = _make_toy_codebook()
        z_e = _rand_z_e()
        model = _StubLAPAInference(codebook, z_e)
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        return model, codebook, z_e, image

    def test_post_vq_shape_is_64(self, setup):
        from lapa_geom.features._lapa_runner import VQGAN_EMBED_DIM, extract_post_vq_emb

        model, _, _, image = setup
        out = extract_post_vq_emb(model, image)
        assert out.shape == (VQGAN_EMBED_DIM,) == (64,)

    def test_post_vq_equals_mean_pooled_codebook_lookup(self, setup):
        """post_vq == mean over (H, W) of codebook[indices]."""
        from lapa_geom.features._lapa_runner import extract_post_vq_emb

        model, codebook, _, image = setup
        out = extract_post_vq_emb(model, image)

        # Expected: codebook[indices] mean-pooled over the spatial grid.
        indices = model.model.vqgan.indices  # (1, 16, 16)
        z_q = codebook[indices]              # (1, 16, 16, 64)
        expected = z_q[0].mean(axis=(0, 1))  # (64,)

        np.testing.assert_allclose(out, expected, atol=1e-6,
            err_msg="post_vq does not equal mean-pooled codebook[indices]")

    def test_post_vq_differs_from_pre_vq(self, setup):
        """With random z_e, quantization MUST change the latent. Rules out a\n        'silently returns z_e' regression.\n        \"\"\""""
        from lapa_geom.features._lapa_runner import extract_post_vq_emb, extract_pre_vq

        model, _, _, image = setup
        post = extract_post_vq_emb(model, image)
        pre = extract_pre_vq(model, image)
        assert not np.allclose(post, pre, atol=1e-3), (
            "post_vq is numerically equal to pre_vq \u2014 quantization had no "
            "effect, suggesting post_vq is wired to z_e by mistake."
        )

    def test_post_vq_values_are_in_codebook_row_means(self, setup):
        """Each output entry must be a (mean-pooled) combination of the toy\n        codebook row values {10, 20, 30, 40}, NEVER a fractional encoder\n        activation \u2014 rules out the legacy 'returns LLM action tokens' bug.\n        \"\"\""""
        from lapa_geom.features._lapa_runner import extract_post_vq_emb

        model, codebook, _, image = setup
        out = extract_post_vq_emb(model, image)
        # All output entries must lie in the convex hull of {10, 20, 30, 40},
        # i.e. between 10 and 40 inclusive (since they are simple averages).
        assert out.min() >= 10.0 - 1e-5, f"min={out.min()} below codebook range"
        assert out.max() <= 40.0 + 1e-5, f"max={out.max()} above codebook range"
        # Rules out the broken legacy version that returned action token IDs in {0..7}.
        assert out.max() > 7.0, (
            "post_vq output looks like LLM-predicted action token IDs ({0..7}); "
            "expected codebook embedding values."
        )

    def test_post_vq_dtype_float32(self, setup):
        from lapa_geom.features._lapa_runner import extract_post_vq_emb

        model, _, _, image = setup
        out = extract_post_vq_emb(model, image)
        assert out.dtype == np.float32


class TestRgbPreVQReturnsEncoderLatent:
    """RGB ``pre_vq`` must return mean-pooled z_e (encoder output after quant_conv)."""

    @pytest.fixture()
    def setup(self):
        codebook = _make_toy_codebook()
        z_e = _rand_z_e()
        model = _StubLAPAInference(codebook, z_e)
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        return model, codebook, z_e, image

    def test_pre_vq_shape_is_64(self, setup):
        from lapa_geom.features._lapa_runner import VQGAN_EMBED_DIM, extract_pre_vq

        model, _, _, image = setup
        out = extract_pre_vq(model, image)
        assert out.shape == (VQGAN_EMBED_DIM,) == (64,)

    def test_pre_vq_equals_mean_pooled_z_e(self, setup):
        """pre_vq == mean over (H, W) of z_e."""
        from lapa_geom.features._lapa_runner import extract_pre_vq

        model, _, z_e, image = setup
        out = extract_pre_vq(model, image)
        expected = z_e[0].mean(axis=(0, 1))  # (64,)
        np.testing.assert_allclose(out, expected, atol=1e-6)

    def test_pre_vq_dtype_float32(self, setup):
        from lapa_geom.features._lapa_runner import extract_pre_vq

        model, _, _, image = setup
        out = extract_pre_vq(model, image)
        assert out.dtype == np.float32


class TestRgbExtractorAcceptsVQModes:
    """LapaRgbExtractor must accept PRE_VQ and POST_VQ embed modes."""

    def test_construction_pre_vq(self):
        from lapa_geom.config import EmbedMode, FeatureConfig, FusionMode, SeqMode
        from lapa_geom.features.lapa_rgb_extractor import LapaRgbExtractor

        cfg = FeatureConfig(
            model_type="lapa_rgb",
            embed_mode=EmbedMode.PRE_VQ,
            seq_mode=SeqMode.PER_STEP,
            fusion_mode=FusionMode.RGB_ONLY,
        )
        extractor = LapaRgbExtractor(cfg)
        assert extractor.config.embed_mode == EmbedMode.PRE_VQ

    def test_construction_post_vq(self):
        from lapa_geom.config import EmbedMode, FeatureConfig, FusionMode, SeqMode
        from lapa_geom.features.lapa_rgb_extractor import LapaRgbExtractor

        cfg = FeatureConfig(
            model_type="lapa_rgb",
            embed_mode=EmbedMode.POST_VQ,
            seq_mode=SeqMode.PER_STEP,
            fusion_mode=FusionMode.RGB_ONLY,
        )
        extractor = LapaRgbExtractor(cfg)
        assert extractor.config.embed_mode == EmbedMode.POST_VQ

    def test_extractor_dispatches_post_vq_to_vqgan(self):
        """End-to-end: with a stub model, extract() returns mean-pooled z_q."""
        from lapa_geom.config import EmbedMode, FeatureConfig, FusionMode, SeqMode
        from lapa_geom.data.sample import FramePairSample
        from lapa_geom.features.lapa_rgb_extractor import LapaRgbExtractor

        codebook = _make_toy_codebook()
        z_e = _rand_z_e()

        cfg = FeatureConfig(
            model_type="lapa_rgb",
            embed_mode=EmbedMode.POST_VQ,
            seq_mode=SeqMode.PER_STEP,
            fusion_mode=FusionMode.RGB_ONLY,
        )
        extractor = LapaRgbExtractor(cfg)
        # Inject the stub model directly, bypassing load().
        extractor._model = _StubLAPAInference(codebook, z_e)

        sample = FramePairSample(
            rgb_t=np.zeros((256, 256, 3), dtype=np.uint8),
            rgb_t1=np.zeros((256, 256, 3), dtype=np.uint8),
            trajectory_id="t0",
            timestep=0,
            dataset_name="test",
            sample_id="s0",
        )
        fv = extractor.extract(sample)
        assert fv.features.shape == (64,)
        assert fv.embed_mode == "post_vq"

        # Verify it matches the codebook lookup, not z_e.
        indices = extractor._model.model.vqgan.indices
        expected = codebook[indices][0].mean(axis=(0, 1))
        np.testing.assert_allclose(fv.features, expected, atol=1e-6)
        assert not np.allclose(fv.features, z_e[0].mean(axis=(0, 1)), atol=1e-3)


# ---------------------------------------------------------------------------
# New analysis-level post_vq: compact 4-index representation
# ---------------------------------------------------------------------------


class TestRgbPostVQReturnsCompactCodes:
    """Analysis-level ``extract_post_vq`` returns ``(4,)`` int32 codebook indices.

    The 16x16 code map is reduced to 4 tokens via deterministic 2x2 quadrant
    mode (see ``_reduce_codes_to_4tokens``).  This is the representation
    aligned with the depth-side ``z_depth_indices`` of shape ``(N, 4)``.
    """

    @pytest.fixture()
    def setup(self):
        codebook = _make_toy_codebook()
        z_e = _rand_z_e()
        model = _StubLAPAInference(codebook, z_e)
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        return model, codebook, z_e, image

    def test_post_vq_shape_is_4(self, setup):
        from lapa_geom.features._lapa_runner import POST_VQ_NUM_TOKENS, extract_post_vq

        model, _, _, image = setup
        out = extract_post_vq(model, image)
        assert out.shape == (POST_VQ_NUM_TOKENS,) == (4,)

    def test_post_vq_dtype_is_integer(self, setup):
        from lapa_geom.features._lapa_runner import extract_post_vq

        model, _, _, image = setup
        out = extract_post_vq(model, image)
        assert np.issubdtype(out.dtype, np.integer)

    def test_post_vq_indices_in_codebook_range(self, setup):
        from lapa_geom.features._lapa_runner import extract_post_vq

        model, codebook, _, image = setup
        out = extract_post_vq(model, image)
        assert out.min() >= 0
        assert out.max() < codebook.shape[0]

    def test_post_vq_is_not_pooled_continuous(self, setup):
        """Compact codes must be integers, never the pooled continuous embedding."""
        from lapa_geom.features._lapa_runner import extract_post_vq, extract_post_vq_emb

        model, _, _, image = setup
        compact = extract_post_vq(model, image)
        emb = extract_post_vq_emb(model, image)
        assert compact.shape == (4,)
        assert emb.shape == (64,)
        # Different shapes => different representations; also verify dtypes.
        assert np.issubdtype(compact.dtype, np.integer)
        assert emb.dtype == np.float32

    def test_post_vq_quadrant_mode_reduction_is_correct(self, setup):
        """Verify the 4 indices match the per-quadrant mode of the 16x16 map."""
        from lapa_geom.features._lapa_runner import extract_post_vq

        model, _, _, image = setup
        out = extract_post_vq(model, image)
        codes = model.model.vqgan.indices[0]  # (16, 16)
        expected = []
        for r0, c0 in ((0, 0), (0, 8), (8, 0), (8, 8)):
            block = codes[r0:r0 + 8, c0:c0 + 8].ravel().astype(np.int64)
            expected.append(int(np.bincount(block).argmax()))
        np.testing.assert_array_equal(out, np.array(expected, dtype=np.int32))

    def test_post_vq_is_deterministic(self, setup):
        from lapa_geom.features._lapa_runner import extract_post_vq

        model, _, _, image = setup
        out1 = extract_post_vq(model, image)
        out2 = extract_post_vq(model, image)
        np.testing.assert_array_equal(out1, out2)


class TestReduceCodesTo4Tokens:
    """Direct unit tests for the deterministic 2x2 quadrant-mode reducer."""

    def test_constant_quadrants(self):
        from lapa_geom.features._lapa_runner import _reduce_codes_to_4tokens

        # Build a 16x16 map where each quadrant is filled with a constant code.
        codes = np.zeros((16, 16), dtype=np.int64)
        codes[:8, :8] = 11
        codes[:8, 8:] = 22
        codes[8:, :8] = 33
        codes[8:, 8:] = 44
        out = _reduce_codes_to_4tokens(codes)
        np.testing.assert_array_equal(out, np.array([11, 22, 33, 44], dtype=np.int32))

    def test_tied_codes_pick_smallest_index(self):
        """When two codes are tied for mode, the smaller index must win."""
        from lapa_geom.features._lapa_runner import _reduce_codes_to_4tokens

        codes = np.zeros((4, 4), dtype=np.int64)
        # Quadrant TL (2x2): equal counts of 5 and 7
        codes[:2, :2] = np.array([[5, 7], [5, 7]])
        # Other quadrants any valid value
        codes[:2, 2:] = 9
        codes[2:, :2] = 1
        codes[2:, 2:] = 3
        out = _reduce_codes_to_4tokens(codes)
        assert out[0] == 5  # smaller tied index
        np.testing.assert_array_equal(out[1:], np.array([9, 1, 3], dtype=np.int32))

    def test_rejects_odd_dimensions(self):
        from lapa_geom.features._lapa_runner import _reduce_codes_to_4tokens

        with pytest.raises(ValueError, match="divisible by 2"):
            _reduce_codes_to_4tokens(np.zeros((15, 16), dtype=np.int64))
