"""Unit test: verify that extract_laq_post_vq returns codebook embedding vectors.

The test builds a minimal stub of the LAQ model with a deterministic toy
codebook and confirms that:

1. The returned array has shape ``(LAQ_POST_VQ_DIM,)`` = ``(128,)``, not ``(4,)``.
2. The returned values match ``model.vq.codebooks[indices].flatten()`` exactly
   (z_q embeddings, not integer indices).
3. The values are NOT in {0, …, 7} (ruling out the old "return raw indices" bug).

These tests run without a real GPU checkpoint — the stub hijacks
``model(clip, return_only_codebook_ids=True)`` and ``model.vq.codebooks``.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

import torch  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal LAQ model stub
# ---------------------------------------------------------------------------


class _StubVQ:
    """Minimal VQ stub with a deterministic codebook."""

    def __init__(self, codebook: torch.Tensor) -> None:
        # codebooks: (codebook_size, quant_dim) = (8, 32)
        self.codebooks = torch.nn.Parameter(codebook)


class _StubLAQ:
    """Minimal LAQ model stub that returns pre-determined indices."""

    def __init__(self, codebook: torch.Tensor, forced_indices: list[int]) -> None:
        self.vq = _StubVQ(codebook)
        self._forced = torch.tensor([forced_indices], dtype=torch.long)  # [1, 4]

    def __call__(self, clip, *, return_only_codebook_ids: bool = False):
        assert return_only_codebook_ids, "stub only supports return_only_codebook_ids=True"
        return self._forced


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _make_depth() -> np.ndarray:
    """Return a small random depth map (float32)."""
    return np.random.default_rng(42).random((32, 32)).astype(np.float32)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPostVQReturnsEmbeddings:
    """extract_laq_post_vq must return codebook embeddings, not integer indices."""

    @pytest.fixture()
    def toy_setup(self):
        """Toy codebook of shape (8, 32) with unique rows, forced indices [2, 5, 0, 7]."""
        forced = [2, 5, 0, 7]
        # Each codebook row is a constant vector filled with row+1 (easy to verify).
        # Row 0 → all 1.0, row 1 → all 2.0, …, row 7 → all 8.0.
        codebook = torch.stack([
            torch.full((32,), float(i + 1)) for i in range(8)
        ])  # (8, 32)
        model = _StubLAQ(codebook, forced)
        depth_t = _make_depth()
        depth_t1 = _make_depth()
        return model, codebook, forced, depth_t, depth_t1

    def test_output_shape_is_128(self, toy_setup) -> None:
        """Output must be (128,), not (4,)."""
        from lapa_geom.features._laq_runner import extract_laq_post_vq

        model, codebook, forced, depth_t, depth_t1 = toy_setup
        out = extract_laq_post_vq(model, depth_t, depth_t1)
        assert out.shape == (128,), f"Expected (128,), got {out.shape}"

    def test_output_equals_codebook_lookup(self, toy_setup) -> None:
        """Returned values must equal codebook[indices].flatten()."""
        from lapa_geom.features._laq_runner import extract_laq_post_vq

        model, codebook, forced, depth_t, depth_t1 = toy_setup
        out = extract_laq_post_vq(model, depth_t, depth_t1)

        expected = codebook[torch.tensor(forced)].numpy().flatten()  # (128,)
        np.testing.assert_allclose(out, expected, atol=1e-6,
            err_msg="post_vq output does not match codebook[indices].flatten()")

    def test_output_not_integer_indices(self, toy_setup) -> None:
        """Values must NOT be in {0, …, 7} (rules out old 'return raw indices' bug)."""
        from lapa_geom.features._laq_runner import extract_laq_post_vq

        model, codebook, forced, depth_t, depth_t1 = toy_setup
        out = extract_laq_post_vq(model, depth_t, depth_t1)

        # With the toy codebook, values should be in {1.0, …, 8.0}, not {0, …, 7}.
        assert not np.all(
            (out >= 0) & (out <= 7) & (out == np.round(out))
        ), (
            "post_vq output looks like raw integer indices — "
            "expected codebook embedding vectors"
        )

    def test_output_dtype_float32(self, toy_setup) -> None:
        from lapa_geom.features._laq_runner import extract_laq_post_vq

        model, codebook, forced, depth_t, depth_t1 = toy_setup
        out = extract_laq_post_vq(model, depth_t, depth_t1)
        assert out.dtype == np.float32, f"Expected float32, got {out.dtype}"

    def test_laq_post_vq_dim_constant_matches_output(self, toy_setup) -> None:
        """LAQ_POST_VQ_DIM constant must equal the actual output size (128)."""
        from lapa_geom.features._laq_runner import LAQ_POST_VQ_DIM, extract_laq_post_vq

        model, codebook, forced, depth_t, depth_t1 = toy_setup
        out = extract_laq_post_vq(model, depth_t, depth_t1)
        assert out.shape[0] == LAQ_POST_VQ_DIM, (
            f"LAQ_POST_VQ_DIM={LAQ_POST_VQ_DIM} but output has {out.shape[0]} dims"
        )
