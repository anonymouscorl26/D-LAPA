"""Depth LAPA feature extractor using the LAQ (LatentActionQuantization) model.

The depth extractor uses a separate model architecture from the RGB extractor:

- **RGB** uses LAPA-7B (LLaMA-2 + VQGAN), a JAX-based model loaded from a
  directory with ``tokenizer.model``, ``vqgan/``, and ``params/``.
- **Depth** uses LAQ (``LatentActionQuantization``), a PyTorch model loaded
  from a single ``.pt`` checkpoint file (e.g. ``vae.25000.pt``).

LAQ input format:
  Two depth frames (float32, any metric range) are normalised per-frame to
  [0, 1] (min-max), resized to 256×256, repeated to 3 channels, and stacked
  as ``[B, 3, 2, 256, 256]``.

Embedding modes:
  post_vq: 128-dim float32 vector (4 NSVQ codebook embeddings of dim 32, flattened).
  pre_vq:  1024-dim continuous vector (mean-pooled temporal encoder output
           ``last_tokens`` before NSVQ quantization).

Checkpoint resolution (``config.depth_checkpoint_path``):
  - A ``.pt`` file  → used directly.
  - A directory     → searches for ``vae.*.pt`` files; picks the last by name.
  - ``None``        → raises :class:`FileNotFoundError` with a clear message.
"""

from __future__ import annotations

import numpy as np

from .base import BaseFeatureExtractor, FeatureVector
from ..data.sample import FramePairSample
from ..config import EmbedMode, FeatureConfig
from ._laq_runner import (
    LAQ_ENCODER_DIM,
    LAQ_POST_VQ_CODES_DIM,
    LAQ_POST_VQ_DIM,
    LAQ_TOKENS_PER_DELTA,
    build_laq_inference,
    extract_laq_post_vq,
    extract_laq_post_vq_codes,
    extract_laq_pre_vq,
    resolve_laq_checkpoint,
)


class LapaDepthExtractor(BaseFeatureExtractor):
    """Feature extractor for the depth stream using the LAQ model.

    Unlike :class:`LapaRgbExtractor`, this extractor uses a standalone PyTorch
    ``.pt`` checkpoint (``LatentActionQuantization``) rather than the LAPA-7B
    JAX checkpoint.  Depth frames are preprocessed internally — no external
    depth encoding configuration is required.

    ``load()`` requires:
      - ``config.depth_checkpoint_path`` pointing to a valid ``vae.*.pt`` file
        (or a directory containing one).
      - The ``laq_model`` package to be importable (from the LAQ source tree).
      - A CUDA-capable GPU.

    Raises at load time, not construction time, so misconfigured extractors
    can still be created and inspected before weights are needed.
    """

    MODEL_TYPE = "lapa_depth"

    def __init__(self, config: FeatureConfig) -> None:
        super().__init__(config)
        self._model = None  # Set by load() on success.

    def load(self) -> None:
        """Resolve and load the LAQ depth checkpoint.

        Raises:
            FileNotFoundError: If ``depth_checkpoint_path`` is ``None`` or the
                               resolved path does not exist.
            ImportError:       If the ``laq_model`` package is not importable.
            RuntimeError:      If CUDA is unavailable.
        """
        ckpt_path = resolve_laq_checkpoint(self.config.depth_checkpoint_path)
        self._model = build_laq_inference(ckpt_path)

    def extract(self, sample: FramePairSample) -> FeatureVector:
        """Extract depth-stream features from a frame-pair sample.

        Args:
            sample: Must have non-None ``depth_t`` and ``depth_t1`` fields.

        Returns:
            :class:`FeatureVector` with shape ``(128,)`` for ``post_vq``,
            ``(1024,)`` for ``pre_vq``, or ``(4,)`` for ``post_vq_codes``
            (raw integer indices stored as float32).

        Raises:
            ValueError:   If ``depth_t`` or ``depth_t1`` is absent from *sample*.
            RuntimeError: If ``load()`` has not been called.
        """
        if sample.depth_t is None or sample.depth_t1 is None:
            raise ValueError(
                "LapaDepthExtractor requires non-None depth_t and depth_t1 "
                "in the FramePairSample."
            )

        if self._model is None:
            raise RuntimeError(
                "LapaDepthExtractor: call load() before extract(). "
                "The depth frames are present; model weights are the missing piece."
            )

        if self.config.embed_mode == EmbedMode.PRE_VQ:
            features = extract_laq_pre_vq(self._model, sample.depth_t, sample.depth_t1)
        elif self.config.embed_mode == EmbedMode.POST_VQ_CODES:
            features = extract_laq_post_vq_codes(self._model, sample.depth_t, sample.depth_t1)
        else:
            features = extract_laq_post_vq(self._model, sample.depth_t, sample.depth_t1)

        return FeatureVector(
            features=features,
            embed_mode=self.config.embed_mode.value,
            seq_mode=self.config.seq_mode.value,
            sample_id=sample.sample_id,
            dataset_name=sample.dataset_name,
            model_type=self.MODEL_TYPE,
            metadata={"trajectory_id": sample.trajectory_id},
        )

    @property
    def feature_dim(self) -> int:
        """Feature dimensionality: 128 (post_vq) or 1024 (pre_vq).

        Raises:
            RuntimeError: If ``load()`` has not been called yet.
        """
        if self._model is None:
            raise RuntimeError(
                "LapaDepthExtractor.feature_dim is not available until load() succeeds."
            )
        if self.config.embed_mode == EmbedMode.PRE_VQ:
            return LAQ_ENCODER_DIM
        return LAQ_POST_VQ_DIM

    @property
    def model_type(self) -> str:
        """Return ``'lapa_depth'``."""
        return self.MODEL_TYPE

