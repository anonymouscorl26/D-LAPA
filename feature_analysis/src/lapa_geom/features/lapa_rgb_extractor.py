"""RGB LAPA feature extractor.

LAPA (Latent Action Pretraining) uses a JAX-based architecture:
  - VQGAN vision encoder: maps a 256×256 RGB image to 256 discrete visual tokens.
  - LLaMA-2 transformer trunk: contextualises the visual + text tokens.
  - delta_head MLP (single Dense): projects the trunk's last hidden state to
    ``delta_vocab_size``=8 logits over the discrete action codebook.

Embedding modes (RGB):
  pre_mlp:  hidden state at the final ``<delta>`` slot BEFORE ``ln_f``
            and the ``delta_head`` MLP. Shape (4096,).
            **NOT** the same as ``pre_vq`` — this is deep in the LLaMA trunk,
            ~32 transformer blocks DOWNSTREAM of the VQGAN codebook lookup.
  mlp_last: hidden state at the final ``<delta>`` slot AFTER ``ln_f``,
            i.e. the immediate input to ``delta_head``. Shape (4096,).
            Same caveat as ``pre_mlp``: deep trunk hidden state, not VQ-stage.
  pre_vq:   VQGAN encoder latent z_e (after ``quant_conv``, before codebook
            lookup), mean-pooled over the 16×16 spatial grid. Shape (64,).
            This is the canonical "pre-VQ" representation in the standard
            VQ-VAE sense.
  post_vq:  VQGAN selected codebook embedding z_q (after argmin nearest-
            neighbour assignment), mean-pooled over 16×16. Shape (64,).
            Numerically equal in the forward pass to the selected codebook
            embedding, despite the straight-through estimator used at
            training time.

Sequence modes have no effect on these single-vector outputs.

Checkpoint layout (``config.checkpoint_path`` should point to a directory):
  {checkpoint_path}/tokenizer.model   - SentencePiece vocabulary
  {checkpoint_path}/vqgan/            - VQGAN checkpoint
  {checkpoint_path}/params/           - LLaMA-2 parameter checkpoint
"""

from __future__ import annotations

import numpy as np

from .base import BaseFeatureExtractor, FeatureVector
from ..data.sample import FramePairSample
from ..config import EmbedMode, FeatureConfig
from ._lapa_runner import (
    LAPA_HIDDEN_DIM,
    VQGAN_EMBED_DIM,
    build_lapa_inference,
    extract_mlp_last,
    extract_post_vq_emb,
    extract_pre_mlp,
    extract_pre_vq,
)


_RGB_ALLOWED_MODES = (
    EmbedMode.PRE_MLP,
    EmbedMode.MLP_LAST,
    EmbedMode.PRE_VQ,
    EmbedMode.POST_VQ,
)


class LapaRgbExtractor(BaseFeatureExtractor):
    """Feature extractor for the RGB LAPA model.

    Supports embed_mode = ``pre_mlp`` | ``mlp_last`` only.
    """

    MODEL_TYPE = "lapa_rgb"

    def __init__(self, config: FeatureConfig) -> None:
        super().__init__(config)
        if config.embed_mode not in _RGB_ALLOWED_MODES:
            raise ValueError(
                f"LapaRgbExtractor: embed_mode must be one of "
                f"{[m.value for m in _RGB_ALLOWED_MODES]}, got "
                f"{config.embed_mode!r}."
            )
        self._model = None

    def load(self) -> None:
        from ..utils.download import resolve_checkpoint

        ckpt_path = resolve_checkpoint(
            checkpoint_path=self.config.checkpoint_path,
            checkpoint_url=self.config.checkpoint_url,
            cache_dir=self.config.cache_dir,
            model_type=self.MODEL_TYPE,
        )
        self._model = build_lapa_inference(ckpt_path)

    def extract(self, sample: FramePairSample) -> FeatureVector:
        if self._model is None:
            raise RuntimeError(
                "LapaRgbExtractor: call load() before extract()."
            )

        if self.config.embed_mode == EmbedMode.PRE_MLP:
            features = extract_pre_mlp(self._model, sample.rgb_t)
        elif self.config.embed_mode == EmbedMode.MLP_LAST:
            features = extract_mlp_last(self._model, sample.rgb_t)
        elif self.config.embed_mode == EmbedMode.PRE_VQ:
            features = extract_pre_vq(self._model, sample.rgb_t)
        elif self.config.embed_mode == EmbedMode.POST_VQ:
            # Framework-level POST_VQ remains the mean-pooled continuous z_q
            # (``extract_post_vq_emb``) for backward compatibility with the
            # LIBERO-100 / CALVIN appendix results.  The compact 4-index
            # representation (``extract_post_vq``) is exposed only to the
            # libero2 grouped-probe analysis script.
            features = extract_post_vq_emb(self._model, sample.rgb_t)
        else:
            raise ValueError(
                f"LapaRgbExtractor: unsupported embed_mode {self.config.embed_mode!r}."
            )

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
        """Feature dimensionality: 4096 for pre_mlp/mlp_last, 64 for pre_vq/post_vq."""
        if self.config.embed_mode in (EmbedMode.PRE_VQ, EmbedMode.POST_VQ):
            return VQGAN_EMBED_DIM
        return LAPA_HIDDEN_DIM

    @property
    def model_type(self) -> str:
        return self.MODEL_TYPE
