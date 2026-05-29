"""Shared helpers for LAPA-based feature extractors.

This module isolates all LAPA/JAX imports and runtime logic so that
LapaRgbExtractor and LapaDepthExtractor can share the same initialization
and inference helpers without duplicating code.

Everything here is imported lazily (inside functions) so that the package
is importable without the LAPA dependencies installed.

The LAPA source tree (latent_pretraining package) is vendored as a git
submodule at ``vendor/lapa/`` in the repository root.  The helper
``_ensure_lapa_on_syspath()`` adds it to ``sys.path`` automatically before
any import of ``latent_pretraining``, so no PYTHONPATH export is needed.

To initialise the submodule on a fresh clone::

    git submodule update --init
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from lapa_geom.config import SeqMode

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Number of discrete action tokens generated per frame-pair by the LLM.
# Matches the default tokens_per_delta=4 in LAPA's inference script.
TOKENS_PER_DELTA: int = 4

# Number of spatial patch positions in the VQGAN encoder output for a 256×256 input
# (16×16 patches, one per spatial token position).  Retained for reference only;
# the pre_vq feature extractor no longer returns per-token discrete indices.
VQGAN_TOKENS_PER_FRAME: int = 256

# Embed dimension of the VQGAN pre/post-quantization continuous activations.
# Equals VQGANConfig.quantized_embed_dim, empirically confirmed as 64 for the
# released LAPA-7B-openx checkpoint.  Used for both ``pre_vq`` (z_e, after
# quant_conv, before codebook lookup) and ``post_vq_emb`` (z_q, codebook
# embedding selected by argmin distance).  Shape after mean-pooling over
# (H, W): ``(VQGAN_EMBED_DIM,)`` = ``(64,)``.
VQGAN_EMBED_DIM: int = 64

# Codebook size of the released LAPA-7B-openx VQGAN.  Used to validate
# ``extract_post_vq`` outputs lie within ``[0, VQGAN_VOCAB_SIZE)``.
VQGAN_VOCAB_SIZE: int = 8192

# Spatial grid side of the VQGAN code map for a 256×256 input (16×16 = 256
# token positions per frame).
VQGAN_GRID_SIDE: int = 16

# Number of post-VQ token indices exposed at the analysis level.  Aligned
# with the depth-side ``z_depth_indices`` shape ``(N, 4)`` and with LAPA's
# ``TOKENS_PER_DELTA = 4`` action-token convention.  ``extract_post_vq``
# deterministically reduces the 16×16 code map to 4 tokens via 2×2 quadrant
# mode (see ``_reduce_codes_to_4tokens``).
POST_VQ_NUM_TOKENS: int = 4

# Channel depth of the VQGAN encoder output BEFORE ``quant_conv`` is applied.
# Equals ``VQGANConfig.z_channels``.  Default matches LAPA-7B-openx (z_channels=64).
# NOTE: this is NOT the standard VQ-VAE "pre_vq" — the canonical pre-VQ
# representation is z_e (after quant_conv).  Exposed here only for diagnostics
# (e.g. comparing what the 1×1 ``quant_conv`` projection does to the encoder
# output).
VQGAN_ENCODER_DIM: int = 64

# update_llama_config string matching the released LAPA-7B-openx checkpoint.
_UPDATE_LLAMA_CONFIG = (
    "dict(delta_vocab_size=8,sample_mode='text',theta=50000000,"
    "max_sequence_length=32768,scan_attention=False,"
    "scan_query_chunk_size=128,scan_key_chunk_size=128,"
    "scan_mlp=False,scan_mlp_chunk_size=8192,scan_layers=True)"
)


# ---------------------------------------------------------------------------
# Submodule sys.path helper
# ---------------------------------------------------------------------------


def _ensure_lapa_on_syspath() -> None:
    """Add ``vendor/lapa`` to ``sys.path`` if not already present.

    Walks up from this file to find the repository root, then inserts
    ``vendor/lapa`` so that ``import latent_pretraining`` resolves to the
    vendored git submodule.  Idempotent — safe to call multiple times.

    If the submodule directory is absent (e.g. the submodule was not
    initialised), this function does nothing; the subsequent import will
    raise ``ImportError`` which is caught and converted to
    ``NotImplementedError`` with a clear message by ``require_lapa_runtime()``.
    """
    here = Path(__file__).resolve()
    # Walk up at most 6 levels to find the repo root (where vendor/lapa lives).
    for _ in range(6):
        candidate = here.parent / "vendor" / "lapa"
        if candidate.is_dir():
            path_str = str(candidate)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
            return
        here = here.parent


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


class _VQGANOnlySampler:
    """Minimal DeltaSampler-compatible wrapper that loads ONLY the VQGAN encoder.

    Used for ``pre_vq`` and ``post_vq`` embed modes where the LLaMA-2 trunk
    is not needed.  Saves ~13 GB of GPU memory versus loading ``LAPAInference``,
    allowing multiple containers to run in parallel on the same GPU.

    Exposes the same interface used by ``extract_pre_vq()`` and
    ``extract_post_vq()``:
      - ``self.vqgan.encode(vision)``         → (z_q, indices)
      - ``self._process_frame(images)``       → preprocessed float32 array
      - ``self._encode_continuous_vision(images)`` → z_e (pre-quantization)
    """

    def __init__(self, vqgan_checkpoint: str) -> None:
        import numpy as _np  # local alias to avoid shadowing module-level np
        import albumentations as _alb  # noqa: PLC0415 — lazy import

        _ensure_lapa_on_syspath()
        try:
            from latent_pretraining.vqgan import VQGAN  # noqa: PLC0415
        except ImportError as exc:
            raise NotImplementedError(
                f"latent_pretraining.vqgan not importable: {exc}"
            ) from exc

        self.vqgan = VQGAN(vqgan_checkpoint, replicate=False)
        self._np = _np
        self._alb = _alb

    def _process_frame(self, images) -> np.ndarray:
        """Resize to 256×256 and normalize to [-1, 1]."""
        preprocessor = self._alb.Compose([
            self._alb.LongestMaxSize(max_size=256),
            self._alb.Resize(256, 256),
        ])
        out = []
        for image in images:
            img = self._np.array(image).astype(np.uint8)
            img = preprocessor(image=img)["image"]
            img = (img / 127.5 - 1.0).astype(np.float32)
            out.append(img[None])
        return self._np.concatenate(out, axis=0)

    def _encode_continuous_vision(self, images) -> np.ndarray:
        """Return z_e (pre-quant VQGAN activations), shape (N, H, W, embed_dim)."""
        import jax as _jax  # noqa: PLC0415

        vision = self._process_frame(images)
        all_feats = []
        for i in range(0, len(vision), 1):
            v = vision[i:i + 1]
            z_e = _jax.device_get(self.vqgan.encode_pre_quant(v))
            all_feats.append(z_e)
        return self._np.concatenate(all_feats, axis=0)


class _VQGANOnlyModel:
    """Thin wrapper so that ``extract_pre_vq``/``extract_post_vq`` work unchanged.

    Those helpers access ``model.model`` (expecting a DeltaSampler).  This class
    exposes a compatible ``.model`` attribute pointing at ``_VQGANOnlySampler``.
    """

    def __init__(self, sampler: _VQGANOnlySampler) -> None:
        self.model = sampler


def build_vqgan_only_inference(ckpt_dir: Path) -> _VQGANOnlyModel:
    """Load ONLY the VQGAN encoder from *ckpt_dir* — no LLaMA-2.

    Use this for ``pre_vq`` and ``post_vq`` embed modes.  The returned object
    is compatible with ``extract_pre_vq()`` and ``extract_post_vq()``.

    Memory footprint: ~300 MB (VQGAN only) vs ~14 GB for the full
    ``LAPAInference`` with LLaMA-2 7B.

    Args:
        ckpt_dir: Path to the LAPA checkpoint directory (must contain ``vqgan/``).

    Returns:
        A ``_VQGANOnlyModel`` with ``.model`` = ``_VQGANOnlySampler``.
    """
    from ..utils.runtime_checks import require_lapa_runtime  # noqa: PLC0415

    _ensure_lapa_on_syspath()
    require_lapa_runtime()

    ckpt_dir = Path(ckpt_dir)
    vqgan_checkpoint = str(ckpt_dir / "vqgan")
    if not (ckpt_dir / "vqgan").exists():
        raise FileNotFoundError(
            f"VQGAN checkpoint not found at {vqgan_checkpoint}"
        )

    import jax as _jax_init  # noqa: PLC0415
    from tux import JaxDistributedConfig, set_random_seed  # noqa: PLC0415

    jax_config = JaxDistributedConfig.get_default_config()
    JaxDistributedConfig.initialize(jax_config)
    set_random_seed(1234)

    sampler = _VQGANOnlySampler(vqgan_checkpoint)
    return _VQGANOnlyModel(sampler)


def build_lapa_inference(ckpt_dir: Path) -> object:
    """Initialise a ``LAPAInference`` object from a checkpoint directory.

    The checkpoint directory must contain:
      ``tokenizer.model`` — SentencePiece vocabulary file
      ``vqgan/``          — VQGAN checkpoint directory
      ``params/``         — LLaMA parameter checkpoint directory

    This matches the layout produced by the LAPA README download commands::

        wget .../tokenizer.model
        wget .../vqgan
        wget .../params

    Args:
        ckpt_dir: Path to the directory containing the three checkpoint components.

    Returns:
        A configured ``LAPAInference`` instance ready to call ``.inference()``.

    Raises:
        NotImplementedError: If the ``latent_pretraining`` package is not importable.
        FileNotFoundError:   If ``ckpt_dir`` does not exist.
    """
    from ..utils.runtime_checks import (
        require_lapa_runtime,
        validate_lapa_checkpoint_dir,
    )

    # --- 1. Validate checkpoint directory (fast, no imports) ---
    ckpt_validation = validate_lapa_checkpoint_dir(ckpt_dir)
    if not ckpt_validation.is_valid:
        raise FileNotFoundError(
            f"LAPA checkpoint validation failed:\n{ckpt_validation.message}"
        )

    # --- 2. Add vendored submodule to sys.path, then validate runtime ---
    _ensure_lapa_on_syspath()
    require_lapa_runtime()

    try:
        from latent_pretraining.inference import LAPAInference
        from latent_pretraining.delta_llama import VideoLLaMAConfig
        from tux import JaxDistributedConfig, set_random_seed
    except ImportError as exc:
        # require_lapa_runtime() already checks top-level importability; this
        # catches the case where latent_pretraining is importable but a sub-module
        # or dependency (e.g. tux) is missing.
        raise NotImplementedError(
            f"LAPA runtime import failed: {exc}\n"
            "The top-level 'latent_pretraining' package is importable, but a "
            "required dependency is missing.\n"
            "Install all LAPA runtime dependencies with:\n"
            "  uv sync --extra lapa-runtime\n"
            "Or for bare pip environments:\n"
            "  pip install -r requirements-lapa.txt"
        ) from exc

    ckpt_dir = Path(ckpt_dir)
    vqgan_checkpoint = str(ckpt_dir / "vqgan")
    vocab_file = str(ckpt_dir / "tokenizer.model")
    load_checkpoint = f"params::{ckpt_dir / 'params'}"

    jax_config = JaxDistributedConfig.get_default_config()
    JaxDistributedConfig.initialize(jax_config)
    set_random_seed(1234)

    # Build a mesh_dim string whose product equals the number of JAX devices.
    # LAPA uses axes (dp, fsdp, tp, sp); for inference we shard only over dp.
    # JAX must be imported AFTER any CUDA_VISIBLE_DEVICES manipulation (done
    # externally before launching this process) so that device_count() reflects
    # the intended GPU count — which must be a power of 2 (required by LAPA's
    # ring-attention batch sharding: dp | 512).
    import jax as _jax_mesh
    n_devices = _jax_mesh.device_count()
    mesh_dim = f"{n_devices},1,1,1"

    tokenizer_cfg = VideoLLaMAConfig.get_tokenizer_config()
    tokenizer_cfg.vocab_file = vocab_file
    llama_cfg = VideoLLaMAConfig.get_default_config()

    return LAPAInference(
        image_size=256,
        tokens_per_delta=TOKENS_PER_DELTA,
        vqgan_checkpoint=vqgan_checkpoint,
        vocab_file=vocab_file,
        multi_image=1,
        jax_distributed=jax_config,
        seed=1234,
        mesh_dim=mesh_dim,
        dtype="bfloat16",
        load_llama_config="7b",
        update_llama_config=_UPDATE_LLAMA_CONFIG,
        load_checkpoint=load_checkpoint,
        tokenizer=tokenizer_cfg,
        llama=llama_cfg,
    )


# ---------------------------------------------------------------------------
# Post-load inference helpers
# ---------------------------------------------------------------------------


def extract_pre_vq(model: object, image_uint8: np.ndarray) -> np.ndarray:
    """VQGAN pre-quantization latent (z_e) — the LAPA equivalent of ``pre_vq``.

    z_e is the continuous encoder output AFTER the 1×1 ``quant_conv``
    projection but BEFORE the ``VectorQuantizer`` codebook lookup.  This is
    the standard VQ-VAE definition of "pre-VQ" and is the actual input that
    the codebook nearest-neighbour assignment compares against.

    For the LAPA-7B-openx checkpoint (``quantized_embed_dim=64``), the spatial
    activation has shape ``(B, 16, 16, 64)``.  We mean-pool the spatial axes
    to a single ``(64,)`` vector — mirroring the LAQ pre_vq convention.

    Args:
        model:       A loaded ``LAPAInference`` instance.
        image_uint8: (H, W, 3) uint8 image array.

    Returns:
        ``(VQGAN_EMBED_DIM,)`` = ``(64,)`` float32 array.
    """
    from PIL import Image as PILImage  # noqa: PLC0415

    sampler = model.model  # DeltaSampler
    z_e = sampler._encode_continuous_vision([PILImage.fromarray(image_uint8)])
    # z_e: (1, 16, 16, 64) — the actual VQ codebook input.
    feat = z_e[0].mean(axis=(0, 1))  # (64,)
    return np.array(feat, dtype=np.float32)


def extract_post_vq_emb(model: object, image_uint8: np.ndarray) -> np.ndarray:
    """VQGAN post-quantization codebook embedding (z_q), mean-pooled.

    NOTE: this is NOT the analysis-level ``post_vq`` representation — see
    ``extract_post_vq`` below for the compact 4-index discrete representation
    aligned with the depth-side ``z_depth_indices``.  This helper is retained
    under a clearer name because the legacy framework path
    (``LapaRgbExtractor`` with ``embed_mode=POST_VQ``) and the existing CALVIN
    / LIBERO-100 results in the appendix were produced with mean-pooled z_q.

    Calls ``vqgan.encode()`` which performs:
        z_e = quant_conv(encoder(x))                              # pre-VQ
        indices = argmin_n( ||z_e - codebook[n]||² )              # NN assignment
        z_q = codebook[indices]                                   # codebook lookup
        z_q = z_e + stop_gradient(z_q - z_e)                      # straight-through

    The straight-through estimator preserves training gradients through z_e
    while keeping the **forward value of z_q exactly equal to the selected
    codebook embedding** (``z + (z_q - z) = z_q`` numerically).  We return
    z_q mean-pooled over the 16×16 spatial grid to a single ``(64,)`` vector.

    For the LAPA-7B-openx checkpoint (``num_embeddings=8192``,
    ``quantized_embed_dim=64``), z_q has shape ``(B, 16, 16, 64)``.

    Args:
        model:       A loaded ``LAPAInference`` instance.
        image_uint8: (H, W, 3) uint8 image array.

    Returns:
        ``(VQGAN_EMBED_DIM,)`` = ``(64,)`` float32 array — the mean-pooled
        post-VQ codebook embedding (z_q), NOT integer indices and NOT LLM
        action token predictions.
    """
    import jax  # noqa: PLC0415
    from PIL import Image as PILImage  # noqa: PLC0415

    sampler = model.model  # DeltaSampler
    images = [PILImage.fromarray(image_uint8)]
    vision = sampler._process_frame(images)  # (1, 256, 256, 3) float32 in [-1, 1]
    z_q, _indices = sampler.vqgan.encode(vision)  # ((1,16,16,64), (1,16,16))
    z_q = jax.device_get(z_q)
    feat = z_q[0].mean(axis=(0, 1))  # (64,)
    return np.array(feat, dtype=np.float32)


def _reduce_codes_to_4tokens(codes_hw: np.ndarray) -> np.ndarray:
    """Deterministically reduce a ``(H, W)`` int code map to ``(4,)`` indices.

    The 16×16 grid is partitioned into four 8×8 spatial quadrants in row-major
    order ::

        +----+----+
        | TL | TR |
        +----+----+
        | BL | BR |
        +----+----+

    For each quadrant we return the **mode** (most-frequent code).  When
    multiple codes are tied for the mode, ``np.bincount(...).argmax()`` returns
    the smallest tied index, which is a fully deterministic, reproducible rule.

    Rationale: each quadrant covers a coherent region of the 256×256 input
    (~128×128 px), so the dominant code summarises that region's appearance.
    This is an analysis-level approximation — LAPA has no native 4-token
    VQGAN tokenisation — and is documented as such in the audit notes for
    ``extract_post_vq``.

    Args:
        codes_hw: ``(H, W)`` integer array; ``H`` and ``W`` must each be
                  divisible by 2 (16×16 is the canonical case).

    Returns:
        ``(4,)`` int32 array of codebook indices, one per quadrant in
        ``[TL, TR, BL, BR]`` order.
    """
    H, W = codes_hw.shape
    if H % 2 != 0 or W % 2 != 0:
        raise ValueError(f"code map dims must be divisible by 2; got {(H, W)}")
    h2, w2 = H // 2, W // 2
    out = np.empty(POST_VQ_NUM_TOKENS, dtype=np.int32)
    for q, (r0, c0) in enumerate(((0, 0), (0, w2), (h2, 0), (h2, w2))):
        block = codes_hw[r0:r0 + h2, c0:c0 + w2].ravel().astype(np.int64)
        # bincount + argmax: smallest tied index wins (deterministic).
        out[q] = int(np.bincount(block).argmax())
    return out


def extract_post_vq(model: object, image_uint8: np.ndarray) -> np.ndarray:
    """VQGAN post-quantization compact token representation — 4 codebook indices.

    Analysis-level definition
    -------------------------
    For our probing analysis, ``post_vq`` means the **compact discrete
    post-quantisation token representation**, mirroring the depth-side
    ``z_depth_indices`` of shape ``(N, 4)`` (LAQ NSVQ output, vocab 0..7).
    Concretely, this returns 4 integer codebook indices per frame, taken from
    the LAPA VQGAN codebook (vocab 0..8191).

    Why 4 indices and not 256?
    --------------------------
    LAPA's VQGAN natively produces a 16×16 = 256-token code map per frame.
    There is no native 4-token VQGAN tokenisation in the LAPA codebase; the
    only existing 4-token path is the LLM-side ``TOKENS_PER_DELTA = 4`` action
    sequence, which is downstream of the VQGAN and requires a full LLaMA-2
    forward pass.  For analysis parity with ``z_depth_indices`` we therefore
    apply a **deterministic 2×2 quadrant-mode reduction** (see
    ``_reduce_codes_to_4tokens``) to the 16×16 code map.  This is documented
    explicitly here and is a reproducible analysis-level approximation, not a
    native LAPA 4-token path.

    For mean-pooled z_q (the legacy continuous representation), see
    ``extract_post_vq_emb``.

    Args:
        model:       A loaded ``LAPAInference`` instance.
        image_uint8: (H, W, 3) uint8 image array.

    Returns:
        ``(POST_VQ_NUM_TOKENS,)`` = ``(4,)`` int32 array of codebook indices,
        each in ``[0, VQGAN_VOCAB_SIZE)``.  This is *not* an embedding vector.
    """
    import jax  # noqa: PLC0415
    from PIL import Image as PILImage  # noqa: PLC0415

    sampler = model.model  # DeltaSampler
    images = [PILImage.fromarray(image_uint8)]
    vision = sampler._process_frame(images)  # (1, 256, 256, 3) float32 in [-1, 1]
    _z_q, indices = sampler.vqgan.encode(vision)  # ((1,16,16,64), (1,16,16))
    indices = jax.device_get(indices)
    return _reduce_codes_to_4tokens(indices[0].astype(np.int64))


def extract_encoder_output(model: object, image_uint8: np.ndarray) -> np.ndarray:
    """Diagnostic helper: returns the encoder output BEFORE ``quant_conv``.

    This is NOT the canonical LAPA pre_vq (which is z_e, after quant_conv).
    Provided for diagnostics only — e.g. inspecting what the 1×1 quant_conv
    projection contributes.  Shape: ``(VQGAN_ENCODER_DIM,)`` = ``(64,)`` for
    the default checkpoint (``z_channels=64``).
    """
    from PIL import Image as PILImage  # noqa: PLC0415

    sampler = model.model  # DeltaSampler
    h = sampler._encode_encoder_output([PILImage.fromarray(image_uint8)])
    feat = h[0].mean(axis=(0, 1))
    return np.array(feat, dtype=np.float32)


# ---------------------------------------------------------------------------
# pre_mlp / mlp_last hidden-state extractors
# ---------------------------------------------------------------------------

# Hidden dim of the LAPA-7B transformer trunk; matches FlaxVideoLLaMAModule.hidden_size.
LAPA_HIDDEN_DIM: int = 4096


def _extract_hidden_states(model: object, image_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run a single forward over [prefix | image-tokens | <delta>] and return
    (pre_mlp, mlp_last) at the final input position (the ``<delta>`` slot).

    Returns:
        Two ``(LAPA_HIDDEN_DIM,)`` float32 arrays.
    """
    from PIL import Image as PILImage

    sampler = model.model  # DeltaSampler with extract_features() method
    prompts = [{"image": [PILImage.fromarray(image_uint8)], "question": ""}]
    pre_ln, post_ln = sampler.extract_features(prompts)
    return (
        np.asarray(pre_ln[0], dtype=np.float32),
        np.asarray(post_ln[0], dtype=np.float32),
    )


def extract_pre_mlp(model: object, image_uint8: np.ndarray) -> np.ndarray:
    """Hidden state BEFORE the final RMSNorm + delta_head MLP, at <delta> slot.

    Returns:
        ``(LAPA_HIDDEN_DIM,)`` float32 array.
    """
    pre_ln, _ = _extract_hidden_states(model, image_uint8)
    return pre_ln


def extract_mlp_last(model: object, image_uint8: np.ndarray) -> np.ndarray:
    """Hidden state AFTER the final RMSNorm, immediately before delta_head, at <delta> slot.

    This is the last hidden representation of the MLP action head before its
    projection to the 8-way delta vocabulary.

    Returns:
        ``(LAPA_HIDDEN_DIM,)`` float32 array.
    """
    _, post_ln = _extract_hidden_states(model, image_uint8)
    return post_ln


# ---------------------------------------------------------------------------
# Sequence-mode aggregation
# ---------------------------------------------------------------------------


def apply_seq_mode(features: np.ndarray, seq_mode: SeqMode) -> np.ndarray:
    """Aggregate a token sequence according to seq_mode.

    Args:
        features: 1-D float32 token array.
        seq_mode: ``PER_STEP`` (no-op), ``MEAN``, or ``LAST``.

    Returns:
        Aggregated float32 array: same shape for PER_STEP, ``(1,)`` for others.
    """
    from lapa_geom.config import SeqMode as SM

    if seq_mode == SM.MEAN:
        return np.array([float(features.mean())], dtype=np.float32)
    if seq_mode == SM.LAST:
        return np.array([float(features[-1])], dtype=np.float32)
    return features  # PER_STEP


# ---------------------------------------------------------------------------
# Depth → pseudo-RGB conversion
# ---------------------------------------------------------------------------


def depth_encoding_to_uint8_rgb(encoded: np.ndarray) -> np.ndarray:
    """Convert a ``(C, H, W)`` depth encoding to a ``(H, W, 3)`` uint8 image.

    Each of the first three channels is independently normalised to [0, 255].
    If ``C < 3`` (d_concat has C=2), the remaining channels are zero-padded.
    If ``C > 3`` (d_normal has C=6), only the first three channels are used;
    this corresponds to the surface-normal vectors for frame ``t``.

    Args:
        encoded: ``(C, H, W)`` float32 depth encoding from ``apply_depth_encoding``.

    Returns:
        ``(H, W, 3)`` uint8 image suitable as input to LAPA's VQGAN.
    """
    C = encoded.shape[0]
    if C >= 3:
        channels = encoded[:3].copy()  # (3, H, W)
    else:
        pad = np.zeros((3 - C,) + encoded.shape[1:], dtype=np.float32)
        channels = np.concatenate([encoded, pad], axis=0)

    for i in range(3):
        c = channels[i]
        vmin = float(np.nanmin(c))
        vmax = float(np.nanmax(c))
        if vmax > vmin:
            channels[i] = (c - vmin) / (vmax - vmin) * 255.0
        else:
            channels[i] = 0.0

    return channels.transpose(1, 2, 0).astype(np.uint8)  # (H, W, 3)
