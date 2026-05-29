"""LAQ-specific inference helpers for LapaDepthExtractor.

``LatentActionQuantization`` (LAQ) is a VQ-based depth video model trained on
SomethingV2 depth images.  Its checkpoint is a plain PyTorch ``.pt`` file,
loaded via ``laq.load(path)`` — completely different from the LAPA-7B directory
layout used by the RGB extractor.

Architecture:
  - Spatial + temporal transformer encoder (dim=1024, patch_size=32)
  - NSVQ vector quantizer: code_seq_len=4, codebook_size=8, quant_dim=32
  - Input: ``[B, 3, 2, H, W]`` float32 (two depth frames, repeated to 3ch)

post_vq output:  4 × 32 = 128-dim float32 vector — the concatenated NSVQ codebook
                 embedding vectors selected by nearest-neighbour assignment
                 (``model.vq.codebooks[indices]`` → ``(4, 32)`` → flattened).
pre_vq  output:  1024-dim continuous vector (mean-pooled temporal encoder
                 output ``last_tokens`` before NSVQ quantization).

Depth normalisation
-------------------
The LAQ model was trained on uint16 PNG depth images (value range /65535).
CALVIN depth is float32 in metric metres (~3–6 m range).  To bridge the
domain gap, we apply per-frame min-max normalisation to [0, 1] before
passing depth to the model.  NaN/Inf values are zeroed first.
This is a deliberate design choice: per-frame normalisation is the simplest
operation that puts metric depth into the expected [0, 1] input range.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LAQ_TOKENS_PER_DELTA: int = 4
"""Number of discrete action tokens (``code_seq_len``) produced by the LAQ codebook."""

LAQ_ENCODER_DIM: int = 1024
"""Dimensionality of the temporal encoder output used as the pre-VQ feature."""

LAQ_POST_VQ_DIM: int = 4 * 32  # LAQ_TOKENS_PER_DELTA * _LAQ_QUANT_DIM
"""Dimensionality of the post-VQ feature: 4 selected codebook vectors of dim 32, flattened."""

LAQ_POST_VQ_CODES_DIM: int = LAQ_TOKENS_PER_DELTA  # 4
"""Number of raw discrete code indices returned by extract_laq_post_vq_codes()."""

_LAQ_IMAGE_SIZE: int = 256
_LAQ_CODEBOOK_SIZE: int = 8
_LAQ_CODE_SEQ_LEN: int = 4
_LAQ_LAYER: int = 8
_LAQ_QUANT_DIM: int = 32


# ---------------------------------------------------------------------------
# sys.path helper
# ---------------------------------------------------------------------------


def _ensure_laq_on_syspath() -> None:
    """Add the LAQ source directory to ``sys.path`` if not already present.

    Looks for a ``vendor/lapa/laq/`` directory relative to this file (for
    submodule layouts), then falls back to the known absolute path on the
    development machine.  Idempotent.
    """
    here = Path(__file__).resolve()
    for _ in range(8):
        candidate = here.parent / "vendor" / "lapa" / "laq"
        if candidate.is_dir() and (candidate / "laq_model").is_dir():
            _insert_path(str(candidate))
            return
        here = here.parent

    # Fallback: known development path.
    known = Path("/home/linhkastner/lapa/LAPA/laq")
    if known.is_dir() and (known / "laq_model").is_dir():
        _insert_path(str(known))


def _insert_path(path_str: str) -> None:
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


# ---------------------------------------------------------------------------
# Checkpoint resolution
# ---------------------------------------------------------------------------


def resolve_laq_checkpoint(depth_checkpoint_path: Optional[Path]) -> Path:
    """Resolve the LAQ ``.pt`` checkpoint path.

    Resolution order:
    1. ``None``       → :class:`FileNotFoundError` with a helpful message.
    2. A ``.pt`` file → used directly; must exist.
    3. A directory    → search for ``vae.*.pt`` files; pick the last by name.
    4. Missing path   → :class:`FileNotFoundError`.

    Args:
        depth_checkpoint_path: Raw value from ``FeatureConfig.depth_checkpoint_path``.

    Returns:
        Resolved :class:`pathlib.Path` to the ``.pt`` file.

    Raises:
        FileNotFoundError: If no valid checkpoint can be located.
    """
    if depth_checkpoint_path is None:
        raise FileNotFoundError(
            "No depth checkpoint configured for the LAQ model.\n"
            "Pass --depth-checkpoint /path/to/vae.25000.pt on the CLI, "
            "or set FeatureConfig.depth_checkpoint_path."
        )

    p = Path(depth_checkpoint_path)

    if p.is_file():
        return p

    if p.is_dir():
        candidates = list(p.glob("vae.*.pt"))
        if not candidates:
            raise FileNotFoundError(
                f"No vae.*.pt checkpoint found in directory: {p}\n"
                "Expected a file such as vae.25000.pt inside that directory."
            )

        def _step(path: Path) -> int:
            # Extract the numeric step from 'vae.<step>.pt'; fall back to 0.
            stem = path.stem  # e.g. "vae.25000"
            parts = stem.split(".")
            try:
                return int(parts[-1])
            except (ValueError, IndexError):
                return 0

        # Pick the checkpoint with the highest step count.
        return max(candidates, key=_step)

    raise FileNotFoundError(
        f"Depth checkpoint path does not exist: {p}\n"
        "Pass --depth-checkpoint /path/to/vae.25000.pt to specify the LAQ checkpoint."
    )


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


def build_laq_inference(ckpt_path: Path) -> object:
    """Load a ``LatentActionQuantization`` model from a ``.pt`` checkpoint file.

    Args:
        ckpt_path: Path to the ``.pt`` checkpoint (e.g. ``vae.25000.pt``).

    Returns:
        Loaded ``LatentActionQuantization`` in eval mode on CUDA.

    Raises:
        FileNotFoundError: If ``ckpt_path`` does not exist.
        ImportError:       If ``laq_model`` cannot be imported.
        RuntimeError:      If CUDA is not available.
    """
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"LAQ checkpoint not found: {ckpt_path}\n"
            "Set --depth-checkpoint to the path of your vae.*.pt file."
        )

    _ensure_laq_on_syspath()

    try:
        from laq_model import LatentActionQuantization  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            f"Cannot import laq_model: {exc}\n"
            "Ensure the laq/ directory is on sys.path.  "
            "Run with the lapa conda environment active, or set --laq-src-dir."
        ) from exc

    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for the LAQ depth model but no GPU was detected.  "
            "Run on a machine with an NVIDIA GPU."
        )

    laq = LatentActionQuantization(
        dim=LAQ_ENCODER_DIM,
        quant_dim=_LAQ_QUANT_DIM,
        codebook_size=_LAQ_CODEBOOK_SIZE,
        image_size=_LAQ_IMAGE_SIZE,
        patch_size=32,
        spatial_depth=_LAQ_LAYER,
        temporal_depth=_LAQ_LAYER,
        dim_head=64,
        heads=16,
        code_seq_len=_LAQ_CODE_SEQ_LEN,
    ).cuda()

    laq.load(str(ckpt_path))
    laq.eval()
    return laq


# ---------------------------------------------------------------------------
# Depth preprocessing
# ---------------------------------------------------------------------------


def _preprocess_single_depth(depth: np.ndarray) -> "torch.Tensor":
    """Normalise one ``(H, W)`` float32 depth map to a LAQ-compatible tensor.

    Mirrors the training transform from ``laq_model/data.py`` exactly:
      1. NaN/Inf → 0.0
      2. Per-frame min-max normalisation to [0, 1]
      3. Convert to uint8 [0, 255] and wrap in a greyscale PIL Image
      4. ``img.convert('RGB')`` → 3-channel PIL image (RGB = L repeated 3×)
      5. ``T.Resize(256)`` with PIL bilinear interpolation (matches training)
      6. ``T.ToTensor()`` → float32 in [0, 1], shape ``(3, 256, 256)``

    The training data were JPEG depth images stored as uint8 greyscale.
    We reconstruct that path so that the model sees the same numerical range
    and resize kernel it was trained on.

    Args:
        depth: ``(H, W)`` float32 depth map (metric, any value range).

    Returns:
        ``(3, 256, 256)`` float32 ``torch.Tensor`` on CPU with values in [0, 1].
    """
    from PIL import Image as PILImage  # noqa: PLC0415
    from torchvision import transforms as T  # noqa: PLC0415

    d = np.asarray(depth, dtype=np.float32).copy()
    d[~np.isfinite(d)] = 0.0

    dmin = float(d.min())
    dmax = float(d.max())
    if dmax > dmin:
        d = (d - dmin) / (dmax - dmin)
    else:
        d = np.zeros_like(d)

    # Convert to uint8 greyscale PIL image, then go through the same
    # convert/resize/toTensor pipeline used during LAQ training.
    d_uint8 = (d * 255.0).clip(0, 255).astype(np.uint8)
    pil_img = PILImage.fromarray(d_uint8, mode="L")  # greyscale

    transform = T.Compose([
        T.Lambda(lambda img: img.convert("RGB")),   # L → RGB (repeat channel)
        T.Resize((_LAQ_IMAGE_SIZE, _LAQ_IMAGE_SIZE)),  # PIL bilinear
        T.ToTensor(),                               # uint8 → float32 [0, 1]
    ])
    return transform(pil_img)  # (3, 256, 256)


def preprocess_depth_pair(
    depth_t: np.ndarray, depth_t1: np.ndarray
) -> "torch.Tensor":
    """Preprocess a depth frame pair into the LAQ input format.

    Each frame is normalised independently (per-frame min-max to [0, 1]).

    Args:
        depth_t:  ``(H, W)`` float32 depth at time t.
        depth_t1: ``(H, W)`` float32 depth at time t+1.

    Returns:
        ``(1, 3, 2, 256, 256)`` float32 ``torch.Tensor``
        (batch=1, C=3, T=2, H=256, W=256) ready to pass to the LAQ model.
    """
    import torch  # noqa: PLC0415

    d1 = _preprocess_single_depth(depth_t)    # (3, 256, 256)
    d2 = _preprocess_single_depth(depth_t1)   # (3, 256, 256)
    clip = torch.stack([d1, d2], dim=1)       # (3, 2, 256, 256)
    return clip.unsqueeze(0)                  # (1, 3, 2, 256, 256)


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------


def extract_laq_post_vq(
    model: object, depth_t: np.ndarray, depth_t1: np.ndarray
) -> np.ndarray:
    """Run LAQ inference and return the post-VQ codebook embedding vectors.

    Performs nearest-neighbour assignment in the NSVQ codebook (shape
    ``(codebook_size=8, quant_dim=32)``), then looks up the selected
    embedding vectors.  The result is the concatenation of the 4 selected
    32-dim vectors, flattened to a single 128-dim feature.

    Args:
        model:    Loaded ``LatentActionQuantization`` in eval mode on CUDA.
        depth_t:  ``(H, W)`` float32 depth at time t.
        depth_t1: ``(H, W)`` float32 depth at time t+1.

    Returns:
        ``(LAQ_POST_VQ_DIM,)`` = ``(128,)`` float32 array — the flattened
        ``(4, 32)`` NSVQ codebook embedding matrix selected by argmin distance
        (z_q, not integer indices).
    """
    import torch  # noqa: PLC0415

    clip = preprocess_depth_pair(depth_t, depth_t1).cuda()
    with torch.no_grad():
        indices = model(clip, return_only_codebook_ids=True)  # [1, 4] long
        # Retrieve the actual codebook embedding vectors (z_q).
        # model.vq.codebooks: (codebook_size=8, quant_dim=32)
        codebook = model.vq.codebooks                         # (8, 32)
        vecs = codebook[indices.squeeze(0).long()]            # (4, 32)
    return vecs.flatten().float().cpu().numpy()               # (128,)


def extract_laq_post_vq_codes(
    model: object, depth_t: np.ndarray, depth_t1: np.ndarray
) -> np.ndarray:
    """Run LAQ inference and return the raw NSVQ quantizer indices.

    Unlike :func:`extract_laq_post_vq`, this function returns the discrete
    index assigned to each of the 4 code slots rather than the looked-up
    codebook embedding vectors.  The indices are integer-valued in
    ``[0, codebook_size-1]`` (i.e. ``[0, 7]``), but are returned as float32
    so they can be stacked uniformly with other feature arrays and stored in
    the standard NPZ artifact (values 0–7 are exactly representable in
    float32 with zero error).

    One-hot expansion for probing is intentionally *not* performed here; it
    is applied at analysis time so that the stored artifact contains the
    minimal, interpretable raw representation.

    Args:
        model:    Loaded ``LatentActionQuantization`` in eval mode on CUDA.
        depth_t:  ``(H, W)`` float32 depth at time t.
        depth_t1: ``(H, W)`` float32 depth at time t+1.

    Returns:
        ``(LAQ_POST_VQ_CODES_DIM,)`` = ``(4,)`` float32 array of integer
        code indices, each in ``[0, _LAQ_CODEBOOK_SIZE-1]``.
    """
    import torch  # noqa: PLC0415

    clip = preprocess_depth_pair(depth_t, depth_t1).cuda()
    with torch.no_grad():
        indices = model(clip, return_only_codebook_ids=True)  # [1, 4] long
    return indices.squeeze(0).float().cpu().numpy()           # (4,) float32


def extract_laq_pre_vq(
    model: object, depth_t: np.ndarray, depth_t1: np.ndarray
) -> np.ndarray:
    """Extract the pre-VQ continuous encoder output (mean-pooled ``last_tokens``).

    ``last_tokens`` is the temporal encoder output for the second frame (t+1)
    conditioned on the first (t), before the NSVQ vector-quantization step.
    Spatial patch tokens ``(8×8)`` are mean-pooled to a single 1024-dim vector.

    This is the continuous analogue of the VQGAN visual token sequence in the
    RGB LAPA extractor: a rich representation just upstream of the discretization
    bottleneck.

    Args:
        model:    Loaded ``LatentActionQuantization`` in eval mode on CUDA.
        depth_t:  ``(H, W)`` float32 depth at time t.
        depth_t1: ``(H, W)`` float32 depth at time t+1.

    Returns:
        ``(LAQ_ENCODER_DIM,)`` = ``(1024,)`` float32 array.
    """
    import torch  # noqa: PLC0415

    clip = preprocess_depth_pair(depth_t, depth_t1).cuda()  # (1, 3, 2, 256, 256)
    with torch.no_grad():
        # Embed patches for both frames.
        first_frame = clip[:, :, :1]   # (1, 3, 1, 256, 256)
        rest_frames = clip[:, :, 1:]   # (1, 3, 1, 256, 256)
        first_frame_tokens = model.to_patch_emb_first_frame(first_frame)  # (1, 1, 8, 8, 1024)
        rest_frames_tokens = model.to_patch_emb_first_frame(rest_frames)  # (1, 1, 8, 8, 1024)
        tokens = torch.cat((first_frame_tokens, rest_frames_tokens), dim=1)  # (1, 2, 8, 8, 1024)

        # Encode through spatial + temporal transformers.
        _first_tokens, last_tokens = model.encode(tokens)
        # last_tokens: (1, 1, 8, 8, 1024) — t+1 encoding conditioned on t.
        # Mean-pool over temporal (dim 1) and spatial (dims 2, 3) → (1, 1024).
        feat = last_tokens.mean(dim=(1, 2, 3))

    return feat.squeeze(0).float().cpu().numpy()  # (1024,)
