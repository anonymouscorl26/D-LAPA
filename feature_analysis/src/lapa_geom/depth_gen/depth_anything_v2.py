"""Depth Anything V2 backend (HuggingFace ``transformers`` pipeline)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .base import DepthGenerator, DepthGenMeta

_DEFAULT_MODEL_ID = "depth-anything/Depth-Anything-V2-Large-hf"


class DepthAnythingV2Generator(DepthGenerator):
    """Monocular depth estimator using Depth Anything V2.

    The first call to :meth:`generate` lazily loads the HuggingFace
    ``depth-estimation`` pipeline; subsequent calls reuse the loaded model.

    Args:
        model_id:    HuggingFace model identifier.  Defaults to
                     ``'depth-anything/Depth-Anything-V2-Small-hf'`` for a
                     reasonable speed/quality trade-off.
        device:      ``'cuda'``, ``'cuda:0'``, ``'cpu'``, or ``None`` to auto-detect.
        revision:    Optional git revision to pin.

    Output normalisation: the model returns a "predicted_depth" raw tensor
    that is closer to *inverse* (closeness) than metric depth.  We normalise
    each frame by min-max scaling to ``[0, 1]`` so that values are bounded
    and comparable across frames in a relative sense.
    """

    def __init__(
        self,
        model_id: str = _DEFAULT_MODEL_ID,
        device: Optional[str] = None,
        revision: str = "main",
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self._device = device
        self._pipe: Any = None  # transformers Pipeline, loaded lazily

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._pipe is not None:
            return
        try:
            import torch  # noqa: PLC0415
            from transformers import pipeline  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "Depth Anything V2 requires `transformers` and `torch`. "
                "Install them with `pip install transformers torch`."
            ) from exc

        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

        self._pipe = pipeline(
            task="depth-estimation",
            model=self.model_id,
            revision=self.revision,
            device=self._device,
            batch_size=8,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, rgb_uint8: np.ndarray) -> np.ndarray:
        if rgb_uint8.dtype != np.uint8 or rgb_uint8.ndim != 3 or rgb_uint8.shape[-1] != 3:
            raise ValueError(
                f"DepthAnythingV2Generator expects (H,W,3) uint8 RGB, got "
                f"shape={rgb_uint8.shape} dtype={rgb_uint8.dtype}."
            )
        self._ensure_loaded()

        from PIL import Image  # noqa: PLC0415

        img = Image.fromarray(rgb_uint8)
        out = self._pipe(img)
        # transformers returns {'depth': PIL.Image, 'predicted_depth': torch.Tensor}.
        pred = out.get("predicted_depth")
        if pred is None:
            depth = np.asarray(out["depth"], dtype=np.float32)
        else:
            arr = pred.detach().cpu().numpy().astype(np.float32, copy=False)
            # Squeeze leading batch / channel dims if any.
            while arr.ndim > 2:
                arr = arr.squeeze(0)
            depth = arr

        # Resize to source resolution if shapes differ.
        h, w = rgb_uint8.shape[:2]
        if depth.shape != (h, w):
            from PIL import Image as _PILImage  # noqa: PLC0415

            depth_pil = _PILImage.fromarray(depth)
            depth_pil = depth_pil.resize((w, h), _PILImage.BILINEAR)
            depth = np.asarray(depth_pil, dtype=np.float32)

        # Per-frame min-max normalisation -> [0, 1].
        d_min = float(depth.min())
        d_max = float(depth.max())
        if d_max - d_min < 1e-12:
            return np.zeros_like(depth, dtype=np.float32)
        return ((depth - d_min) / (d_max - d_min)).astype(np.float32, copy=False)

    def generate_batch(self, rgb_uint8_list: list[np.ndarray]) -> list[np.ndarray]:
        """Generate depth for a batch of uint8 RGB arrays in one forward pass."""
        if not rgb_uint8_list:
            return []
        self._ensure_loaded()
        from PIL import Image  # noqa: PLC0415

        pil_images = [Image.fromarray(rgb) for rgb in rgb_uint8_list]
        results = self._pipe(pil_images)
        depths: list[np.ndarray] = []
        for out, rgb in zip(results, rgb_uint8_list):
            pred = out.get("predicted_depth")
            if pred is None:
                arr = np.asarray(out["depth"], dtype=np.float32)
            else:
                arr = pred.detach().cpu().numpy().astype(np.float32, copy=False)
                while arr.ndim > 2:
                    arr = arr.squeeze(0)
            h, w = rgb.shape[:2]
            if arr.shape != (h, w):
                from PIL import Image as _PILImage  # noqa: PLC0415
                depth_pil = _PILImage.fromarray(arr)
                depth_pil = depth_pil.resize((w, h), _PILImage.BILINEAR)
                arr = np.asarray(depth_pil, dtype=np.float32)
            d_min, d_max = float(arr.min()), float(arr.max())
            if d_max - d_min < 1e-12:
                arr = np.zeros_like(arr, dtype=np.float32)
            else:
                arr = ((arr - d_min) / (d_max - d_min)).astype(np.float32, copy=False)
            depths.append(arr)
        return depths

    @property
    def meta(self) -> DepthGenMeta:
        return DepthGenMeta(
            backend="depth_anything_v2",
            model_id=self.model_id,
            model_revision=self.revision,
            dtype="float32",
            normalization="relative_inverse_depth_minmax_0_1",
            extra={"device": self._device or "auto"},
        )
