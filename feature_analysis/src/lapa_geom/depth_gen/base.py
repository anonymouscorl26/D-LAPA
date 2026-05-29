"""Abstract base class for depth generators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class DepthGenMeta:
    """Metadata describing a depth generator (written to per-demo meta.json)."""

    backend: str
    """Short identifier, e.g. ``'depth_anything_v2'``."""

    model_id: str
    """Full HuggingFace model identifier, e.g. ``'depth-anything/Depth-Anything-V2-Small-hf'``."""

    model_revision: str = "main"
    """Resolved git revision / branch / commit (best-effort)."""

    dtype: str = "float32"
    """Stored numpy dtype for each ``.npy`` file."""

    normalization: str = "relative_inverse_depth_minmax_0_1"
    """Human-readable description of the value normalisation applied per frame."""

    extra: dict[str, Any] | None = None
    """Backend-specific extras (e.g. device, image size)."""

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "backend": self.backend,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "dtype": self.dtype,
            "normalization": self.normalization,
        }
        if self.extra:
            d["extra"] = self.extra
        return d


class DepthGenerator(ABC):
    """Abstract base class for monocular depth estimators.

    Implementations must be safe to call repeatedly on a single instance
    (i.e. the model is loaded once and reused for every call to
    :meth:`generate`).
    """

    @abstractmethod
    def generate(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """Return a single-channel relative depth map for *rgb_uint8*.

        Args:
            rgb_uint8: ``(H, W, 3)`` ``uint8`` RGB image.

        Returns:
            ``(H, W)`` ``float32`` array with values normalised to ``[0, 1]``.
            Treated as **relative** monocular depth (not metric).
        """

    @property
    @abstractmethod
    def meta(self) -> DepthGenMeta:
        """Return metadata describing this generator (for run manifests)."""
