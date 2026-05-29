"""Synthetic depth generation for RGB-only datasets (e.g. LIBERO).

Public API:
    DepthGenerator             — abstract base class with `.generate(rgb_uint8) -> np.ndarray`.
    DepthAnythingV2Generator   — HuggingFace Depth Anything V2 implementation.
    generate_depth_for_dataset — walk a dataset adapter and write per-frame .npy files.

See ``src/lapa_geom/data/libero_adapter.py`` for the on-disk layout this
module produces:
    <output_root>/<task_name>/<demo_name>/<frame_idx:06d>.npy
plus per-demo ``meta.json`` describing the model and normalisation.
"""

from .base import DepthGenerator, DepthGenMeta
from .pipeline import generate_depth_for_dataset

__all__ = [
    "DepthGenerator",
    "DepthGenMeta",
    "generate_depth_for_dataset",
]
