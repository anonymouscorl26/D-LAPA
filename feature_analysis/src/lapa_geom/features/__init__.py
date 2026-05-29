"""Public surface for the features subpackage."""

from .base import BaseFeatureExtractor, FeatureVector
from .depth_preprocessing import apply_depth_encoding, ENCODING_N_CHANNELS
from .lapa_rgb_extractor import LapaRgbExtractor
from .lapa_depth_extractor import LapaDepthExtractor
from .fusion import FusedFeatureExtractor, concat_features
from .modality_ablation import (
    ModalityAblationRunner,
    AblationLoadOutcome,
    AblationExtractionStats,
)

__all__ = [
    "BaseFeatureExtractor",
    "FeatureVector",
    "apply_depth_encoding",
    "ENCODING_N_CHANNELS",
    "LapaRgbExtractor",
    "LapaDepthExtractor",
    "FusedFeatureExtractor",
    "concat_features",
    "ModalityAblationRunner",
    "AblationLoadOutcome",
    "AblationExtractionStats",
]
