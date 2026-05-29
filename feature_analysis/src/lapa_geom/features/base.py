"""Abstract base class for all LAPA feature extractors.

All extractors share the same interface:
  1. Construct with a FeatureConfig.
  2. Call load() to materialise the model weights.
  3. Call extract(sample) to obtain a FeatureVector.

This contract ensures that the pipeline can swap rgb / depth / fused extractors
without modifying any code outside the features subpackage.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..data.sample import FramePairSample
from ..config import FeatureConfig


class FeatureVector:
    """Container for features extracted from a single FramePairSample.

    Attributes:
        features:     Raw numpy array.  Shape depends on seq_mode:
                        per_step -> (feature_dim,)
                        mean     -> (feature_dim,)
                        last     -> (feature_dim,)
        embed_mode:   String tag for the embedding stage (``'pre_vq'`` or ``'post_vq'``).
        seq_mode:     String tag for the aggregation strategy.
        sample_id:    Copied from the source FramePairSample for traceability.
        dataset_name: Dataset the sample came from (e.g. ``'calvin'``).
        model_type:   Extractor identifier (e.g. ``'lapa_rgb'``).
        metadata:     Arbitrary extra info (fusion tags, checksum, etc.).
    """

    def __init__(
        self,
        features: np.ndarray,
        embed_mode: str,
        seq_mode: str,
        sample_id: str,
        dataset_name: str = "",
        model_type: str = "",
        metadata: dict | None = None,
    ) -> None:
        self.features = features
        self.embed_mode = embed_mode
        self.seq_mode = seq_mode
        self.sample_id = sample_id
        self.dataset_name = dataset_name
        self.model_type = model_type
        self.metadata: dict = metadata if metadata is not None else {}

    @property
    def feature_dim(self) -> int:
        """Number of features in the last axis of ``self.features``."""
        return int(self.features.shape[-1])

    def __repr__(self) -> str:
        return (
            f"FeatureVector(shape={self.features.shape}, "
            f"embed_mode={self.embed_mode!r}, seq_mode={self.seq_mode!r}, "
            f"sample_id={self.sample_id!r}, model_type={self.model_type!r})"
        )


class BaseFeatureExtractor(ABC):
    """Abstract base for all LAPA feature extractors.

    Subclasses must implement:
        load()        – materialise model weights from config.checkpoint_path.
        extract()     – map a FramePairSample to a FeatureVector.
        feature_dim   – output dimensionality (available after load()).
        model_type    – string identifier matching the config model_type field.
    """

    def __init__(self, config: FeatureConfig) -> None:
        """Store configuration; do NOT load model weights here.

        Args:
            config: Feature extraction configuration.
        """
        self.config = config

    @abstractmethod
    def load(self) -> None:
        """Load model weights / initialise the extractor.

        Must be called before ``extract()``.

        Raises:
            NotImplementedError: Until implemented in the concrete subclass.
        """
        ...

    @abstractmethod
    def extract(self, sample: FramePairSample) -> FeatureVector:
        """Extract a feature vector from a frame-pair sample.

        Args:
            sample: A normalised FramePairSample.

        Returns:
            A FeatureVector whose embed_mode and seq_mode match ``self.config``.

        Raises:
            RuntimeError: If ``load()`` has not been called.
            NotImplementedError: Until implemented in the concrete subclass.
        """
        ...

    @property
    def is_loaded(self) -> bool:
        """``True`` if model weights have been successfully loaded.

        Checks for a non-None ``_model`` attribute set by ``load()``.
        """
        return getattr(self, "_model", None) is not None

    @property
    @abstractmethod
    def feature_dim(self) -> int:
        """Output feature dimensionality.  Available only after ``load()``."""
        ...

    @property
    @abstractmethod
    def model_type(self) -> str:
        """Canonical string identifier for this extractor, e.g. ``'lapa_rgb'``."""
        ...
