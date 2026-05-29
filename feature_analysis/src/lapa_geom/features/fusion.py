"""Feature fusion across RGB and depth modality streams.

FusedFeatureExtractor is a thin composition wrapper that delegates to
concrete rgb / depth extractors and combines their outputs according to
the configured FusionMode.  It does NOT subclass BaseFeatureExtractor
because it owns multiple extractors rather than being one itself.

Supported fusion modes (via config.FusionMode):
  RGB_ONLY:   route through rgb_extractor only.
  DEPTH_ONLY: route through depth_extractor only.
  RGB_DEPTH:  concatenate rgb and depth FeatureVectors along the feature axis.
"""

from __future__ import annotations

import numpy as np

from .base import BaseFeatureExtractor, FeatureVector
from ..data.sample import FramePairSample
from ..config import FusionMode


def concat_features(fv_a: FeatureVector, fv_b: FeatureVector) -> FeatureVector:
    """Concatenate two FeatureVectors along the feature axis.

    Both vectors must share the same ``sample_id``.

    Args:
        fv_a: First feature vector (e.g. RGB).
        fv_b: Second feature vector (e.g. depth).

    Returns:
        A new FeatureVector whose ``features`` is ``np.concatenate([fv_a.features, fv_b.features])``.
        ``model_type`` is set to ``'<fv_a.model_type>+<fv_b.model_type>'``.
        ``metadata`` is the union of both metadata dicts (fv_b wins on collision).

    Raises:
        ValueError: If ``fv_a.sample_id != fv_b.sample_id``.
    """
    if fv_a.sample_id != fv_b.sample_id:
        raise ValueError(
            f"Cannot concatenate FeatureVectors with different sample_ids: "
            f"{fv_a.sample_id!r} vs {fv_b.sample_id!r}."
        )
    merged_metadata = {**fv_a.metadata, **fv_b.metadata}
    return FeatureVector(
        features=np.concatenate([fv_a.features, fv_b.features], axis=-1),
        embed_mode=fv_a.embed_mode,
        seq_mode=fv_a.seq_mode,
        sample_id=fv_a.sample_id,
        dataset_name=fv_a.dataset_name,
        model_type=f"{fv_a.model_type}+{fv_b.model_type}",
        metadata=merged_metadata,
    )


class FusedFeatureExtractor:
    """Composes rgb and/or depth extractors into a single extraction call.

    Args:
        fusion_mode:      Controls which extractor(s) to use.
        rgb_extractor:    Required when fusion_mode is RGB_ONLY or RGB_DEPTH.
        depth_extractor:  Required when fusion_mode is DEPTH_ONLY or RGB_DEPTH.

    Raises:
        ValueError: At construction time if a required extractor is missing.
    """

    def __init__(
        self,
        fusion_mode: FusionMode,
        rgb_extractor: BaseFeatureExtractor | None = None,
        depth_extractor: BaseFeatureExtractor | None = None,
    ) -> None:
        self.fusion_mode = fusion_mode
        self.rgb_extractor = rgb_extractor
        self.depth_extractor = depth_extractor
        self._validate()

    def _validate(self) -> None:
        """Raise ValueError early if the extractor combination is incomplete."""
        if self.fusion_mode in (FusionMode.RGB_ONLY, FusionMode.RGB_DEPTH):
            if self.rgb_extractor is None:
                raise ValueError(
                    f"rgb_extractor is required for fusion_mode={self.fusion_mode.value!r}."
                )
        if self.fusion_mode in (FusionMode.DEPTH_ONLY, FusionMode.RGB_DEPTH):
            if self.depth_extractor is None:
                raise ValueError(
                    f"depth_extractor is required for fusion_mode={self.fusion_mode.value!r}."
                )

    def load(self) -> None:
        """Load all configured sub-extractors.

        Delegates to rgb_extractor.load() and/or depth_extractor.load() depending
        on the configured fusion_mode.

        Raises:
            NotImplementedError: Propagated from sub-extractor(s) until implemented.
        """
        if self.fusion_mode in (FusionMode.RGB_ONLY, FusionMode.RGB_DEPTH):
            assert self.rgb_extractor is not None
            self.rgb_extractor.load()
        if self.fusion_mode in (FusionMode.DEPTH_ONLY, FusionMode.RGB_DEPTH):
            assert self.depth_extractor is not None
            self.depth_extractor.load()

    def extract(self, sample: FramePairSample) -> FeatureVector:
        """Extract and fuse features from a FramePairSample.

        For RGB_DEPTH: concatenate rgb and depth feature arrays along axis -1.
        The resulting FeatureVector carries a composite model_type tag.

        Args:
            sample: Normalised FramePairSample.

        Returns:
            A single FeatureVector combining the configured modalities.

        Raises:
            RuntimeError:        If the relevant sub-extractor has not been loaded.
            NotImplementedError: Propagated from sub-extractor(s).
        """
        if self.fusion_mode == FusionMode.RGB_ONLY:
            assert self.rgb_extractor is not None
            return self.rgb_extractor.extract(sample)

        if self.fusion_mode == FusionMode.DEPTH_ONLY:
            assert self.depth_extractor is not None
            return self.depth_extractor.extract(sample)

        # RGB_DEPTH: extract both, then concat.
        assert self.rgb_extractor is not None
        assert self.depth_extractor is not None
        fv_rgb = self.rgb_extractor.extract(sample)
        fv_depth = self.depth_extractor.extract(sample)
        return concat_features(fv_rgb, fv_depth)

