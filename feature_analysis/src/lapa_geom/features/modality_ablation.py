"""Modality ablation runner for the LAPA depth-stream pipeline.

Supports three ablation modes controlled by
:class:`~lapa_geom.config.FusionMode`:

- **RGB_ONLY** — run the RGB extractor only (default behaviour; fully
  backward-compatible with Pass 7).
- **DEPTH_ONLY** — run the depth extractor only.
- **RGB_DEPTH** — run both extractors independently, then concatenate their
  feature vectors per sample using :func:`~lapa_geom.features.fusion.concat_features`.

Honest failure handling
-----------------------
:class:`ModalityAblationRunner` never raises for extractor load failures
(``NotImplementedError``, ``ImportError``, ``FileNotFoundError``).  Instead
it records them in :class:`AblationLoadOutcome` and surfaces them through
the ``warnings`` / ``errors`` lists passed to :meth:`extract_batch`.

For **RGB_DEPTH** with one stream unavailable:

- ``strict=True``  → records an error, returns ``([], empty_stats)``.
- ``strict=False`` → records a warning, falls back to whichever stream *is*
  available (RGB-only if depth fails; returns empty if both fail).

Depth preprocessing validity
-----------------------------
:attr:`AblationLoadOutcome.depth_preprocessing_valid` is set by checking
the extractor's ``depth_encoding`` config (static, no model needed).  It
becomes ``True`` when a non-``None`` encoding is configured, regardless of
whether model weights are available.  This allows the manifest to record
"preprocessing configured, model unavailable" as a distinct state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from lapa_geom.config import FusionMode
from lapa_geom.data.sample import FramePairSample
from lapa_geom.features.base import BaseFeatureExtractor, FeatureVector
from lapa_geom.features.fusion import concat_features


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class AblationLoadOutcome:
    """Records what happened when we tried to load all configured extractors.

    Fields are populated by :meth:`ModalityAblationRunner.load_all`.
    """

    rgb_loaded: bool = False
    """True iff the RGB extractor's ``load()`` returned without raising."""

    depth_loaded: bool = False
    """True iff the depth extractor's ``load()`` returned without raising."""

    depth_preprocessing_valid: bool = False
    """True iff the depth extractor's ``depth_encoding`` config is non-None.
    This flag is independent of model availability."""

    rgb_error: Optional[str] = None
    """Error message from RGB extractor ``load()`` failure, or ``None``."""

    depth_error: Optional[str] = None
    """Error message from depth extractor ``load()`` failure, or ``None``."""


@dataclass
class AblationExtractionStats:
    """Per-batch extraction statistics, reported after :meth:`extract_batch`.

    Attributes:
        n_rgb:           Samples for which RGB extraction succeeded.
        n_depth:         Samples for which depth extraction succeeded.
        n_concatenated:  Samples for which concatenation produced a vector.
    """

    n_rgb: int = 0
    n_depth: int = 0
    n_concatenated: int = 0

    @property
    def rgb_extraction_succeeded(self) -> bool:
        """True iff at least one RGB feature vector was extracted."""
        return self.n_rgb > 0

    @property
    def depth_extraction_succeeded(self) -> bool:
        """True iff at least one depth feature vector was extracted."""
        return self.n_depth > 0

    @property
    def features_concatenated(self) -> bool:
        """True iff at least one concatenated feature vector was produced."""
        return self.n_concatenated > 0


# ---------------------------------------------------------------------------
# ModalityAblationRunner
# ---------------------------------------------------------------------------


class ModalityAblationRunner:
    """Coordinates multi-stream feature extraction for modality ablation.

    Args:
        fusion_mode:      Which modality combination to run.
        rgb_extractor:    Required when *fusion_mode* is ``RGB_ONLY`` or
                          ``RGB_DEPTH``.
        depth_extractor:  Required when *fusion_mode* is ``DEPTH_ONLY`` or
                          ``RGB_DEPTH``.
        strict:           When ``True``, any stream failure in ``RGB_DEPTH``
                          mode causes :meth:`extract_batch` to return empty.
                          When ``False``, a partial result is returned with a
                          warning recorded.

    Raises:
        ValueError: At construction time if a required extractor is missing.
    """

    def __init__(
        self,
        fusion_mode: FusionMode,
        rgb_extractor: Optional[BaseFeatureExtractor] = None,
        depth_extractor: Optional[BaseFeatureExtractor] = None,
        *,
        strict: bool = True,
    ) -> None:
        self.fusion_mode = fusion_mode
        self.rgb_extractor = rgb_extractor
        self.depth_extractor = depth_extractor
        self.strict = strict
        self._validate_construction()

    def _validate_construction(self) -> None:
        if self.fusion_mode in (FusionMode.RGB_ONLY, FusionMode.RGB_DEPTH):
            if self.rgb_extractor is None:
                raise ValueError(
                    f"rgb_extractor is required for "
                    f"fusion_mode={self.fusion_mode.value!r}."
                )
        if self.fusion_mode in (FusionMode.DEPTH_ONLY, FusionMode.RGB_DEPTH):
            if self.depth_extractor is None:
                raise ValueError(
                    f"depth_extractor is required for "
                    f"fusion_mode={self.fusion_mode.value!r}."
                )

    # ------------------------------------------------------------------
    # load_all
    # ------------------------------------------------------------------

    def load_all(self) -> AblationLoadOutcome:
        """Try to load all configured extractors, recording outcomes honestly.

        Never raises.  Errors from ``NotImplementedError``, ``ImportError``,
        and ``FileNotFoundError`` are captured in the returned
        :class:`AblationLoadOutcome`.

        Returns:
            :class:`AblationLoadOutcome` describing what loaded successfully.
        """
        outcome = AblationLoadOutcome()

        # Check depth preprocessing validity (static; no model needed).
        # Valid when depth_encoding is configured (legacy pseudo-RGB path) OR
        # when depth_checkpoint_path is set (LAQ path).
        if self.depth_extractor is not None:
            cfg = self.depth_extractor.config
            outcome.depth_preprocessing_valid = (
                cfg.depth_encoding is not None
                or cfg.depth_checkpoint_path is not None
            )

        # Load RGB extractor.
        if self.fusion_mode in (FusionMode.RGB_ONLY, FusionMode.RGB_DEPTH):
            assert self.rgb_extractor is not None
            try:
                self.rgb_extractor.load()
                outcome.rgb_loaded = True
            except (NotImplementedError, ImportError, FileNotFoundError) as exc:
                outcome.rgb_error = str(exc)

        # Load depth extractor.
        if self.fusion_mode in (FusionMode.DEPTH_ONLY, FusionMode.RGB_DEPTH):
            assert self.depth_extractor is not None
            try:
                self.depth_extractor.load()
                outcome.depth_loaded = True
            except (NotImplementedError, ImportError, FileNotFoundError) as exc:
                outcome.depth_error = str(exc)

        return outcome

    # ------------------------------------------------------------------
    # extract_batch
    # ------------------------------------------------------------------

    def extract_batch(
        self,
        adapter: Iterable[FramePairSample],
        outcome: AblationLoadOutcome,
        *,
        warnings: list[str],
        errors: list[str],
    ) -> tuple[list[FeatureVector], AblationExtractionStats]:
        """Extract features for all samples in *adapter*.

        Args:
            adapter:  Any iterable of :class:`~lapa_geom.data.sample.FramePairSample`.
                      CalvinAdapter supports multiple iterations.
            outcome:  :class:`AblationLoadOutcome` from :meth:`load_all`.
            warnings: Mutable list; per-sample warnings are appended here.
            errors:   Mutable list; batch-level error messages are appended here.

        Returns:
            ``(feature_vectors, stats)`` — the extracted feature list and
            per-stream statistics.
        """
        if self.fusion_mode == FusionMode.RGB_ONLY:
            return self._extract_rgb_only(adapter, outcome, warnings=warnings, errors=errors)
        if self.fusion_mode == FusionMode.DEPTH_ONLY:
            return self._extract_depth_only(adapter, outcome, warnings=warnings, errors=errors)
        # RGB_DEPTH
        return self._extract_rgb_depth(adapter, outcome, warnings=warnings, errors=errors)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_rgb_only(
        self,
        adapter: Iterable[FramePairSample],
        outcome: AblationLoadOutcome,
        *,
        warnings: list[str],
        errors: list[str],
    ) -> tuple[list[FeatureVector], AblationExtractionStats]:
        stats = AblationExtractionStats()
        if not outcome.rgb_loaded:
            errors.append(
                f"RGB extraction unavailable: "
                f"{outcome.rgb_error or 'load() was not called'}"
            )
            return [], stats
        assert self.rgb_extractor is not None
        feature_vectors: list[FeatureVector] = []
        for sample in adapter:
            try:
                fv = self.rgb_extractor.extract(sample)
                feature_vectors.append(fv)
                stats.n_rgb += 1
            except (ValueError, RuntimeError) as exc:
                warnings.append(f"[RGB extract] {sample.sample_id}: {exc}")
        return feature_vectors, stats

    def _extract_depth_only(
        self,
        adapter: Iterable[FramePairSample],
        outcome: AblationLoadOutcome,
        *,
        warnings: list[str],
        errors: list[str],
    ) -> tuple[list[FeatureVector], AblationExtractionStats]:
        stats = AblationExtractionStats()
        if not outcome.depth_loaded:
            errors.append(
                f"Depth extraction unavailable: "
                f"{outcome.depth_error or 'load() was not called'}"
            )
            return [], stats
        assert self.depth_extractor is not None
        feature_vectors: list[FeatureVector] = []
        for sample in adapter:
            try:
                fv = self.depth_extractor.extract(sample)
                feature_vectors.append(fv)
                stats.n_depth += 1
            except (ValueError, RuntimeError) as exc:
                warnings.append(f"[Depth extract] {sample.sample_id}: {exc}")
        return feature_vectors, stats

    def _extract_rgb_depth(
        self,
        adapter: Iterable[FramePairSample],
        outcome: AblationLoadOutcome,
        *,
        warnings: list[str],
        errors: list[str],
    ) -> tuple[list[FeatureVector], AblationExtractionStats]:
        stats = AblationExtractionStats()

        rgb_ok = outcome.rgb_loaded
        depth_ok = outcome.depth_loaded

        if not rgb_ok and not depth_ok:
            errors.append(
                "Both RGB and depth streams unavailable for RGB+Depth ablation. "
                f"RGB error: {outcome.rgb_error}. Depth error: {outcome.depth_error}."
            )
            return [], stats

        if not rgb_ok:
            msg = (
                f"RGB stream unavailable for RGB+Depth ablation: {outcome.rgb_error}"
            )
            if self.strict:
                errors.append(msg)
                return [], stats
            warnings.append(msg + " — skipping RGB+Depth, no features produced.")
            return [], stats

        if not depth_ok:
            msg = (
                f"Depth stream unavailable for RGB+Depth ablation: {outcome.depth_error}"
            )
            if self.strict:
                errors.append(msg)
                return [], stats
            # Permissive: fall back to RGB-only features with a warning.
            warnings.append(msg + " — falling back to RGB-only features.")
            assert self.rgb_extractor is not None
            feature_vectors: list[FeatureVector] = []
            for sample in adapter:
                try:
                    fv = self.rgb_extractor.extract(sample)
                    feature_vectors.append(fv)
                    stats.n_rgb += 1
                except (ValueError, RuntimeError) as exc:
                    warnings.append(f"[RGB fallback] {sample.sample_id}: {exc}")
            return feature_vectors, stats

        # Both streams are loaded — extract and concatenate.
        assert self.rgb_extractor is not None
        assert self.depth_extractor is not None
        feature_vectors = []
        for sample in adapter:
            fv_rgb: Optional[FeatureVector] = None
            fv_depth: Optional[FeatureVector] = None

            try:
                fv_rgb = self.rgb_extractor.extract(sample)
                stats.n_rgb += 1
            except (ValueError, RuntimeError) as exc:
                warnings.append(f"[RGB extract] {sample.sample_id}: {exc}")

            try:
                fv_depth = self.depth_extractor.extract(sample)
                stats.n_depth += 1
            except (ValueError, RuntimeError) as exc:
                warnings.append(f"[Depth extract] {sample.sample_id}: {exc}")

            if fv_rgb is not None and fv_depth is not None:
                try:
                    fv_concat = concat_features(fv_rgb, fv_depth)
                    feature_vectors.append(fv_concat)
                    stats.n_concatenated += 1
                except ValueError as exc:
                    warnings.append(f"[Concat] {sample.sample_id}: {exc}")

        return feature_vectors, stats
