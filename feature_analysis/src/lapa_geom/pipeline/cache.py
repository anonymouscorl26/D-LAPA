"""Deterministic content-addressed cache for pipeline intermediate artifacts.

Cache layout
------------
Each cache entry lives in its own directory named by the first 32 hex characters
of a SHA-256 hash of the entry's configuration dict::

    {cache_root}/
      metrics/
        {key_hash[:32]}/
          _cache_ready.json   ← written by mark_ready(); presence = valid entry
          metrics.csv
          metrics_meta.json
      features/
        {key_hash[:32]}/
          _cache_ready.json
          features.npz
          features_meta.json

is_ready() verifies that:
  1. ``_cache_ready.json`` exists.
  2. The stored ``key_hash`` matches the current key (guards against partial
     collisions on the 32-char prefix — astronomically unlikely but explicit).

The cache never deletes entries automatically.  Use ``invalidate()`` to remove
a specific entry's ready-marker (leaving the data files for manual inspection).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from lapa_geom.config import DatasetConfig, FeatureConfig, MetricConfig
from lapa_geom.utils.io import ensure_dir


# ---------------------------------------------------------------------------
# CacheKey
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CacheKey:
    """Immutable content-addressed cache key.

    Attributes:
        key_str:  Stable JSON serialisation of the configuration dict that
                  uniquely identifies this cache entry.
        key_hash: Full SHA-256 hex digest of ``key_str``.
    """

    key_str: str
    key_hash: str

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CacheKey":
        """Construct a CacheKey from a configuration dict.

        The dict is serialised to JSON with sorted keys and ``default=str``
        for non-serialisable values (e.g. Path objects).  The resulting string
        is hashed with SHA-256.

        Args:
            d: Dict of configuration parameters that uniquely identify the
               cache entry.  Must be JSON-serialisable (or handled by
               ``default=str``).

        Returns:
            A frozen :class:`CacheKey` instance.
        """
        key_str = json.dumps(d, sort_keys=True, default=str)
        key_hash = hashlib.sha256(key_str.encode("utf-8")).hexdigest()
        return cls(key_str=key_str, key_hash=key_hash)


# ---------------------------------------------------------------------------
# CacheStore
# ---------------------------------------------------------------------------


class CacheStore:
    """Manages a namespace of cache entries under a shared root directory.

    Args:
        cache_root: Root directory for all cached artifacts.
        namespace:  Sub-directory that separates ``metrics`` from ``features``
                    entries (and any future namespaces).
    """

    READY_MARKER = "_cache_ready.json"
    """File name used as the ready-marker for a cache entry."""

    def __init__(self, cache_root: Path, namespace: str) -> None:
        self.cache_root = cache_root
        self.namespace = namespace

    def get_dir(self, key: CacheKey) -> Path:
        """Return the directory path for *key* (does **not** create it).

        Uses the first 32 characters of the key hash to avoid overly long
        directory names while preserving collision resistance.
        """
        return self.cache_root / self.namespace / key.key_hash[:32]

    def is_ready(self, key: CacheKey) -> bool:
        """Return ``True`` iff a valid, fully-written cache entry exists for *key*.

        Validity checks:
        1. The ready-marker file exists.
        2. The stored ``key_hash`` exactly matches ``key.key_hash`` (not just
           the 32-char prefix used for the directory name).

        Args:
            key: The key to look up.

        Returns:
            ``True`` when the cache entry is valid; ``False`` otherwise.
        """
        ready_file = self.get_dir(key) / self.READY_MARKER
        if not ready_file.exists():
            return False
        try:
            stored = json.loads(ready_file.read_text(encoding="utf-8"))
            return stored.get("key_hash") == key.key_hash
        except Exception:
            return False

    def mark_ready(self, key: CacheKey, extra: Optional[dict[str, Any]] = None) -> None:
        """Write a ready-marker for *key*, signalling that the cache entry is valid.

        The marker is a small JSON file containing the full ``key_hash`` (for
        validation) plus any caller-supplied ``extra`` fields (e.g. sample count,
        timestamp) for human inspection.

        Args:
            key:   Cache key for the entry.
            extra: Optional dict of additional metadata to embed in the marker.
        """
        cache_dir = self.get_dir(key)
        ensure_dir(cache_dir)
        payload: dict[str, Any] = {
            "key_hash": key.key_hash,
            "key_str_preview": key.key_str[:200],
        }
        if extra:
            payload.update(extra)
        (cache_dir / self.READY_MARKER).write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def invalidate(self, key: CacheKey) -> None:
        """Remove the ready-marker for *key*, marking the entry as invalid.

        Data files are left intact for manual inspection.  Subsequent calls to
        :meth:`is_ready` will return ``False``.

        Args:
            key: Cache key to invalidate.
        """
        ready_file = self.get_dir(key) / self.READY_MARKER
        if ready_file.exists():
            ready_file.unlink()


# ---------------------------------------------------------------------------
# Cache-key factories
# ---------------------------------------------------------------------------


def make_metrics_cache_key(
    dataset_cfg: DatasetConfig, metric_cfg: MetricConfig
) -> CacheKey:
    """Construct a deterministic cache key for a metrics computation run.

    The key encodes all dataset parameters that affect which samples are
    processed and all metric flags that affect what is computed.

    Args:
        dataset_cfg: Dataset configuration.
        metric_cfg:  Metric computation configuration.

    Returns:
        A :class:`CacheKey` uniquely identifying this (dataset, metric) pair.
    """
    d: dict[str, Any] = {
        # Namespace tag prevents metrics and features keys from colliding
        "_namespace": "metrics",
        # Dataset identity
        "dataset_name": dataset_cfg.name,
        "data_root": str(dataset_cfg.root),
        "split": dataset_cfg.split,
        "max_samples": dataset_cfg.max_samples,
        "stride": dataset_cfg.stride,
        # Metric flags
        "compute_translation": metric_cfg.compute_translation,
        "compute_gripper": metric_cfg.compute_gripper,
        "compute_depth_change": metric_cfg.compute_depth_change,
        "compute_optical_flow": metric_cfg.compute_optical_flow,
        "compute_orientation": metric_cfg.compute_orientation,
        "compute_translation_direction": metric_cfg.compute_translation_direction,
        "translation_direction_epsilon_mm": metric_cfg.translation_direction_epsilon_mm,
        "depth_region": metric_cfg.depth_region.value,
        "depth_center_crop_size": metric_cfg.depth_center_crop_size,
        "ignore_nan_inf_depth": metric_cfg.ignore_nan_inf_depth,
        "ignore_zero_depth": metric_cfg.ignore_zero_depth,
        "flow_method": metric_cfg.flow_method.value,
        "flow_region": metric_cfg.flow_region.value,
        "flow_center_crop_size": metric_cfg.flow_center_crop_size,
        "flow_use_grayscale": metric_cfg.flow_use_grayscale,
    }
    return CacheKey.from_dict(d)


def make_features_cache_key(
    dataset_cfg: DatasetConfig, feature_cfg: FeatureConfig
) -> CacheKey:
    """Construct a deterministic cache key for a feature extraction run.

    The key encodes all dataset parameters that affect which samples are
    processed and all feature-extractor parameters that affect the output.

    Args:
        dataset_cfg: Dataset configuration.
        feature_cfg: Feature-extractor configuration.

    Returns:
        A :class:`CacheKey` uniquely identifying this (dataset, feature) pair.
    """
    d: dict[str, Any] = {
        "_namespace": "features",
        # Dataset identity
        "dataset_name": dataset_cfg.name,
        "data_root": str(dataset_cfg.root),
        "split": dataset_cfg.split,
        "max_samples": dataset_cfg.max_samples,
        "stride": dataset_cfg.stride,
        # Feature extractor identity
        "model_type": feature_cfg.model_type,
        "embed_mode": feature_cfg.embed_mode.value,
        "seq_mode": feature_cfg.seq_mode.value,
        "depth_encoding": (
            feature_cfg.depth_encoding.value
            if feature_cfg.depth_encoding is not None
            else None
        ),
        "fusion_mode": feature_cfg.fusion_mode.value,
        "checkpoint_path": (
            str(feature_cfg.checkpoint_path)
            if feature_cfg.checkpoint_path is not None
            else None
        ),
        "checkpoint_url": feature_cfg.checkpoint_url,
    }
    # D-LAPA: RGB pre_vq semantics changed from discrete codebook indices to
    # continuous VQGAN encoder activations.  Add a discriminator so old cached
    # discrete-index features are not returned for the new continuous extractor.
    if (
        feature_cfg.model_type == "lapa_rgb"
        and feature_cfg.embed_mode.value == "pre_vq"
    ):
        d["_rgb_pre_vq_semantics"] = "continuous_v3"
    return CacheKey.from_dict(d)
