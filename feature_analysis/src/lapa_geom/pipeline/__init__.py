"""Pipeline package for end-to-end experiment execution.

This package wires together dataset adapters, GT metric computation, feature
extraction, and analysis into a single reproducible pipeline run.

Public API
----------
:class:`~lapa_geom.pipeline.run_pipeline.PipelineRunner`
    Main entry point: call ``runner.run(cfg)`` to execute a full experiment.
:class:`~lapa_geom.pipeline.run_pipeline.PipelineResult`
    Outcome dataclass returned by :meth:`PipelineRunner.run`.
:class:`~lapa_geom.pipeline.run_pipeline.PipelineStatus`
    Enum with values ``SUCCESS``, ``PARTIAL``, ``FAILED``.
:class:`~lapa_geom.pipeline.run_pipeline.PipelineError`
    Raised for unrecoverable errors (bad dataset root, unknown dataset name).
:class:`~lapa_geom.pipeline.manifest.RunManifest`
    Pydantic model for the ``run_manifest.json`` provenance file.
:func:`~lapa_geom.pipeline.manifest.write_manifest`
    Write a :class:`RunManifest` to disk.
:func:`~lapa_geom.pipeline.manifest.load_manifest`
    Load a :class:`RunManifest` from disk.
:class:`~lapa_geom.pipeline.cache.CacheKey`
    Content-addressed cache key.
:class:`~lapa_geom.pipeline.cache.CacheStore`
    Manages cache entries under a namespace directory.
:func:`~lapa_geom.pipeline.cache.make_metrics_cache_key`
    Build the cache key for a (dataset, metric) computation.
:func:`~lapa_geom.pipeline.cache.make_features_cache_key`
    Build the cache key for a (dataset, feature) computation.
:func:`~lapa_geom.pipeline.artifacts.save_features_artifact`
    Serialise a list of FeatureVectors to an artifact directory.
:func:`~lapa_geom.pipeline.artifacts.load_features_artifact`
    Deserialise FeatureVectors from an artifact directory.
:func:`~lapa_geom.pipeline.artifacts.save_metrics_artifact`
    Serialise a list of GroundTruthMetrics to an artifact directory.
:func:`~lapa_geom.pipeline.artifacts.load_metrics_artifact`
    Deserialise GroundTruthMetrics from an artifact directory.
"""

from __future__ import annotations

from lapa_geom.pipeline.artifacts import (
    load_features_artifact,
    load_metrics_artifact,
    save_features_artifact,
    save_metrics_artifact,
)
from lapa_geom.pipeline.cache import (
    CacheKey,
    CacheStore,
    make_features_cache_key,
    make_metrics_cache_key,
)
from lapa_geom.pipeline.manifest import (
    RunManifest,
    build_manifest,
    load_manifest,
    write_manifest,
)
from lapa_geom.pipeline.run_pipeline import (
    PipelineError,
    PipelineResult,
    PipelineRunner,
    PipelineStatus,
)

__all__ = [
    # Runner
    "PipelineRunner",
    "PipelineResult",
    "PipelineStatus",
    "PipelineError",
    # Manifest
    "RunManifest",
    "build_manifest",
    "write_manifest",
    "load_manifest",
    # Cache
    "CacheKey",
    "CacheStore",
    "make_metrics_cache_key",
    "make_features_cache_key",
    # Artifacts
    "save_features_artifact",
    "load_features_artifact",
    "save_metrics_artifact",
    "load_metrics_artifact",
]
