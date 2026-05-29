"""Tests for pipeline/cache.py — deterministic cache key generation and CacheStore."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lapa_geom.config import DatasetConfig, FeatureConfig, MetricConfig
from lapa_geom.pipeline.cache import (
    CacheKey,
    CacheStore,
    make_features_cache_key,
    make_metrics_cache_key,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dataset_cfg(name: str = "calvin", split: str = "train") -> DatasetConfig:
    return DatasetConfig(name=name, root=Path("/tmp/fake_root"), split=split)


def _metric_cfg() -> MetricConfig:
    return MetricConfig()


def _feature_cfg(model_type: str = "lapa_rgb") -> FeatureConfig:
    return FeatureConfig(model_type=model_type)


# ---------------------------------------------------------------------------
# CacheKey.from_dict
# ---------------------------------------------------------------------------


def test_cache_key_from_dict_is_deterministic() -> None:
    d = {"a": 1, "b": "hello", "c": None}
    k1 = CacheKey.from_dict(d)
    k2 = CacheKey.from_dict(d)
    assert k1.key_hash == k2.key_hash
    assert k1.key_str == k2.key_str


def test_cache_key_differs_for_different_values() -> None:
    k1 = CacheKey.from_dict({"a": 1})
    k2 = CacheKey.from_dict({"a": 2})
    assert k1.key_hash != k2.key_hash


def test_cache_key_sort_order_invariant() -> None:
    """Key hash must not depend on insertion order."""
    k1 = CacheKey.from_dict({"x": 1, "y": 2})
    k2 = CacheKey.from_dict({"y": 2, "x": 1})
    assert k1.key_hash == k2.key_hash


def test_cache_key_is_frozen() -> None:
    k = CacheKey.from_dict({"a": 1})
    with pytest.raises((AttributeError, TypeError)):
        k.key_hash = "mutated"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# make_metrics_cache_key
# ---------------------------------------------------------------------------


def test_metrics_cache_key_deterministic() -> None:
    ds = _dataset_cfg()
    mc = _metric_cfg()
    k1 = make_metrics_cache_key(ds, mc)
    k2 = make_metrics_cache_key(ds, mc)
    assert k1.key_hash == k2.key_hash


def test_metrics_cache_key_differs_for_different_split() -> None:
    mc = _metric_cfg()
    k_train = make_metrics_cache_key(_dataset_cfg(split="train"), mc)
    k_val = make_metrics_cache_key(_dataset_cfg(split="val"), mc)
    assert k_train.key_hash != k_val.key_hash


def test_metrics_cache_key_differs_for_different_dataset_name() -> None:
    mc = _metric_cfg()
    k1 = make_metrics_cache_key(_dataset_cfg(name="calvin"), mc)
    k2 = make_metrics_cache_key(_dataset_cfg(name="bridge"), mc)
    assert k1.key_hash != k2.key_hash


def test_metrics_cache_key_differs_when_flag_changes() -> None:
    ds = _dataset_cfg()
    mc_no_flow = MetricConfig(compute_optical_flow=False)
    mc_flow = MetricConfig(compute_optical_flow=True)
    assert make_metrics_cache_key(ds, mc_no_flow).key_hash != make_metrics_cache_key(
        ds, mc_flow
    ).key_hash


# ---------------------------------------------------------------------------
# make_features_cache_key
# ---------------------------------------------------------------------------


def test_features_cache_key_deterministic() -> None:
    ds = _dataset_cfg()
    fc = _feature_cfg()
    k1 = make_features_cache_key(ds, fc)
    k2 = make_features_cache_key(ds, fc)
    assert k1.key_hash == k2.key_hash


def test_features_cache_key_differs_from_metrics_key() -> None:
    ds = _dataset_cfg()
    mk = make_metrics_cache_key(ds, _metric_cfg())
    fk = make_features_cache_key(ds, _feature_cfg())
    assert mk.key_hash != fk.key_hash


def test_features_cache_key_differs_for_model_type() -> None:
    ds = _dataset_cfg()
    k1 = make_features_cache_key(ds, _feature_cfg("lapa_rgb"))
    k2 = make_features_cache_key(ds, _feature_cfg("lapa_depth"))
    assert k1.key_hash != k2.key_hash


def test_features_cache_key_differs_for_embed_mode() -> None:
    from lapa_geom.config import EmbedMode

    ds = _dataset_cfg()
    k_pre = make_features_cache_key(
        ds, FeatureConfig(model_type="lapa_rgb", embed_mode=EmbedMode.PRE_VQ)
    )
    k_post = make_features_cache_key(
        ds, FeatureConfig(model_type="lapa_rgb", embed_mode=EmbedMode.POST_VQ)
    )
    assert k_pre.key_hash != k_post.key_hash


# ---------------------------------------------------------------------------
# CacheStore — is_ready / mark_ready / invalidate
# ---------------------------------------------------------------------------


def test_cache_store_miss_when_empty(tmp_path: Path) -> None:
    store = CacheStore(tmp_path, "metrics")
    key = CacheKey.from_dict({"x": 1})
    assert store.is_ready(key) is False


def test_cache_store_hit_after_mark_ready(tmp_path: Path) -> None:
    store = CacheStore(tmp_path, "metrics")
    key = CacheKey.from_dict({"x": 1})
    store.get_dir(key).mkdir(parents=True, exist_ok=True)
    store.mark_ready(key)
    assert store.is_ready(key) is True


def test_cache_store_miss_after_invalidate(tmp_path: Path) -> None:
    store = CacheStore(tmp_path, "features")
    key = CacheKey.from_dict({"y": 2})
    store.get_dir(key).mkdir(parents=True, exist_ok=True)
    store.mark_ready(key)
    assert store.is_ready(key) is True
    store.invalidate(key)
    assert store.is_ready(key) is False


def test_cache_store_ready_marker_contains_key_hash(tmp_path: Path) -> None:
    store = CacheStore(tmp_path, "metrics")
    key = CacheKey.from_dict({"z": 3})
    store.get_dir(key).mkdir(parents=True, exist_ok=True)
    store.mark_ready(key, {"extra": "info"})
    ready_file = store.get_dir(key) / store.READY_MARKER
    assert ready_file.exists()
    payload = json.loads(ready_file.read_text())
    assert payload["key_hash"] == key.key_hash
    assert payload["extra"] == "info"


def test_cache_store_get_dir_is_deterministic(tmp_path: Path) -> None:
    store = CacheStore(tmp_path, "metrics")
    key = CacheKey.from_dict({"q": 9})
    assert store.get_dir(key) == store.get_dir(key)


def test_cache_store_different_keys_have_different_dirs(tmp_path: Path) -> None:
    store = CacheStore(tmp_path, "metrics")
    k1 = CacheKey.from_dict({"a": 1})
    k2 = CacheKey.from_dict({"a": 2})
    assert store.get_dir(k1) != store.get_dir(k2)


def test_cache_store_rejects_corrupt_marker(tmp_path: Path) -> None:
    """is_ready returns False when the ready-marker JSON is unparseable."""
    store = CacheStore(tmp_path, "metrics")
    key = CacheKey.from_dict({"corrupt": True})
    d = store.get_dir(key)
    d.mkdir(parents=True, exist_ok=True)
    (d / store.READY_MARKER).write_text("not-valid-json", encoding="utf-8")
    assert store.is_ready(key) is False


def test_cache_store_invalidate_noop_when_not_ready(tmp_path: Path) -> None:
    """invalidate() is safe even when no marker exists."""
    store = CacheStore(tmp_path, "features")
    key = CacheKey.from_dict({"never": "written"})
    store.invalidate(key)  # Should not raise
    assert store.is_ready(key) is False
