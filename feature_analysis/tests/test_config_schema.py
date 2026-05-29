"""Tests for PipelineConfig and all sub-config schemas.

Validates defaults, enum values, required fields, and JSON round-trip.
Does NOT test config loading from files.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lapa_geom.config import (
    AnalysisConfig,
    DatasetConfig,
    DepthEncoding,
    EmbedMode,
    FeatureConfig,
    FusionMode,
    MetricConfig,
    OutputConfig,
    PipelineConfig,
    RuntimeConfig,
    SeqMode,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _minimal_config() -> PipelineConfig:
    return PipelineConfig(
        dataset=DatasetConfig(name="calvin", root=Path("/tmp/calvin")),
        feature=FeatureConfig(model_type="lapa_rgb"),
    )


# ---------------------------------------------------------------------------
# Enum value contracts
# ---------------------------------------------------------------------------


def test_embed_mode_values() -> None:
    assert EmbedMode.PRE_VQ.value == "pre_vq"
    assert EmbedMode.POST_VQ.value == "post_vq"


def test_seq_mode_values() -> None:
    assert SeqMode.PER_STEP.value == "per_step"
    assert SeqMode.MEAN.value == "mean"
    assert SeqMode.LAST.value == "last"


def test_depth_encoding_values() -> None:
    assert DepthEncoding.D_CONCAT.value == "d_concat"
    assert DepthEncoding.D_DIFF.value == "d_diff"
    assert DepthEncoding.D_NORMAL.value == "d_normal"


def test_fusion_mode_values() -> None:
    assert FusionMode.RGB_ONLY.value == "rgb_only"
    assert FusionMode.DEPTH_ONLY.value == "depth_only"
    assert FusionMode.RGB_DEPTH.value == "rgb_depth"


# ---------------------------------------------------------------------------
# FeatureConfig defaults
# ---------------------------------------------------------------------------


def test_default_embed_mode() -> None:
    cfg = _minimal_config()
    assert cfg.feature.embed_mode == EmbedMode.POST_VQ


def test_default_seq_mode() -> None:
    cfg = _minimal_config()
    assert cfg.feature.seq_mode == SeqMode.PER_STEP


def test_default_fusion_mode() -> None:
    cfg = _minimal_config()
    assert cfg.feature.fusion_mode == FusionMode.RGB_ONLY


def test_depth_encoding_defaults_to_none() -> None:
    cfg = _minimal_config()
    assert cfg.feature.depth_encoding is None


def test_checkpoint_path_defaults_to_none() -> None:
    cfg = _minimal_config()
    assert cfg.feature.checkpoint_path is None


# ---------------------------------------------------------------------------
# DatasetConfig
# ---------------------------------------------------------------------------


def test_dataset_split_default() -> None:
    cfg = DatasetConfig(name="calvin", root=Path("/tmp/data"))
    assert cfg.split == "train"


def test_dataset_max_samples_default() -> None:
    cfg = DatasetConfig(name="calvin", root=Path("/tmp/data"))
    assert cfg.max_samples is None


# ---------------------------------------------------------------------------
# Sub-config defaults in PipelineConfig
# ---------------------------------------------------------------------------


def test_runtime_defaults() -> None:
    cfg = _minimal_config()
    assert cfg.runtime.seed == 42
    assert cfg.runtime.device == "cpu"
    assert cfg.runtime.num_workers == 0
    assert cfg.runtime.batch_size == 32


def test_metric_defaults() -> None:
    cfg = _minimal_config()
    assert cfg.metric.compute_translation is True
    assert cfg.metric.compute_gripper is True
    assert cfg.metric.compute_depth_change is True
    assert cfg.metric.compute_optical_flow is False


def test_analysis_defaults() -> None:
    cfg = _minimal_config()
    assert "spearman" in cfg.analysis.enabled_analyses
    assert "linear_probe" in cfg.analysis.enabled_analyses
    assert "mlp_probe" in cfg.analysis.enabled_analyses
    assert "mi" in cfg.analysis.enabled_analyses
    assert cfg.analysis.test_frac == pytest.approx(0.2)
    assert cfg.analysis.seed == 42
    assert cfg.analysis.ridge_alpha == pytest.approx(1.0)
    assert cfg.analysis.mlp_hidden_dim == 64
    assert cfg.analysis.standardize is True


def test_output_root_default() -> None:
    cfg = _minimal_config()
    assert cfg.output.root == Path("outputs")


def test_output_run_name_default() -> None:
    cfg = _minimal_config()
    assert cfg.output.run_name is None


# ---------------------------------------------------------------------------
# JSON round-trip
# ---------------------------------------------------------------------------


def test_pipeline_config_json_roundtrip() -> None:
    cfg = _minimal_config()
    json_str = cfg.model_dump_json()
    restored = PipelineConfig.model_validate_json(json_str)
    assert restored.dataset.name == cfg.dataset.name
    assert restored.dataset.root == cfg.dataset.root
    assert restored.feature.embed_mode == cfg.feature.embed_mode
    assert restored.feature.seq_mode == cfg.feature.seq_mode
    assert restored.runtime.seed == cfg.runtime.seed


def test_feature_config_with_depth_encoding_roundtrip() -> None:
    cfg = PipelineConfig(
        dataset=DatasetConfig(name="calvin", root=Path("/tmp/calvin")),
        feature=FeatureConfig(
            model_type="lapa_depth",
            depth_encoding=DepthEncoding.D_DIFF,
            fusion_mode=FusionMode.DEPTH_ONLY,
        ),
    )
    restored = PipelineConfig.model_validate_json(cfg.model_dump_json())
    assert restored.feature.depth_encoding == DepthEncoding.D_DIFF
    assert restored.feature.fusion_mode == FusionMode.DEPTH_ONLY
