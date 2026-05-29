"""Interface contract tests.

Verifies that:
  - Abstract base classes are properly abstract (cannot be instantiated directly).
  - Concrete stubs correctly implement the base interfaces.
  - Placeholder methods raise NotImplementedError as documented.
  - Config-level validation guards on concrete classes work correctly.
  - Result schemas are constructable with expected fields.

Does NOT test any real feature extraction, metric computation, or dataset loading.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from lapa_geom.analysis.base import BaseAnalyzer
from lapa_geom.config import DatasetConfig, DepthEncoding, FeatureConfig, FusionMode
from lapa_geom.data.base import BaseDatasetAdapter
from lapa_geom.data.calvin_adapter import CalvinAdapter
from lapa_geom.data.sample import FramePairSample
from lapa_geom.features.base import BaseFeatureExtractor, FeatureVector
from lapa_geom.features.fusion import FusedFeatureExtractor
from lapa_geom.features.lapa_depth_extractor import LapaDepthExtractor
from lapa_geom.features.lapa_rgb_extractor import LapaRgbExtractor
from lapa_geom.metrics.gt_computer import GroundTruthComputer, GroundTruthMetrics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fake_sample() -> FramePairSample:
    return FramePairSample(
        rgb_t=np.zeros((200, 200, 3), dtype=np.uint8),
        rgb_t1=np.zeros((200, 200, 3), dtype=np.uint8),
        trajectory_id="t",
        timestep=0,
        dataset_name="test",
        sample_id="s",
    )


def _calvin_adapter() -> CalvinAdapter:
    return CalvinAdapter(DatasetConfig(name="calvin", root=Path("/tmp/calvin")))


# ---------------------------------------------------------------------------
# Abstract base class contracts
# ---------------------------------------------------------------------------


def test_base_dataset_adapter_is_abstract() -> None:
    assert inspect.isabstract(BaseDatasetAdapter)


def test_base_feature_extractor_is_abstract() -> None:
    assert inspect.isabstract(BaseFeatureExtractor)


def test_base_analyzer_is_abstract() -> None:
    assert inspect.isabstract(BaseAnalyzer)


# ---------------------------------------------------------------------------
# CalvinAdapter
# ---------------------------------------------------------------------------


def test_calvin_adapter_is_subclass_of_base() -> None:
    assert issubclass(CalvinAdapter, BaseDatasetAdapter)


def test_calvin_adapter_dataset_name() -> None:
    assert _calvin_adapter().dataset_name == "calvin"


def test_calvin_adapter_validate_nonexistent_root() -> None:
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=Path("/nonexistent/path/xyz"))
    )
    assert adapter.validate() is False


def test_calvin_adapter_len_zero_for_missing_root() -> None:
    """CalvinAdapter builds an empty index when root is missing; len() returns 0."""
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=Path("/nonexistent/path/xyz"))
    )
    assert len(adapter) == 0


def test_calvin_adapter_iter_empty_for_missing_root() -> None:
    """CalvinAdapter with a missing root must yield zero samples (not raise)."""
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=Path("/nonexistent/path/xyz"))
    )
    assert list(adapter) == []


# ---------------------------------------------------------------------------
# LapaRgbExtractor
# ---------------------------------------------------------------------------


def test_lapa_rgb_extractor_is_subclass_of_base() -> None:
    assert issubclass(LapaRgbExtractor, BaseFeatureExtractor)


def test_lapa_rgb_extractor_model_type() -> None:
    extractor = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
    assert extractor.model_type == "lapa_rgb"


def test_lapa_rgb_load_raises() -> None:
    extractor = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
    with pytest.raises((NotImplementedError, FileNotFoundError)):
        extractor.load()


def test_lapa_rgb_extract_without_load_raises_runtime_error() -> None:
    extractor = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
    with pytest.raises(RuntimeError, match="load()"):
        extractor.extract(_fake_sample())


def test_lapa_rgb_feature_dim_raises() -> None:
    extractor = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
    with pytest.raises(NotImplementedError):
        _ = extractor.feature_dim


# ---------------------------------------------------------------------------
# LapaDepthExtractor
# ---------------------------------------------------------------------------


def test_lapa_depth_extractor_is_subclass_of_base() -> None:
    assert issubclass(LapaDepthExtractor, BaseFeatureExtractor)


def test_lapa_depth_extractor_constructs_without_depth_encoding() -> None:
    """LAQ does not require depth_encoding; construction must succeed without it."""
    extractor = LapaDepthExtractor(FeatureConfig(model_type="lapa_depth"))
    assert extractor.model_type == "lapa_depth"


def test_lapa_depth_extractor_model_type() -> None:
    cfg = FeatureConfig(model_type="lapa_depth", depth_encoding=DepthEncoding.D_DIFF)
    assert LapaDepthExtractor(cfg).model_type == "lapa_depth"


def test_lapa_depth_load_raises() -> None:
    """load() raises FileNotFoundError when no depth_checkpoint_path is configured."""
    cfg = FeatureConfig(model_type="lapa_depth")
    with pytest.raises((NotImplementedError, FileNotFoundError)):
        LapaDepthExtractor(cfg).load()


def test_lapa_depth_extract_without_depth_fields_raises_value_error() -> None:
    """Samples without depth arrays must be rejected before hitting the model stub."""
    cfg = FeatureConfig(model_type="lapa_depth", depth_encoding=DepthEncoding.D_DIFF)
    extractor = LapaDepthExtractor(cfg)
    # Simulate that load() was called by manually setting _model to a truthy sentinel.
    extractor._model = object()
    with pytest.raises((ValueError, NotImplementedError)):
        extractor.extract(_fake_sample())  # depth_t is None -> ValueError


# ---------------------------------------------------------------------------
# FusedFeatureExtractor construction validation
# ---------------------------------------------------------------------------


def test_fused_extractor_rgb_only_requires_rgb_extractor() -> None:
    with pytest.raises(ValueError, match="rgb_extractor"):
        FusedFeatureExtractor(fusion_mode=FusionMode.RGB_ONLY, rgb_extractor=None)


def test_fused_extractor_depth_only_requires_depth_extractor() -> None:
    with pytest.raises(ValueError, match="depth_extractor"):
        FusedFeatureExtractor(fusion_mode=FusionMode.DEPTH_ONLY, depth_extractor=None)


def test_fused_extractor_rgb_depth_requires_both() -> None:
    rgb_cfg = FeatureConfig(model_type="lapa_rgb")
    rgb_ext = LapaRgbExtractor(rgb_cfg)
    with pytest.raises(ValueError, match="depth_extractor"):
        FusedFeatureExtractor(
            fusion_mode=FusionMode.RGB_DEPTH,
            rgb_extractor=rgb_ext,
            depth_extractor=None,
        )


def test_fused_extractor_valid_rgb_only_constructs() -> None:
    rgb_ext = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
    fused = FusedFeatureExtractor(
        fusion_mode=FusionMode.RGB_ONLY, rgb_extractor=rgb_ext
    )
    assert fused.fusion_mode == FusionMode.RGB_ONLY


# ---------------------------------------------------------------------------
# GroundTruthMetrics schema
# ---------------------------------------------------------------------------


def test_gt_metrics_partial_construction() -> None:
    m = GroundTruthMetrics(
        sample_id="s1",
        dataset_name="test",
        translation_mag_m=0.123,
        translation_mag_mm=123.0,
    )
    assert m.translation_mag_m == pytest.approx(0.123)
    assert m.translation_mag_mm == pytest.approx(123.0)
    assert m.gripper_disp_m is None
    assert m.depth_change_mag is None
    assert m.optical_flow_mag is None


def test_gt_metrics_all_none_by_default() -> None:
    m = GroundTruthMetrics(sample_id="s2", dataset_name="test")
    assert m.translation_mag_m is None
    assert m.gripper_disp_m is None
    assert m.depth_change_mag is None
    assert m.optical_flow_mag is None


# ---------------------------------------------------------------------------
# GroundTruthComputer
# ---------------------------------------------------------------------------


def test_gt_computer_compute_raises_value_error_for_missing_obs() -> None:
    """In strict mode (default), translation metric raises ValueError when robot_obs absent."""
    computer = GroundTruthComputer(
        compute_translation=True,
        compute_gripper=False,
        compute_depth_change=False,
    )
    with pytest.raises(ValueError, match="robot_obs"):
        computer.compute(_fake_sample())


def test_gt_computer_disabled_metrics_do_not_raise() -> None:
    """When all metrics are disabled, compute() returns an empty result without raising."""
    computer = GroundTruthComputer(
        compute_translation=False,
        compute_gripper=False,
        compute_depth_change=False,
        compute_optical_flow=False,
    )
    result = computer.compute(_fake_sample())
    assert isinstance(result, GroundTruthMetrics)
    assert result.sample_id == "s"
    assert result.translation_mag_m is None


# ---------------------------------------------------------------------------
# FeatureVector
# ---------------------------------------------------------------------------


def test_feature_vector_repr_contains_shape() -> None:
    arr = np.zeros(64)
    fv = FeatureVector(features=arr, embed_mode="post_vq", seq_mode="per_step", sample_id="s1")
    assert "64" in repr(fv)
    assert "post_vq" in repr(fv)


def test_feature_vector_has_dataset_name() -> None:
    fv = FeatureVector(
        features=np.zeros(32), embed_mode="post_vq", seq_mode="per_step",
        sample_id="s0", dataset_name="calvin"
    )
    assert fv.dataset_name == "calvin"


def test_feature_vector_has_model_type() -> None:
    fv = FeatureVector(
        features=np.zeros(32), embed_mode="post_vq", seq_mode="per_step",
        sample_id="s0", model_type="lapa_rgb"
    )
    assert fv.model_type == "lapa_rgb"


def test_feature_vector_has_metadata() -> None:
    fv = FeatureVector(
        features=np.zeros(32), embed_mode="post_vq", seq_mode="per_step",
        sample_id="s0", metadata={"foo": "bar"}
    )
    assert fv.metadata["foo"] == "bar"


def test_feature_vector_feature_dim_property() -> None:
    fv = FeatureVector(
        features=np.zeros(128), embed_mode="post_vq", seq_mode="per_step", sample_id="s0"
    )
    assert fv.feature_dim == 128


def test_feature_extractor_is_loaded_false_before_load() -> None:
    ext = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
    assert ext.is_loaded is False


def test_feature_extractor_is_loaded_true_after_model_set() -> None:
    ext = LapaRgbExtractor(FeatureConfig(model_type="lapa_rgb"))
    ext._model = object()
    assert ext.is_loaded is True


# ---------------------------------------------------------------------------
# Pass 6 schema contracts: RSAResult and UMAPResult
# ---------------------------------------------------------------------------


def test_rsa_result_supplementary_always_true() -> None:
    from lapa_geom.analysis.schemas import RSAResult
    r = RSAResult(
        rsa_score=0.3,
        p_value=0.05,
        n_pairs=190,
        target_name="translation_mag_mm",
    )
    assert r.supplementary is True


def test_rsa_result_serialises_cleanly() -> None:
    from lapa_geom.analysis.schemas import RSAResult
    r = RSAResult(
        rsa_score=0.3,
        p_value=0.05,
        n_pairs=190,
        target_name="trans",
        model_type="lapa_rgb",
        embed_mode="post_vq",
    )
    d = r.model_dump()
    assert d["supplementary"] is True
    assert d["target_name"] == "trans"
    r2 = RSAResult(**d)
    assert r2.rsa_score == pytest.approx(0.3)


def test_umap_result_fields_present() -> None:
    from lapa_geom.analysis.schemas import UMAPResult
    r = UMAPResult(
        n_samples=100,
        feature_dim=8,
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        random_state=42,
        target_name="translation_mag_mm",
        model_type="lapa_rgb",
        csv_path="umap_2d_trans.csv",
    )
    assert r.n_samples == 100
    assert r.feature_dim == 8
    assert r.csv_path == "umap_2d_trans.csv"


def test_umap_result_serialises_cleanly() -> None:
    from lapa_geom.analysis.schemas import UMAPResult
    r = UMAPResult(
        n_samples=50,
        feature_dim=16,
        n_neighbors=10,
        min_dist=0.05,
        metric="euclidean",
        random_state=7,
        target_name="trans",
    )
    d = r.model_dump()
    r2 = UMAPResult(**d)
    assert r2.n_samples == 50
    assert r2.random_state == 7


def test_analysis_results_extended_fields_none_by_default() -> None:
    from lapa_geom.analysis.schemas import AnalysisResults
    ar = AnalysisResults(run_id="r", model_type="m")
    assert ar.rsa is None
    assert ar.umap is None


def test_analysis_results_rsa_and_umap_assignable() -> None:
    from lapa_geom.analysis.schemas import AnalysisResults, RSAResult, UMAPResult
    rsa_r = RSAResult(rsa_score=0.2, p_value=0.1, n_pairs=45, target_name="t")
    umap_r = UMAPResult(
        n_samples=30, feature_dim=4, n_neighbors=5,
        min_dist=0.1, metric="euclidean", random_state=0, target_name="t",
    )
    ar = AnalysisResults(run_id="r", rsa=[rsa_r], umap=[umap_r])
    assert len(ar.rsa) == 1
    assert len(ar.umap) == 1


def test_summary_row_rsa_fields() -> None:
    from lapa_geom.analysis.schemas import SummaryRow
    row = SummaryRow(rsa_score=0.3, rsa_n_pairs=100, umap_n_samples=60)
    assert row.rsa_score == pytest.approx(0.3)
    assert row.rsa_n_pairs == 100
    assert row.umap_n_samples == 60


# ---------------------------------------------------------------------------
# Pass 8 contracts: depth preprocessing and modality ablation
# ---------------------------------------------------------------------------


def test_concat_features_contract() -> None:
    """concat_features validates sample_id and concatenates correctly."""
    from lapa_geom.features.fusion import concat_features

    def _fv(dim: int, sid: str) -> FeatureVector:
        return FeatureVector(
            features=np.ones(dim, dtype=np.float32),
            embed_mode="post_vq",
            seq_mode="per_step",
            sample_id=sid,
        )

    out = concat_features(_fv(32, "s0"), _fv(16, "s0"))
    assert out.features.shape == (48,)
    assert out.sample_id == "s0"


def test_concat_features_mismatched_id_raises() -> None:
    from lapa_geom.features.fusion import concat_features

    def _fv(sid: str) -> FeatureVector:
        return FeatureVector(
            features=np.zeros(8, dtype=np.float32),
            embed_mode="post_vq",
            seq_mode="per_step",
            sample_id=sid,
        )

    with pytest.raises(ValueError, match="sample_id"):
        concat_features(_fv("a"), _fv("b"))


def test_encoding_n_channels_all_present() -> None:
    """ENCODING_N_CHANNELS must cover every DepthEncoding value."""
    from lapa_geom.features.depth_preprocessing import ENCODING_N_CHANNELS

    assert set(ENCODING_N_CHANNELS.keys()) == set(DepthEncoding)


def test_encoding_n_channels_match_actual_outputs() -> None:
    """Channel counts in ENCODING_N_CHANNELS must match actual encoding outputs."""
    from lapa_geom.features.depth_preprocessing import ENCODING_N_CHANNELS, apply_depth_encoding

    flat = np.ones((8, 8), dtype=np.float32)
    for enc in DepthEncoding:
        out = apply_depth_encoding(flat, flat, enc)
        assert out.shape[0] == ENCODING_N_CHANNELS[enc], f"mismatch for {enc}"


def test_feature_config_default_fusion_rgb_only() -> None:
    cfg = FeatureConfig(model_type="lapa_rgb")
    assert cfg.fusion_mode == FusionMode.RGB_ONLY


def test_feature_config_default_depth_encoding_none() -> None:
    cfg = FeatureConfig(model_type="lapa_rgb")
    assert cfg.depth_encoding is None

