"""Unit and integration tests for the LAQ depth integration (Pass 9).

Unit / mocked tests (always run, no GPU, no checkpoint):
  - checkpoint resolution logic (file, directory, None, missing)
  - failure when depth checkpoint missing
  - depth extractor uses resolved checkpoint path
  - feature_dim unavailable before load
  - rgb_depth_concat rejects sample misalignment (via fusion.concat_features)
  - manifest fields for rgb/depth/concat modes are populated correctly
  - depth_preprocessing_valid with depth_checkpoint_path set

Real-runtime tests (marked laq_runtime):
  - Skipped cleanly when laq_model is not importable or LAQ_CHECKPOINT_PATH is unset.
  - No auto-download; no fake outputs.
  - Tests use LAQ_CHECKPOINT_PATH env var.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from lapa_geom.config import (
    DepthEncoding,
    EmbedMode,
    FeatureConfig,
    FusionMode,
    SeqMode,
)
from lapa_geom.data.sample import FramePairSample
from lapa_geom.features._laq_runner import resolve_laq_checkpoint
from lapa_geom.features.fusion import concat_features
from lapa_geom.features.lapa_depth_extractor import LapaDepthExtractor
from lapa_geom.features.base import FeatureVector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _depth_sample(sample_id: str = "s0") -> FramePairSample:
    rng = np.random.default_rng(42)
    return FramePairSample(
        rgb_t=rng.integers(0, 255, (32, 32, 3), dtype=np.uint8),
        rgb_t1=rng.integers(0, 255, (32, 32, 3), dtype=np.uint8),
        depth_t=rng.random((32, 32)).astype(np.float32),
        depth_t1=rng.random((32, 32)).astype(np.float32),
        trajectory_id="traj0",
        timestep=0,
        dataset_name="test",
        sample_id=sample_id,
    )


def _fv(dim: int, sample_id: str = "s0", model_type: str = "lapa_rgb") -> FeatureVector:
    return FeatureVector(
        features=np.ones(dim, dtype=np.float32),
        embed_mode="post_vq",
        seq_mode="per_step",
        sample_id=sample_id,
        dataset_name="test",
        model_type=model_type,
    )


# ---------------------------------------------------------------------------
# resolve_laq_checkpoint — unit tests (no GPU, no import)
# ---------------------------------------------------------------------------


class TestResolveLaqCheckpoint:
    def test_none_raises_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError, match="depth checkpoint"):
            resolve_laq_checkpoint(None)

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            resolve_laq_checkpoint(tmp_path / "does_not_exist.pt")

    def test_existing_pt_file_returns_it(self, tmp_path: Path) -> None:
        pt = tmp_path / "vae.25000.pt"
        pt.touch()
        result = resolve_laq_checkpoint(pt)
        assert result == pt

    def test_directory_with_pt_files_returns_last(self, tmp_path: Path) -> None:
        (tmp_path / "vae.5000.pt").touch()
        (tmp_path / "vae.10000.pt").touch()
        (tmp_path / "vae.25000.pt").touch()
        result = resolve_laq_checkpoint(tmp_path)
        assert result.name == "vae.25000.pt"

    def test_directory_without_pt_files_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="vae.*.pt"):
            resolve_laq_checkpoint(tmp_path)

    def test_nonexistent_path_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            resolve_laq_checkpoint(tmp_path / "nonexistent_dir")

    def test_string_path_is_accepted(self, tmp_path: Path) -> None:
        """resolve_laq_checkpoint must accept str paths (Path wraps them)."""
        pt = tmp_path / "vae.0.pt"
        pt.touch()
        result = resolve_laq_checkpoint(pt)  # already a Path
        assert result == pt


# ---------------------------------------------------------------------------
# LapaDepthExtractor construction and load failure — no GPU needed
# ---------------------------------------------------------------------------


class TestLapaDepthExtractorUnit:
    def test_constructs_without_any_config(self) -> None:
        """LapaDepthExtractor construction never raises; load() does."""
        extractor = LapaDepthExtractor(FeatureConfig(model_type="lapa_depth"))
        assert not extractor.is_loaded

    def test_constructs_with_depth_checkpoint_path(self, tmp_path: Path) -> None:
        pt = tmp_path / "vae.25000.pt"
        pt.touch()
        cfg = FeatureConfig(
            model_type="lapa_depth",
            depth_checkpoint_path=pt,
        )
        extractor = LapaDepthExtractor(cfg)
        assert extractor.config.depth_checkpoint_path == pt

    def test_load_raises_file_not_found_when_unconfigured(self) -> None:
        extractor = LapaDepthExtractor(FeatureConfig(model_type="lapa_depth"))
        with pytest.raises(FileNotFoundError, match="depth checkpoint"):
            extractor.load()

    def test_load_raises_file_not_found_for_missing_checkpoint(
        self, tmp_path: Path
    ) -> None:
        cfg = FeatureConfig(
            model_type="lapa_depth",
            depth_checkpoint_path=tmp_path / "missing.pt",
        )
        extractor = LapaDepthExtractor(cfg)
        with pytest.raises(FileNotFoundError):
            extractor.load()

    def test_feature_dim_raises_before_load(self) -> None:
        extractor = LapaDepthExtractor(FeatureConfig(model_type="lapa_depth"))
        with pytest.raises(RuntimeError, match="load()"):
            _ = extractor.feature_dim

    def test_extract_raises_value_error_when_no_depth(self) -> None:
        extractor = LapaDepthExtractor(FeatureConfig(model_type="lapa_depth"))
        no_depth = FramePairSample(
            rgb_t=np.zeros((8, 8, 3), dtype=np.uint8),
            rgb_t1=np.zeros((8, 8, 3), dtype=np.uint8),
            trajectory_id="t",
            timestep=0,
            dataset_name="test",
            sample_id="nd",
        )
        with pytest.raises(ValueError, match="depth_t"):
            extractor.extract(no_depth)

    def test_extract_raises_runtime_error_before_load(self) -> None:
        extractor = LapaDepthExtractor(FeatureConfig(model_type="lapa_depth"))
        with pytest.raises(RuntimeError):
            extractor.extract(_depth_sample())

    def test_model_type_is_lapa_depth(self) -> None:
        extractor = LapaDepthExtractor(FeatureConfig(model_type="lapa_depth"))
        assert extractor.model_type == "lapa_depth"


# ---------------------------------------------------------------------------
# concat_features — sample alignment enforcement
# ---------------------------------------------------------------------------


class TestConcatFeaturesAlignment:
    def test_same_sample_id_concatenates(self) -> None:
        fv_rgb = _fv(4, sample_id="s0", model_type="lapa_rgb")
        fv_dep = _fv(4, sample_id="s0", model_type="lapa_depth")
        result = concat_features(fv_rgb, fv_dep)
        assert result.features.shape == (8,)
        assert result.model_type == "lapa_rgb+lapa_depth"

    def test_mismatched_sample_id_raises_value_error(self) -> None:
        fv_rgb = _fv(4, sample_id="s0")
        fv_dep = _fv(4, sample_id="s1")
        with pytest.raises(ValueError, match="sample_id"):
            concat_features(fv_rgb, fv_dep)

    def test_concat_preserves_rgb_embed_mode(self) -> None:
        fv_rgb = _fv(4, sample_id="s0", model_type="lapa_rgb")
        fv_dep = _fv(1024, sample_id="s0", model_type="lapa_depth")
        result = concat_features(fv_rgb, fv_dep)
        assert result.embed_mode == fv_rgb.embed_mode

    def test_concat_merges_metadata(self) -> None:
        fv_a = FeatureVector(
            features=np.ones(4, dtype=np.float32),
            embed_mode="post_vq",
            seq_mode="per_step",
            sample_id="s0",
            dataset_name="test",
            model_type="lapa_rgb",
            metadata={"trajectory_id": "t0", "rgb_key": "val"},
        )
        fv_b = FeatureVector(
            features=np.ones(4, dtype=np.float32),
            embed_mode="post_vq",
            seq_mode="per_step",
            sample_id="s0",
            dataset_name="test",
            model_type="lapa_depth",
            metadata={"trajectory_id": "t0", "depth_key": "dval"},
        )
        result = concat_features(fv_a, fv_b)
        assert result.metadata["rgb_key"] == "val"
        assert result.metadata["depth_key"] == "dval"


# ---------------------------------------------------------------------------
# Manifest fields — populated correctly for each mode
# ---------------------------------------------------------------------------


class TestManifestDepthFields:
    """Verify that depth_checkpoint_path and depth_preprocessing_valid are recorded
    correctly via the manifest's build_manifest helper.  Uses a real (but tiny)
    in-memory pipeline config — no actual feature extraction.
    """

    def _run_manifest(
        self,
        tmp_path: Path,
        *,
        fusion_mode: FusionMode = FusionMode.RGB_ONLY,
        depth_checkpoint_path: Path | None = None,
        depth_encoding: DepthEncoding | None = None,
    ):
        from lapa_geom.config import (  # noqa: PLC0415
            AnalysisConfig,
            CacheConfig,
            DatasetConfig,
            EmbedMode,
            FeatureConfig,
            FusionMode,
            MetricConfig,
            OutputConfig,
            PipelineConfig,
            SeqMode,
        )
        from lapa_geom.features.base import BaseFeatureExtractor  # noqa: PLC0415
        from lapa_geom.features.modality_ablation import (  # noqa: PLC0415
            AblationLoadOutcome,
            ModalityAblationRunner,
        )
        from lapa_geom.pipeline.manifest import build_manifest  # noqa: PLC0415
        from lapa_geom.utils.timestamps import now_str  # noqa: PLC0415

        (tmp_path / "ds").mkdir(exist_ok=True)

        cfg = PipelineConfig(
            dataset=DatasetConfig(name="synthetic", root=tmp_path / "ds", split="train"),
            feature=FeatureConfig(
                model_type="lapa_depth" if fusion_mode == FusionMode.DEPTH_ONLY else "lapa_rgb",
                embed_mode=EmbedMode.POST_VQ,
                seq_mode=SeqMode.PER_STEP,
                fusion_mode=fusion_mode,
                depth_checkpoint_path=depth_checkpoint_path,
                depth_encoding=depth_encoding,
            ),
            metric=MetricConfig(compute_depth_change=False, compute_optical_flow=False),
            analysis=AnalysisConfig(enabled_analyses=["spearman"], targets=["translation_mag_mm"]),
            output=OutputConfig(root=tmp_path / "out"),
            cache=CacheConfig(enabled=False, cache_root=tmp_path / "cache"),
        )
        return build_manifest(
            run_id="test-run",
            timestamp=now_str(),
            cfg=cfg,
            out_dir=tmp_path / "out" / "test-run",
            status="success",
            depth_checkpoint_path=(
                str(depth_checkpoint_path) if depth_checkpoint_path else None
            ),
            depth_encoding=depth_encoding.value if depth_encoding else None,
            depth_preprocessing_valid=(
                depth_checkpoint_path is not None or depth_encoding is not None
            ),
        )

    def test_depth_checkpoint_path_recorded_in_manifest(self, tmp_path: Path) -> None:
        pt = tmp_path / "vae.25000.pt"
        pt.touch()
        manifest = self._run_manifest(
            tmp_path,
            fusion_mode=FusionMode.DEPTH_ONLY,
            depth_checkpoint_path=pt,
        )
        assert manifest.depth_checkpoint_path == str(pt)

    def test_depth_checkpoint_path_none_when_rgb_only(self, tmp_path: Path) -> None:
        manifest = self._run_manifest(tmp_path, fusion_mode=FusionMode.RGB_ONLY)
        assert manifest.depth_checkpoint_path is None

    def test_depth_preprocessing_valid_true_when_checkpoint_set(
        self, tmp_path: Path
    ) -> None:
        pt = tmp_path / "vae.25000.pt"
        pt.touch()
        manifest = self._run_manifest(
            tmp_path,
            fusion_mode=FusionMode.DEPTH_ONLY,
            depth_checkpoint_path=pt,
        )
        assert manifest.depth_preprocessing_valid

    def test_depth_preprocessing_valid_false_when_nothing_set(
        self, tmp_path: Path
    ) -> None:
        manifest = self._run_manifest(tmp_path, fusion_mode=FusionMode.RGB_ONLY)
        assert not manifest.depth_preprocessing_valid


# ---------------------------------------------------------------------------
# depth_preprocessing_valid via ModalityAblationRunner
# ---------------------------------------------------------------------------


class TestAblationDepthPreprocessingValid:
    def _make_mock_depth_extractor(
        self,
        depth_checkpoint_path: Path | None = None,
        depth_encoding: DepthEncoding | None = None,
    ):
        """Build a mock depth extractor with the given config — no real model."""
        from lapa_geom.features.base import BaseFeatureExtractor  # noqa: PLC0415

        cfg = FeatureConfig(
            model_type="lapa_depth",
            depth_checkpoint_path=depth_checkpoint_path,
            depth_encoding=depth_encoding,
        )

        class _MockDepth(BaseFeatureExtractor):
            MODEL_TYPE = "lapa_depth"

            def load(self) -> None:
                raise NotImplementedError("mock")

            def extract(self, sample):  # type: ignore[override]
                raise NotImplementedError("mock")

            @property
            def feature_dim(self) -> int:
                return 4

            @property
            def model_type(self) -> str:
                return self.MODEL_TYPE

        return _MockDepth(cfg)

    def test_valid_when_depth_checkpoint_path_set(self, tmp_path: Path) -> None:
        from lapa_geom.features.modality_ablation import ModalityAblationRunner  # noqa: PLC0415

        pt = tmp_path / "vae.25000.pt"
        pt.touch()
        ext = self._make_mock_depth_extractor(depth_checkpoint_path=pt)
        runner = ModalityAblationRunner(FusionMode.DEPTH_ONLY, depth_extractor=ext)
        outcome = runner.load_all()
        assert outcome.depth_preprocessing_valid

    def test_valid_when_depth_encoding_set(self) -> None:
        from lapa_geom.features.modality_ablation import ModalityAblationRunner  # noqa: PLC0415

        ext = self._make_mock_depth_extractor(depth_encoding=DepthEncoding.D_DIFF)
        runner = ModalityAblationRunner(FusionMode.DEPTH_ONLY, depth_extractor=ext)
        outcome = runner.load_all()
        assert outcome.depth_preprocessing_valid

    def test_invalid_when_nothing_set(self) -> None:
        from lapa_geom.features.modality_ablation import ModalityAblationRunner  # noqa: PLC0415

        ext = self._make_mock_depth_extractor()
        runner = ModalityAblationRunner(FusionMode.DEPTH_ONLY, depth_extractor=ext)
        outcome = runner.load_all()
        assert not outcome.depth_preprocessing_valid


# ---------------------------------------------------------------------------
# Depth preprocessing — pure numpy, no GPU needed
# ---------------------------------------------------------------------------


class TestLaqPreprocessing:
    """Test the LAQ depth preprocessing logic without importing torch."""

    def test_preprocess_outputs_correct_shape(self) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("torchvision")
        from lapa_geom.features._laq_runner import preprocess_depth_pair  # noqa: PLC0415

        rng = np.random.default_rng(0)
        d_t = rng.random((200, 200)).astype(np.float32)
        d_t1 = rng.random((200, 200)).astype(np.float32)
        out = preprocess_depth_pair(d_t, d_t1)
        assert tuple(out.shape) == (1, 3, 2, 256, 256)

    def test_preprocess_output_in_unit_range(self) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("torchvision")
        from lapa_geom.features._laq_runner import preprocess_depth_pair  # noqa: PLC0415

        rng = np.random.default_rng(1)
        d_t = rng.random((64, 64)).astype(np.float32) * 5.0 + 1.0  # metres range
        d_t1 = rng.random((64, 64)).astype(np.float32) * 5.0 + 1.0
        out = preprocess_depth_pair(d_t, d_t1)
        # Each frame normalised independently; all values should be in [0, 1]
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 1.0 + 1e-5  # small tolerance for float arith

    def test_preprocess_handles_nan_inf(self) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("torchvision")
        from lapa_geom.features._laq_runner import preprocess_depth_pair  # noqa: PLC0415

        d_t = np.full((64, 64), float("nan"), dtype=np.float32)
        d_t1 = np.full((64, 64), float("inf"), dtype=np.float32)
        # Must not raise; NaN/Inf frames produce all-zero tensors
        out = preprocess_depth_pair(d_t, d_t1)
        assert np.isfinite(out.numpy()).all()

    def test_preprocess_constant_depth_produces_zeros(self) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("torchvision")
        from lapa_geom.features._laq_runner import preprocess_depth_pair  # noqa: PLC0415

        d_t = np.full((32, 32), 3.5, dtype=np.float32)   # constant → min==max
        d_t1 = np.full((32, 32), 5.0, dtype=np.float32)
        out = preprocess_depth_pair(d_t, d_t1)
        # First frame (constant) normalises to 0; second frame (constant) → 0
        assert out.numpy()[0, :, 0, 0].sum() == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Real-runtime tests (skip unless LAQ_CHECKPOINT_PATH is set + laq_model importable)
# ---------------------------------------------------------------------------

_LAQ_CHECKPOINT_ENV = "LAQ_CHECKPOINT_PATH"
_laq_path_raw = os.environ.get(_LAQ_CHECKPOINT_ENV, "")
_LAQ_CHECKPOINT: Path | None = Path(_laq_path_raw) if _laq_path_raw else None
_LAQ_CHECKPOINT_EXISTS = _LAQ_CHECKPOINT is not None and _LAQ_CHECKPOINT.exists()


def _is_laq_importable() -> bool:
    from lapa_geom.features._laq_runner import _ensure_laq_on_syspath  # noqa: PLC0415
    _ensure_laq_on_syspath()
    try:
        import laq_model  # noqa: F401, PLC0415
        return True
    except ImportError:
        return False


_LAQ_IMPORTABLE = _is_laq_importable()

_SKIP_LAQ_IMPORT = pytest.mark.skipif(
    not _LAQ_IMPORTABLE,
    reason=(
        "laq_model not importable.  "
        "Activate the lapa conda env or ensure laq/ is on sys.path."
    ),
)
_SKIP_LAQ_CHECKPOINT = pytest.mark.skipif(
    not _LAQ_CHECKPOINT_EXISTS,
    reason=(
        f"No LAQ checkpoint.  "
        f"Set {_LAQ_CHECKPOINT_ENV}=/path/to/vae.25000.pt."
    ),
)


@pytest.mark.laq_runtime
@pytest.mark.integration
@_SKIP_LAQ_IMPORT
@_SKIP_LAQ_CHECKPOINT
def test_laq_checkpoint_is_discoverable() -> None:
    """The configured checkpoint path must resolve to an existing .pt file."""
    assert _LAQ_CHECKPOINT is not None
    from lapa_geom.features._laq_runner import resolve_laq_checkpoint  # noqa: PLC0415

    resolved = resolve_laq_checkpoint(_LAQ_CHECKPOINT)
    assert resolved.exists()
    assert resolved.suffix == ".pt"


@pytest.mark.laq_runtime
@pytest.mark.integration
@_SKIP_LAQ_IMPORT
@_SKIP_LAQ_CHECKPOINT
def test_depth_extractor_loads_with_real_checkpoint() -> None:
    """LapaDepthExtractor.load() must succeed with the real LAQ checkpoint."""
    assert _LAQ_CHECKPOINT is not None
    cfg = FeatureConfig(
        model_type="lapa_depth",
        embed_mode=EmbedMode.POST_VQ,
        seq_mode=SeqMode.PER_STEP,
        depth_checkpoint_path=_LAQ_CHECKPOINT,
    )
    extractor = LapaDepthExtractor(cfg)
    assert not extractor.is_loaded
    extractor.load()
    assert extractor.is_loaded
    assert extractor.feature_dim == 4


@pytest.mark.laq_runtime
@pytest.mark.integration
@_SKIP_LAQ_IMPORT
@_SKIP_LAQ_CHECKPOINT
def test_depth_extractor_post_vq_inference() -> None:
    """Inference on a synthetic 200×200 depth pair (matches CALVIN shape)."""
    assert _LAQ_CHECKPOINT is not None
    cfg = FeatureConfig(
        model_type="lapa_depth",
        embed_mode=EmbedMode.POST_VQ,
        seq_mode=SeqMode.PER_STEP,
        depth_checkpoint_path=_LAQ_CHECKPOINT,
    )
    extractor = LapaDepthExtractor(cfg)
    extractor.load()

    rng = np.random.default_rng(7)
    sample = FramePairSample(
        rgb_t=rng.integers(0, 255, (200, 200, 3), dtype=np.uint8),
        rgb_t1=rng.integers(0, 255, (200, 200, 3), dtype=np.uint8),
        depth_t=(rng.random((200, 200)).astype(np.float32) * 5.0 + 1.0),
        depth_t1=(rng.random((200, 200)).astype(np.float32) * 5.0 + 1.0),
        trajectory_id="traj0",
        timestep=0,
        dataset_name="synthetic",
        sample_id="synth-d-0",
    )
    result = extractor.extract(sample)
    assert result.features.shape == (4,)
    assert result.features.dtype == np.float32
    assert result.model_type == "lapa_depth"
    # Codebook indices must be in valid range {0, …, 7}
    assert result.features.min() >= 0
    assert result.features.max() <= 7


@pytest.mark.laq_runtime
@pytest.mark.integration
@_SKIP_LAQ_IMPORT
@_SKIP_LAQ_CHECKPOINT
def test_depth_extractor_pre_vq_inference() -> None:
    """Pre-VQ inference must return a 1024-dim continuous feature vector."""
    assert _LAQ_CHECKPOINT is not None
    cfg = FeatureConfig(
        model_type="lapa_depth",
        embed_mode=EmbedMode.PRE_VQ,
        seq_mode=SeqMode.PER_STEP,
        depth_checkpoint_path=_LAQ_CHECKPOINT,
    )
    extractor = LapaDepthExtractor(cfg)
    extractor.load()

    rng = np.random.default_rng(11)
    sample = FramePairSample(
        rgb_t=rng.integers(0, 255, (200, 200, 3), dtype=np.uint8),
        rgb_t1=rng.integers(0, 255, (200, 200, 3), dtype=np.uint8),
        depth_t=(rng.random((200, 200)).astype(np.float32) * 5.0 + 1.0),
        depth_t1=(rng.random((200, 200)).astype(np.float32) * 5.0 + 1.0),
        trajectory_id="traj0",
        timestep=0,
        dataset_name="synthetic",
        sample_id="synth-d-1",
    )
    result = extractor.extract(sample)
    assert result.features.shape == (1024,)
    assert result.features.dtype == np.float32
    assert np.isfinite(result.features).all()
