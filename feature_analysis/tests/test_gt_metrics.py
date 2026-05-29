"""Tests for GroundTruthComputer — metric computation logic.

All tests use synthetic numpy arrays.  No real dataset installation is required.

Coverage:
  - _center_crop helper
  - _apply_depth_mask helper
  - Translation magnitude (zero, axis-aligned, 3-D, mm conversion)
  - Gripper displacement (zero, opening, closing, mm conversion, signed)
  - Depth change magnitude (full frame, centre crop, NaN masking, zero masking)
  - Missing-modality behaviour (strict vs permissive)
  - GroundTruthMetrics schema construction and field invariants
  - GroundTruthComputer.from_config classmethod
  - compute() integration with full sample
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from lapa_geom.config import MetricConfig, RegionMode
from lapa_geom.data.sample import FramePairSample
from lapa_geom.metrics.gt_computer import (
    GroundTruthComputer,
    GroundTruthMetrics,
    _apply_depth_mask,
    _center_crop,
    _rgb_to_grayscale,
)


# ---------------------------------------------------------------------------
# Shared sample builders
# ---------------------------------------------------------------------------


def _make_rgb(h: int = 60, w: int = 80, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _make_depth(h: int = 60, w: int = 80, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((h, w)).astype(np.float32)


def _make_robot_obs(
    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    gripper: float = 0.05,
) -> np.ndarray:
    """Build a 15-element robot_obs vector with specified xyz and gripper."""
    obs = np.zeros(15, dtype=np.float64)
    obs[0], obs[1], obs[2] = xyz
    obs[6] = gripper
    return obs


def _minimal_sample(
    *,
    robot_obs_t: np.ndarray | None = None,
    robot_obs_t1: np.ndarray | None = None,
    depth_t: np.ndarray | None = None,
    depth_t1: np.ndarray | None = None,
    rgb_t: np.ndarray | None = None,
    rgb_t1: np.ndarray | None = None,
) -> FramePairSample:
    """Build a FramePairSample with sensible defaults for unspecified fields."""
    h, w = 60, 80
    return FramePairSample(
        rgb_t=rgb_t if rgb_t is not None else _make_rgb(h, w, seed=0),
        rgb_t1=rgb_t1 if rgb_t1 is not None else _make_rgb(h, w, seed=1),
        depth_t=depth_t,
        depth_t1=depth_t1,
        robot_obs_t=robot_obs_t,
        robot_obs_t1=robot_obs_t1,
        trajectory_id="traj0",
        timestep=0,
        dataset_name="test",
        sample_id="test__traj0__t000000",
    )


# ---------------------------------------------------------------------------
# _center_crop helper
# ---------------------------------------------------------------------------


class TestCenterCrop:
    def test_2d_output_shape(self) -> None:
        arr = np.zeros((100, 120), dtype=np.float32)
        out = _center_crop(arr, 40)
        assert out.shape == (40, 40)

    def test_3d_output_shape(self) -> None:
        arr = np.zeros((100, 120, 3), dtype=np.uint8)
        out = _center_crop(arr, 50)
        assert out.shape == (50, 50, 3)

    def test_centred_correctly(self) -> None:
        """The crop should contain the central element of a known array."""
        arr = np.arange(100).reshape(10, 10)
        # Centre pixel of a 10×10 array is at (5, 5) (after 0-indexing).
        # A 4×4 crop centred at (5, 5) covers rows 3-6, cols 3-6.
        out = _center_crop(arr, 4)
        assert out[0, 0] == arr[3, 3]
        assert out[3, 3] == arr[6, 6]

    def test_exact_fit(self) -> None:
        """crop_size equal to both spatial dimensions returns the whole array."""
        arr = np.ones((8, 8), dtype=np.float32)
        out = _center_crop(arr, 8)
        np.testing.assert_array_equal(out, arr)

    def test_too_large_raises(self) -> None:
        arr = np.zeros((30, 40))
        with pytest.raises(ValueError, match="crop_size"):
            _center_crop(arr, 50)

    def test_exceeds_height_only_raises(self) -> None:
        arr = np.zeros((10, 100))
        with pytest.raises(ValueError, match="crop_size"):
            _center_crop(arr, 20)

    def test_exceeds_width_only_raises(self) -> None:
        arr = np.zeros((100, 10))
        with pytest.raises(ValueError, match="crop_size"):
            _center_crop(arr, 20)


# ---------------------------------------------------------------------------
# _apply_depth_mask helper
# ---------------------------------------------------------------------------


class TestApplyDepthMask:
    def test_no_masking_returns_all_values(self) -> None:
        diff = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        valid = _apply_depth_mask(diff, ignore_nan_inf=False, ignore_zero_depth=False)
        np.testing.assert_array_equal(valid, diff)

    def test_nan_masking(self) -> None:
        diff = np.array([1.0, np.nan, 3.0], dtype=np.float32)
        valid = _apply_depth_mask(diff, ignore_nan_inf=True, ignore_zero_depth=False)
        np.testing.assert_array_equal(valid, np.array([1.0, 3.0], dtype=np.float32))

    def test_inf_masking(self) -> None:
        diff = np.array([1.0, np.inf, 3.0], dtype=np.float32)
        valid = _apply_depth_mask(diff, ignore_nan_inf=True, ignore_zero_depth=False)
        np.testing.assert_array_equal(valid, np.array([1.0, 3.0], dtype=np.float32))

    def test_zero_depth_masking(self) -> None:
        diff = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        d_t = np.array([1.0, 0.0, 1.0], dtype=np.float32)
        d_t1 = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        valid = _apply_depth_mask(
            diff,
            ignore_nan_inf=False,
            ignore_zero_depth=True,
            depth_t=d_t,
            depth_t1=d_t1,
        )
        # Pixel at index 1 should be masked (depth_t is 0).
        np.testing.assert_array_equal(valid, np.array([1.0, 3.0], dtype=np.float32))

    def test_zero_depth_masking_requires_depth_arrays(self) -> None:
        diff = np.array([1.0, 2.0], dtype=np.float32)
        with pytest.raises(ValueError, match="ignore_zero_depth"):
            _apply_depth_mask(diff, ignore_nan_inf=False, ignore_zero_depth=True)

    def test_combined_masking(self) -> None:
        diff = np.array([1.0, np.nan, 3.0, 4.0], dtype=np.float32)
        d_t = np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32)
        d_t1 = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        valid = _apply_depth_mask(
            diff,
            ignore_nan_inf=True,
            ignore_zero_depth=True,
            depth_t=d_t,
            depth_t1=d_t1,
        )
        # Index 1: NaN masked; index 2: zero depth masked.
        np.testing.assert_array_equal(valid, np.array([1.0, 4.0], dtype=np.float32))

    def test_all_masked_returns_empty(self) -> None:
        diff = np.array([np.nan, np.inf], dtype=np.float32)
        valid = _apply_depth_mask(diff, ignore_nan_inf=True, ignore_zero_depth=False)
        assert valid.size == 0


# ---------------------------------------------------------------------------
# Translation magnitude
# ---------------------------------------------------------------------------


class TestTranslationMagnitude:
    def test_zero_translation(self) -> None:
        obs = _make_robot_obs(xyz=(1.0, 2.0, 3.0))
        s = _minimal_sample(robot_obs_t=obs, robot_obs_t1=obs.copy())
        computer = GroundTruthComputer(compute_gripper=False, compute_depth_change=False)
        m = computer.compute(s)
        assert m.translation_mag_m == pytest.approx(0.0, abs=1e-9)
        assert m.translation_mag_mm == pytest.approx(0.0, abs=1e-6)

    def test_axis_aligned_x(self) -> None:
        obs_t = _make_robot_obs(xyz=(0.0, 0.0, 0.0))
        obs_t1 = _make_robot_obs(xyz=(0.3, 0.0, 0.0))
        s = _minimal_sample(robot_obs_t=obs_t, robot_obs_t1=obs_t1)
        computer = GroundTruthComputer(compute_gripper=False, compute_depth_change=False)
        m = computer.compute(s)
        assert m.translation_mag_m == pytest.approx(0.3, rel=1e-6)
        assert m.translation_mag_mm == pytest.approx(300.0, rel=1e-6)

    def test_axis_aligned_z(self) -> None:
        obs_t = _make_robot_obs(xyz=(0.0, 0.0, 0.0))
        obs_t1 = _make_robot_obs(xyz=(0.0, 0.0, 0.05))
        s = _minimal_sample(robot_obs_t=obs_t, robot_obs_t1=obs_t1)
        computer = GroundTruthComputer(compute_gripper=False, compute_depth_change=False)
        m = computer.compute(s)
        assert m.translation_mag_m == pytest.approx(0.05, rel=1e-6)

    def test_nontrivial_3d_translation(self) -> None:
        """Known 3-D case: delta = (3, 4, 0) -> mag = 5."""
        obs_t = _make_robot_obs(xyz=(0.0, 0.0, 0.0))
        obs_t1 = _make_robot_obs(xyz=(3.0, 4.0, 0.0))
        s = _minimal_sample(robot_obs_t=obs_t, robot_obs_t1=obs_t1)
        computer = GroundTruthComputer(compute_gripper=False, compute_depth_change=False)
        m = computer.compute(s)
        assert m.translation_mag_m == pytest.approx(5.0, rel=1e-6)

    def test_mm_is_consistent_with_m(self) -> None:
        obs_t = _make_robot_obs(xyz=(0.0, 0.0, 0.0))
        obs_t1 = _make_robot_obs(xyz=(0.123, 0.0, 0.0))
        s = _minimal_sample(robot_obs_t=obs_t, robot_obs_t1=obs_t1)
        computer = GroundTruthComputer(compute_gripper=False, compute_depth_change=False)
        m = computer.compute(s)
        assert m.translation_mag_mm == pytest.approx(m.translation_mag_m * 1000.0, rel=1e-9)

    def test_z_translation_delta_sign_positive(self) -> None:
        """Moving up in Z gives a positive z_translation_delta."""
        obs_t = _make_robot_obs(xyz=(0.0, 0.0, 0.1))
        obs_t1 = _make_robot_obs(xyz=(0.0, 0.0, 0.15))
        s = _minimal_sample(robot_obs_t=obs_t, robot_obs_t1=obs_t1)
        computer = GroundTruthComputer(compute_gripper=False, compute_depth_change=False)
        m = computer.compute(s)
        assert m.z_translation_delta == pytest.approx(0.05, rel=1e-6)
        assert m.z_translation_delta > 0

    def test_z_translation_delta_sign_negative(self) -> None:
        obs_t = _make_robot_obs(xyz=(0.0, 0.0, 0.2))
        obs_t1 = _make_robot_obs(xyz=(0.0, 0.0, 0.1))
        s = _minimal_sample(robot_obs_t=obs_t, robot_obs_t1=obs_t1)
        computer = GroundTruthComputer(compute_gripper=False, compute_depth_change=False)
        m = computer.compute(s)
        assert m.z_translation_delta == pytest.approx(-0.1, rel=1e-6)
        assert m.z_translation_delta < 0

    def test_too_few_obs_elements_raises(self) -> None:
        obs_short = np.array([0.1, 0.2], dtype=np.float64)  # only 2 elements
        s = _minimal_sample(robot_obs_t=obs_short, robot_obs_t1=obs_short.copy())
        computer = GroundTruthComputer(compute_gripper=False, compute_depth_change=False)
        with pytest.raises(ValueError, match="3 elements"):
            computer.compute(s)


# ---------------------------------------------------------------------------
# Gripper displacement
# ---------------------------------------------------------------------------


class TestGripperDisplacement:
    def test_zero_delta(self) -> None:
        obs = _make_robot_obs(gripper=0.08)
        s = _minimal_sample(robot_obs_t=obs, robot_obs_t1=obs.copy())
        computer = GroundTruthComputer(compute_translation=False, compute_depth_change=False)
        m = computer.compute(s)
        assert m.gripper_disp_m == pytest.approx(0.0, abs=1e-9)
        assert m.gripper_disp_mm == pytest.approx(0.0, abs=1e-6)
        assert m.gripper_delta_signed == pytest.approx(0.0, abs=1e-9)

    def test_opening_positive(self) -> None:
        """Gripper opening: delta > 0."""
        obs_t = _make_robot_obs(gripper=0.02)
        obs_t1 = _make_robot_obs(gripper=0.07)
        s = _minimal_sample(robot_obs_t=obs_t, robot_obs_t1=obs_t1)
        computer = GroundTruthComputer(compute_translation=False, compute_depth_change=False)
        m = computer.compute(s)
        assert m.gripper_disp_m == pytest.approx(0.05, rel=1e-6)
        assert m.gripper_delta_signed == pytest.approx(0.05, rel=1e-6)
        assert m.gripper_delta_signed > 0

    def test_closing_negative_signed(self) -> None:
        """Gripper closing: signed delta < 0, disp_m still positive."""
        obs_t = _make_robot_obs(gripper=0.09)
        obs_t1 = _make_robot_obs(gripper=0.03)
        s = _minimal_sample(robot_obs_t=obs_t, robot_obs_t1=obs_t1)
        computer = GroundTruthComputer(compute_translation=False, compute_depth_change=False)
        m = computer.compute(s)
        assert m.gripper_disp_m == pytest.approx(0.06, rel=1e-6)
        assert m.gripper_delta_signed == pytest.approx(-0.06, rel=1e-6)
        assert m.gripper_delta_signed < 0

    def test_mm_conversion(self) -> None:
        obs_t = _make_robot_obs(gripper=0.0)
        obs_t1 = _make_robot_obs(gripper=0.075)
        s = _minimal_sample(robot_obs_t=obs_t, robot_obs_t1=obs_t1)
        computer = GroundTruthComputer(compute_translation=False, compute_depth_change=False)
        m = computer.compute(s)
        assert m.gripper_disp_mm == pytest.approx(75.0, rel=1e-6)
        assert m.gripper_disp_mm == pytest.approx(m.gripper_disp_m * 1000.0, rel=1e-9)

    def test_too_few_obs_elements_raises(self) -> None:
        obs_short = np.zeros(5, dtype=np.float64)  # fewer than 7 elements
        s = _minimal_sample(robot_obs_t=obs_short, robot_obs_t1=obs_short.copy())
        computer = GroundTruthComputer(compute_translation=False, compute_depth_change=False)
        with pytest.raises(ValueError, match="7 elements"):
            computer.compute(s)


# ---------------------------------------------------------------------------
# Depth change magnitude
# ---------------------------------------------------------------------------


class TestDepthChangeMagnitude:
    def test_identical_depth_gives_zero(self) -> None:
        d = _make_depth(60, 80, seed=7)
        s = _minimal_sample(depth_t=d, depth_t1=d.copy())
        computer = GroundTruthComputer(
            compute_translation=False, compute_gripper=False
        )
        m = computer.compute(s)
        assert m.depth_change_mag == pytest.approx(0.0, abs=1e-7)

    def test_constant_offset_full_frame(self) -> None:
        """If every pixel changes by exactly 0.5, the mean abs diff is 0.5."""
        d_t = np.zeros((50, 60), dtype=np.float32)
        d_t1 = np.full((50, 60), 0.5, dtype=np.float32)
        s = _minimal_sample(depth_t=d_t, depth_t1=d_t1)
        computer = GroundTruthComputer(
            compute_translation=False, compute_gripper=False
        )
        m = computer.compute(s)
        assert m.depth_change_mag == pytest.approx(0.5, rel=1e-6)

    def test_known_answer_mixed_values(self) -> None:
        """Manual calculation: mean(|[1,2,3] - [0,0,0]|) = mean([1,2,3]) = 2."""
        d_t = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        d_t1 = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        s = _minimal_sample(depth_t=d_t, depth_t1=d_t1)
        computer = GroundTruthComputer(
            compute_translation=False, compute_gripper=False
        )
        m = computer.compute(s)
        assert m.depth_change_mag == pytest.approx(2.0, rel=1e-6)

    def test_depth_change_unit_is_native(self) -> None:
        d = _make_depth()
        s = _minimal_sample(depth_t=d, depth_t1=d.copy())
        computer = GroundTruthComputer(
            compute_translation=False, compute_gripper=False
        )
        m = computer.compute(s)
        assert m.depth_change_unit == "native"

    def test_centre_crop_mode(self) -> None:
        """Centre crop must only use the central region.

        Strategy: set outer pixels to a large value and inner pixels to 0;
        the full-frame mean should differ from the centre-crop mean.
        """
        h, w = 60, 80
        d_t = np.zeros((h, w), dtype=np.float32)
        d_t1 = np.zeros((h, w), dtype=np.float32)
        # Make outer pixels have a large delta.
        d_t1[:] = 1000.0
        # Set centre (20×20) to a known, small delta.
        cy, cx = h // 2, w // 2
        crop = 20
        y0, x0 = cy - crop // 2, cx - crop // 2
        d_t1[y0 : y0 + crop, x0 : x0 + crop] = 0.1
        s = _minimal_sample(depth_t=d_t, depth_t1=d_t1)
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            depth_region=RegionMode.CENTER_CROP,
            depth_center_crop_size=crop,
        )
        m = computer.compute(s)
        assert m.depth_change_mag == pytest.approx(0.1, rel=1e-5)

    def test_nan_masking(self) -> None:
        """NaN pixels should be excluded from the mean."""
        d_t = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        d_t1 = np.array([[1.0, np.nan, 1.0]], dtype=np.float32)
        s = _minimal_sample(depth_t=d_t, depth_t1=d_t1)
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            ignore_nan_inf_depth=True,
        )
        m = computer.compute(s)
        # mean(|[1, 1]|) = 1.0 (nan excluded)
        assert m.depth_change_mag == pytest.approx(1.0, rel=1e-6)

    def test_zero_depth_masking(self) -> None:
        """Zero-depth pixels should be excluded when ignore_zero_depth=True."""
        d_t = np.array([[0.0, 1.0, 1.0]], dtype=np.float32)   # pixel 0 is zero
        d_t1 = np.array([[0.5, 0.0, 2.0]], dtype=np.float32)  # pixel 1 dest is zero
        s = _minimal_sample(depth_t=d_t, depth_t1=d_t1)
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            ignore_nan_inf_depth=False,
            ignore_zero_depth=True,
        )
        m = computer.compute(s)
        # Only pixel 2 survives (d_t=1, d_t1=2 -> diff=1.0).
        assert m.depth_change_mag == pytest.approx(1.0, rel=1e-6)

    def test_all_nan_raises(self) -> None:
        d_t = np.full((4, 4), np.nan, dtype=np.float32)
        d_t1 = np.full((4, 4), np.nan, dtype=np.float32)
        s = _minimal_sample(depth_t=d_t, depth_t1=d_t1)
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            ignore_nan_inf_depth=True,
        )
        with pytest.raises(ValueError, match="No valid pixels"):
            computer.compute(s)

    def test_crop_size_not_set_raises(self) -> None:
        d = _make_depth()
        s = _minimal_sample(depth_t=d, depth_t1=d.copy())
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            depth_region=RegionMode.CENTER_CROP,
            # depth_center_crop_size intentionally not set
        )
        with pytest.raises(ValueError, match="depth_center_crop_size"):
            computer.compute(s)


# ---------------------------------------------------------------------------
# Missing modality behaviour
# ---------------------------------------------------------------------------


class TestMissingModalityBehavior:
    def test_strict_raises_when_robot_obs_absent(self) -> None:
        """strict=True (default): translation requires robot_obs; absent -> ValueError."""
        s = _minimal_sample()  # no robot_obs
        computer = GroundTruthComputer(
            compute_translation=True,
            compute_gripper=False,
            compute_depth_change=False,
            strict=True,
        )
        with pytest.raises(ValueError, match="robot_obs"):
            computer.compute(s)

    def test_strict_raises_when_depth_absent(self) -> None:
        obs = _make_robot_obs()
        s = _minimal_sample(robot_obs_t=obs, robot_obs_t1=obs.copy())
        # depth_t / depth_t1 not set
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            compute_depth_change=True,
            strict=True,
        )
        with pytest.raises(ValueError, match="depth"):
            computer.compute(s)

    def test_permissive_returns_none_when_robot_obs_absent(self) -> None:
        """strict=False: missing robot_obs returns None for translation."""
        s = _minimal_sample()
        computer = GroundTruthComputer(
            compute_translation=True,
            compute_gripper=True,
            compute_depth_change=False,
            strict=False,
        )
        m = computer.compute(s)
        assert m.translation_mag_m is None
        assert m.translation_mag_mm is None
        assert m.z_translation_delta is None
        assert m.gripper_disp_m is None

    def test_permissive_returns_none_when_depth_absent(self) -> None:
        obs = _make_robot_obs()
        s = _minimal_sample(robot_obs_t=obs, robot_obs_t1=obs.copy())
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            compute_depth_change=True,
            strict=False,
        )
        m = computer.compute(s)
        assert m.depth_change_mag is None

    def test_disabled_metrics_never_raise(self) -> None:
        """All metrics disabled: compute() must return empty result for any sample."""
        s = _minimal_sample()  # no robot_obs, no depth
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            compute_depth_change=False,
            compute_optical_flow=False,
        )
        m = computer.compute(s)
        assert isinstance(m, GroundTruthMetrics)
        assert m.translation_mag_m is None
        assert m.gripper_disp_m is None
        assert m.depth_change_mag is None
        assert m.optical_flow_mag is None

    def test_gripper_strict_requires_7_elements(self) -> None:
        obs_short = np.zeros(3, dtype=np.float64)
        s = _minimal_sample(robot_obs_t=obs_short, robot_obs_t1=obs_short.copy())
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=True,
            compute_depth_change=False,
        )
        with pytest.raises(ValueError, match="7 elements"):
            computer.compute(s)


# ---------------------------------------------------------------------------
# GroundTruthMetrics schema
# ---------------------------------------------------------------------------


class TestGroundTruthMetricsSchema:
    def test_minimal_construction(self) -> None:
        m = GroundTruthMetrics(sample_id="s1", dataset_name="calvin")
        assert m.sample_id == "s1"
        assert m.dataset_name == "calvin"

    def test_all_metric_fields_default_to_none(self) -> None:
        m = GroundTruthMetrics(sample_id="s2", dataset_name="calvin")
        assert m.translation_mag_m is None
        assert m.translation_mag_mm is None
        assert m.z_translation_delta is None
        assert m.gripper_disp_m is None
        assert m.gripper_disp_mm is None
        assert m.gripper_delta_signed is None
        assert m.depth_change_mag is None
        assert m.optical_flow_mag is None

    def test_depth_change_unit_default(self) -> None:
        m = GroundTruthMetrics(sample_id="s3", dataset_name="test")
        assert m.depth_change_unit == "native"

    def test_metadata_default_empty(self) -> None:
        m = GroundTruthMetrics(sample_id="s4", dataset_name="test")
        assert m.metadata == {}

    def test_explicit_metric_values(self) -> None:
        m = GroundTruthMetrics(
            sample_id="s5",
            dataset_name="test",
            translation_mag_m=0.042,
            translation_mag_mm=42.0,
            gripper_disp_m=0.01,
            depth_change_mag=0.003,
        )
        assert m.translation_mag_m == pytest.approx(0.042)
        assert m.translation_mag_mm == pytest.approx(42.0)
        assert m.gripper_disp_m == pytest.approx(0.01)
        assert m.depth_change_mag == pytest.approx(0.003)
        assert m.gripper_disp_mm is None  # not set

    def test_json_roundtrip(self) -> None:
        m = GroundTruthMetrics(
            sample_id="s6",
            dataset_name="test",
            translation_mag_m=0.1,
            translation_mag_mm=100.0,
        )
        restored = GroundTruthMetrics.model_validate_json(m.model_dump_json())
        assert restored.sample_id == "s6"
        assert restored.translation_mag_m == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# from_config classmethod
# ---------------------------------------------------------------------------


class TestFromConfig:
    def test_from_config_enables_correct_flags(self) -> None:
        cfg = MetricConfig(
            compute_translation=True,
            compute_gripper=False,
            compute_depth_change=True,
            compute_optical_flow=False,
        )
        computer = GroundTruthComputer.from_config(cfg)
        assert computer.compute_translation is True
        assert computer.compute_gripper is False
        assert computer.compute_depth_change is True
        assert computer.compute_optical_flow is False

    def test_from_config_passes_depth_region(self) -> None:
        cfg = MetricConfig(
            depth_region=RegionMode.CENTER_CROP,
            depth_center_crop_size=32,
        )
        computer = GroundTruthComputer.from_config(cfg)
        assert computer.depth_region == RegionMode.CENTER_CROP
        assert computer.depth_center_crop_size == 32

    def test_from_config_strict_kwarg(self) -> None:
        cfg = MetricConfig()
        computer = GroundTruthComputer.from_config(cfg, strict=False)
        assert computer.strict is False

    def test_from_config_default_strict_is_true(self) -> None:
        cfg = MetricConfig()
        computer = GroundTruthComputer.from_config(cfg)
        assert computer.strict is True


# ---------------------------------------------------------------------------
# compute() integration test with a full sample
# ---------------------------------------------------------------------------


class TestComputeIntegration:
    def _make_full_sample(self) -> FramePairSample:
        obs_t = _make_robot_obs(xyz=(0.1, 0.2, 0.3), gripper=0.04)
        obs_t1 = _make_robot_obs(xyz=(0.4, 0.6, 0.3), gripper=0.09)
        d = _make_depth(60, 80, seed=11)
        d2 = d + 0.02  # uniform depth shift
        return _minimal_sample(
            robot_obs_t=obs_t,
            robot_obs_t1=obs_t1,
            depth_t=d,
            depth_t1=d2,
        )

    def test_all_primary_metrics_populated(self) -> None:
        s = self._make_full_sample()
        computer = GroundTruthComputer(
            compute_translation=True,
            compute_gripper=True,
            compute_depth_change=True,
            compute_optical_flow=False,
        )
        m = computer.compute(s)
        assert m.translation_mag_m is not None
        assert m.translation_mag_mm is not None
        assert m.z_translation_delta is not None
        assert m.gripper_disp_m is not None
        assert m.gripper_disp_mm is not None
        assert m.gripper_delta_signed is not None
        assert m.depth_change_mag is not None

    def test_translation_value_correct(self) -> None:
        """delta_xyz = (0.3, 0.4, 0) -> mag = 0.5."""
        s = self._make_full_sample()
        computer = GroundTruthComputer(compute_gripper=False, compute_depth_change=False)
        m = computer.compute(s)
        assert m.translation_mag_m == pytest.approx(0.5, rel=1e-6)
        assert m.translation_mag_mm == pytest.approx(500.0, rel=1e-6)

    def test_gripper_value_correct(self) -> None:
        """|0.09 - 0.04| = 0.05 m = 50 mm."""
        s = self._make_full_sample()
        computer = GroundTruthComputer(compute_translation=False, compute_depth_change=False)
        m = computer.compute(s)
        assert m.gripper_disp_m == pytest.approx(0.05, rel=1e-6)
        assert m.gripper_disp_mm == pytest.approx(50.0, rel=1e-6)

    def test_depth_change_value_correct(self) -> None:
        """Uniform depth shift of 0.02 -> mean abs diff = 0.02."""
        s = self._make_full_sample()
        computer = GroundTruthComputer(compute_translation=False, compute_gripper=False)
        m = computer.compute(s)
        assert m.depth_change_mag == pytest.approx(0.02, rel=1e-5)

    def test_sample_id_and_dataset_name_copied(self) -> None:
        s = self._make_full_sample()
        computer = GroundTruthComputer(
            compute_translation=False, compute_gripper=False, compute_depth_change=False
        )
        m = computer.compute(s)
        assert m.sample_id == s.sample_id
        assert m.dataset_name == s.dataset_name
