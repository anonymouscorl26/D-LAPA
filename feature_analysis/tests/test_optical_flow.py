"""Tests for optical flow helpers and their integration with GroundTruthComputer.

All tests use synthetic images only.  No dataset installation is required.
OpenCV (cv2) is a hard requirement for these tests; they are skipped if it is
not installed.

Coverage:
  - _rgb_to_grayscale: output shape, dtype, value range, luminance formula
  - _compute_farneback_flow: output shapes, near-zero on identical images,
                              nonzero on shifted pattern
  - _mean_flow_magnitude: known u/v arrays, zero field, non-zero field
  - GroundTruthComputer.compute with compute_optical_flow=True:
      - identical frames -> near-zero magnitude
      - shifted pattern -> nonzero magnitude
      - centre-crop mode
      - grayscale vs single-channel path
      - unsupported flow_method raises ValueError
"""

from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2", reason="OpenCV (cv2) is required for flow tests")

from lapa_geom.config import FlowMethod, RegionMode
from lapa_geom.data.sample import FramePairSample
from lapa_geom.metrics.gt_computer import (
    GroundTruthComputer,
    _compute_farneback_flow,
    _mean_flow_magnitude,
    _rgb_to_grayscale,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_rgb(h: int, w: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _make_gray(h: int, w: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w), dtype=np.uint8)


def _shifted_rgb(rgb: np.ndarray, shift_x: int) -> np.ndarray:
    """Return a copy of `rgb` shifted right by `shift_x` pixels (wrapping)."""
    return np.roll(rgb, shift_x, axis=1)


def _make_sample(
    rgb_t: np.ndarray,
    rgb_t1: np.ndarray,
) -> FramePairSample:
    return FramePairSample(
        rgb_t=rgb_t,
        rgb_t1=rgb_t1,
        trajectory_id="traj0",
        timestep=0,
        dataset_name="test",
        sample_id="flow_test",
    )


# ---------------------------------------------------------------------------
# _rgb_to_grayscale
# ---------------------------------------------------------------------------


class TestRgbToGrayscale:
    def test_output_shape_2d(self) -> None:
        rgb = _make_rgb(48, 64)
        gray = _rgb_to_grayscale(rgb)
        assert gray.shape == (48, 64)

    def test_output_dtype_uint8(self) -> None:
        rgb = _make_rgb(48, 64)
        gray = _rgb_to_grayscale(rgb)
        assert gray.dtype == np.uint8

    def test_value_range(self) -> None:
        rgb = _make_rgb(100, 100)
        gray = _rgb_to_grayscale(rgb)
        assert gray.min() >= 0
        assert gray.max() <= 255

    def test_pure_red_pixel(self) -> None:
        """A pure-red pixel (255, 0, 0) should give Y ≈ 0.2989 * 255 ≈ 76."""
        rgb = np.array([[[255, 0, 0]]], dtype=np.uint8)
        gray = _rgb_to_grayscale(rgb)
        expected = int(round(0.2989 * 255))
        assert abs(int(gray[0, 0]) - expected) <= 1

    def test_pure_green_pixel(self) -> None:
        """Pure-green pixel (0, 255, 0) -> Y ≈ 0.5870 * 255 ≈ 150."""
        rgb = np.array([[[0, 255, 0]]], dtype=np.uint8)
        gray = _rgb_to_grayscale(rgb)
        expected = int(round(0.5870 * 255))
        assert abs(int(gray[0, 0]) - expected) <= 1

    def test_pure_blue_pixel(self) -> None:
        """Pure-blue pixel (0, 0, 255) -> Y ≈ 0.1140 * 255 ≈ 29."""
        rgb = np.array([[[0, 0, 255]]], dtype=np.uint8)
        gray = _rgb_to_grayscale(rgb)
        expected = int(round(0.1140 * 255))
        assert abs(int(gray[0, 0]) - expected) <= 1

    def test_white_pixel_is_near_255(self) -> None:
        """Pure-white pixel: BT.601 coefficients sum to 0.9999, so result is 254 or 255."""
        rgb = np.array([[[255, 255, 255]]], dtype=np.uint8)
        gray = _rgb_to_grayscale(rgb)
        assert gray[0, 0] >= 254, f"Expected white pixel >= 254, got {gray[0, 0]}"

    def test_black_pixel_is_0(self) -> None:
        rgb = np.array([[[0, 0, 0]]], dtype=np.uint8)
        gray = _rgb_to_grayscale(rgb)
        assert gray[0, 0] == 0

    def test_coefficients_sum_to_approximately_one(self) -> None:
        """0.2989 + 0.5870 + 0.1140 ≈ 0.9999 (per BT.601 spec)."""
        assert abs(0.2989 + 0.5870 + 0.1140 - 1.0) < 0.001


# ---------------------------------------------------------------------------
# _compute_farneback_flow
# ---------------------------------------------------------------------------


class TestComputeFlowFarneback:
    def test_output_shapes(self) -> None:
        gray = _make_gray(64, 80)
        u, v = _compute_farneback_flow(gray, gray)
        assert u.shape == (64, 80)
        assert v.shape == (64, 80)

    def test_output_dtype_float32(self) -> None:
        gray = _make_gray(64, 80)
        u, v = _compute_farneback_flow(gray, gray)
        assert u.dtype == np.float32
        assert v.dtype == np.float32

    def test_identical_images_near_zero(self) -> None:
        """Farnebäck flow between identical images must be (near) zero everywhere."""
        gray = _make_gray(128, 128, seed=42)
        u, v = _compute_farneback_flow(gray, gray)
        mag = _mean_flow_magnitude(u, v)
        assert mag < 1e-3, f"Expected near-zero flow for identical images, got {mag:.6f}"

    def test_shifted_pattern_gives_nonzero_flow(self) -> None:
        """A horizontally shifted pattern should produce nonzero flow."""
        rng = np.random.default_rng(0)
        gray = rng.integers(0, 256, (128, 128), dtype=np.uint8)
        gray_shifted = np.roll(gray, 4, axis=1)  # shift 4 px right
        u, v = _compute_farneback_flow(gray, gray_shifted)
        mag = _mean_flow_magnitude(u, v)
        # Farnebäck won't perfectly recover the shift, but mean magnitude
        # must be well above zero.
        assert mag > 0.5, (
            f"Expected nonzero flow for 4-px shifted pattern, got {mag:.4f}"
        )

    def test_small_shift_produces_positive_u(self) -> None:
        """A rightward shift should produce predominantly positive u (x) flow."""
        rng = np.random.default_rng(7)
        # High-contrast pattern for better flow estimation.
        gray = rng.integers(0, 256, (64, 64), dtype=np.uint8)
        gray_shifted = np.roll(gray, 3, axis=1)
        u, v = _compute_farneback_flow(gray, gray_shifted)
        # Most of the interior (away from wrap-around boundary) should be > 0 in u.
        interior_u = u[5:-5, 5:-5]
        assert interior_u.mean() > 0, (
            f"Expected positive mean u-flow for rightward shift, got {interior_u.mean():.4f}"
        )

    def test_larger_shift_gives_larger_magnitude(self) -> None:
        """Flow magnitude should scale (roughly) with the shift amount."""
        rng = np.random.default_rng(99)
        gray = rng.integers(0, 256, (128, 128), dtype=np.uint8)
        u1, v1 = _compute_farneback_flow(gray, np.roll(gray, 2, axis=1))
        u5, v5 = _compute_farneback_flow(gray, np.roll(gray, 8, axis=1))
        mag1 = _mean_flow_magnitude(u1, v1)
        mag5 = _mean_flow_magnitude(u5, v5)
        assert mag5 > mag1, (
            f"Expected larger magnitude for larger shift. "
            f"shift=2 -> {mag1:.4f}, shift=8 -> {mag5:.4f}"
        )


# ---------------------------------------------------------------------------
# _mean_flow_magnitude
# ---------------------------------------------------------------------------


class TestMeanFlowMagnitude:
    def test_zero_field(self) -> None:
        u = np.zeros((50, 60), dtype=np.float32)
        v = np.zeros((50, 60), dtype=np.float32)
        assert _mean_flow_magnitude(u, v) == pytest.approx(0.0, abs=1e-9)

    def test_known_magnitude_pure_u(self) -> None:
        """Field with u=3, v=4 everywhere -> magnitude = 5 everywhere."""
        u = np.full((10, 10), 3.0, dtype=np.float32)
        v = np.full((10, 10), 4.0, dtype=np.float32)
        assert _mean_flow_magnitude(u, v) == pytest.approx(5.0, rel=1e-6)

    def test_known_magnitude_unit_vectors(self) -> None:
        """Unit x-vector (u=1, v=0) -> magnitude = 1."""
        u = np.ones((20, 20), dtype=np.float32)
        v = np.zeros((20, 20), dtype=np.float32)
        assert _mean_flow_magnitude(u, v) == pytest.approx(1.0, rel=1e-6)

    def test_returns_python_float(self) -> None:
        u = np.ones((5, 5), dtype=np.float32)
        v = np.zeros((5, 5), dtype=np.float32)
        result = _mean_flow_magnitude(u, v)
        assert isinstance(result, float)

    def test_mixed_magnitudes(self) -> None:
        """Manually verify: pixels (3,4) and (0,0) -> mean of (5, 0) = 2.5."""
        u = np.array([[3.0, 0.0]], dtype=np.float32)
        v = np.array([[4.0, 0.0]], dtype=np.float32)
        assert _mean_flow_magnitude(u, v) == pytest.approx(2.5, rel=1e-6)


# ---------------------------------------------------------------------------
# GroundTruthComputer with optical flow
# ---------------------------------------------------------------------------


class TestGroundTruthComputerFlow:
    def test_identical_frames_near_zero_flow(self) -> None:
        rgb = _make_rgb(64, 80, seed=5)
        s = _make_sample(rgb, rgb.copy())
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            compute_depth_change=False,
            compute_optical_flow=True,
            flow_use_grayscale=True,
        )
        m = computer.compute(s)
        assert m.optical_flow_mag is not None
        assert m.optical_flow_mag < 1e-3

    def test_shifted_pattern_nonzero_flow(self) -> None:
        rng = np.random.default_rng(3)
        rgb = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        rgb_shifted = _shifted_rgb(rgb, shift_x=5)
        s = _make_sample(rgb, rgb_shifted)
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            compute_depth_change=False,
            compute_optical_flow=True,
        )
        m = computer.compute(s)
        assert m.optical_flow_mag is not None
        assert m.optical_flow_mag > 0.5

    def test_flow_without_grayscale_uses_red_channel(self) -> None:
        """flow_use_grayscale=False must not raise; result must be numeric."""
        rgb = _make_rgb(64, 80, seed=2)
        rgb_shifted = _shifted_rgb(rgb, shift_x=3)
        s = _make_sample(rgb, rgb_shifted)
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            compute_depth_change=False,
            compute_optical_flow=True,
            flow_use_grayscale=False,
        )
        m = computer.compute(s)
        assert m.optical_flow_mag is not None
        assert isinstance(m.optical_flow_mag, float)
        assert m.optical_flow_mag >= 0.0

    def test_centre_crop_mode(self) -> None:
        """Flow with centre crop must not raise and must return a scalar."""
        rgb = _make_rgb(128, 128, seed=9)
        rgb_shifted = _shifted_rgb(rgb, shift_x=4)
        s = _make_sample(rgb, rgb_shifted)
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            compute_depth_change=False,
            compute_optical_flow=True,
            flow_region=RegionMode.CENTER_CROP,
            flow_center_crop_size=64,
        )
        m = computer.compute(s)
        assert m.optical_flow_mag is not None
        assert m.optical_flow_mag >= 0.0

    def test_centre_crop_not_set_raises(self) -> None:
        rgb = _make_rgb(64, 64)
        s = _make_sample(rgb, rgb.copy())
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            compute_depth_change=False,
            compute_optical_flow=True,
            flow_region=RegionMode.CENTER_CROP,
            # flow_center_crop_size intentionally not set
        )
        with pytest.raises(ValueError, match="flow_center_crop_size"):
            computer.compute(s)

    def test_crop_exceeds_frame_raises(self) -> None:
        rgb = _make_rgb(32, 32)
        s = _make_sample(rgb, rgb.copy())
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            compute_depth_change=False,
            compute_optical_flow=True,
            flow_region=RegionMode.CENTER_CROP,
            flow_center_crop_size=64,  # larger than the 32×32 frame
        )
        with pytest.raises(ValueError, match="crop_size"):
            computer.compute(s)

    def test_unsupported_flow_method_raises(self) -> None:
        """An invalid FlowMethod enum value (patched in) must raise ValueError."""
        import enum

        # Simulate a future unsupported method by creating a patched computer.
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            compute_depth_change=False,
            compute_optical_flow=True,
        )
        # Forcibly set an unsupported method value to hit the guard branch.
        computer.flow_method = "raft"  # type: ignore[assignment]
        rgb = _make_rgb(64, 64)
        s = _make_sample(rgb, rgb.copy())
        with pytest.raises(ValueError, match="Unsupported flow_method"):
            computer.compute(s)

    def test_optical_flow_magnitude_is_non_negative(self) -> None:
        rng = np.random.default_rng(55)
        rgb_t = rng.integers(0, 256, (80, 80, 3), dtype=np.uint8)
        rgb_t1 = rng.integers(0, 256, (80, 80, 3), dtype=np.uint8)
        s = _make_sample(rgb_t, rgb_t1)
        computer = GroundTruthComputer(
            compute_translation=False,
            compute_gripper=False,
            compute_depth_change=False,
            compute_optical_flow=True,
        )
        m = computer.compute(s)
        assert m.optical_flow_mag is not None
        assert m.optical_flow_mag >= 0.0
