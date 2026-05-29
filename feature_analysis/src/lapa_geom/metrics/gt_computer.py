"""Ground-truth geometric motion magnitude computation.

GroundTruthComputer produces a GroundTruthMetrics record for each
FramePairSample.  Downstream analysers correlate these scalar values
against extracted LAPA feature vectors.

robot_obs layout (CALVIN / most manipulation datasets):
  [0:3]  -> end-effector XYZ position  (meters)
  [3:6]  -> end-effector Euler angles  (radians)
  [6]    -> gripper opening width      (meters, scalar)
  [7:14] -> joint positions            (radians)
  [14]   -> additional state           (dataset-specific)

Only indices [0:3] and [6] are consumed by this module.  All other indices
are ignored, preserving dataset-agnosticity.

Missing-modality behaviour
--------------------------
``strict=True`` (default):  a ``ValueError`` is raised immediately when a
required input modality is absent.  This surfaces data-pipeline problems
early and is the recommended production setting.

``strict=False`` (permissive):  the affected metric fields remain ``None``
rather than raising.  Useful for exploratory CLI inspection where partial
results are acceptable.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..config import FlowMethod, MetricConfig, RegionMode
from ..data.sample import FramePairSample


# ---------------------------------------------------------------------------
# Module-level array helpers (isolated for independent testability)
# ---------------------------------------------------------------------------


def _center_crop(arr: np.ndarray, crop_size: int) -> np.ndarray:
    """Return a centred square crop of shape ``(crop_size, crop_size[, C])``.

    Args:
        arr:       Array with shape ``(H, W)`` or ``(H, W, C)``.
        crop_size: Side length of the square crop in pixels.

    Returns:
        Cropped array (view or copy depending on numpy internals).

    Raises:
        ValueError: If ``crop_size`` exceeds either spatial dimension.
    """
    h, w = arr.shape[:2]
    if crop_size > h or crop_size > w:
        raise ValueError(
            f"crop_size={crop_size} exceeds array dimensions ({h}, {w})."
        )
    y0 = (h - crop_size) // 2
    x0 = (w - crop_size) // 2
    return arr[y0 : y0 + crop_size, x0 : x0 + crop_size]


def _rgb_to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """Convert ``(H, W, 3)`` uint8 RGB to ``(H, W)`` uint8 grayscale.

    Uses ITU-R BT.601 luminance coefficients::

        Y = 0.2989 R + 0.5870 G + 0.1140 B

    Args:
        rgb: Array of shape ``(H, W, 3)``, dtype ``uint8``.

    Returns:
        Grayscale array of shape ``(H, W)``, dtype ``uint8``.
    """
    lum = (
        0.2989 * rgb[..., 0].astype(np.float32)
        + 0.5870 * rgb[..., 1].astype(np.float32)
        + 0.1140 * rgb[..., 2].astype(np.float32)
    )
    return np.clip(lum, 0, 255).astype(np.uint8)


def _compute_farneback_flow(
    gray_t: np.ndarray,
    gray_t1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Dense optical flow via OpenCV Farnebäck.

    This function is intentionally thin around ``cv2.calcOpticalFlowFarneback``
    so that a future RAFT or FlowNet2 path can be dropped in at the same call site
    without rewriting ``GroundTruthComputer``.

    Args:
        gray_t:  Grayscale frame at time t,   shape ``(H, W)``, dtype ``uint8``.
        gray_t1: Grayscale frame at time t+1, shape ``(H, W)``, dtype ``uint8``.

    Returns:
        ``(u, v)`` — horizontal and vertical flow components, shape ``(H, W)``,
        dtype ``float32``, in pixel-motion units.

    Raises:
        ImportError: If OpenCV (``cv2``) is not installed.
    """
    try:
        import cv2  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "OpenCV (cv2) is required for optical flow computation. "
            "Install it with: pip install opencv-python-headless"
        ) from exc

    flow = cv2.calcOpticalFlowFarneback(
        gray_t,
        gray_t1,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    return flow[..., 0], flow[..., 1]


def _mean_flow_magnitude(u: np.ndarray, v: np.ndarray) -> float:
    """Mean L2 norm of a dense flow field.

    Formula: ``mean(sqrt(u² + v²))`` over all pixels.

    Args:
        u: Horizontal flow component, shape ``(H, W)``.
        v: Vertical   flow component, shape ``(H, W)``.

    Returns:
        Scalar mean magnitude as a Python ``float``.
    """
    u32 = u.astype(np.float32)
    v32 = v.astype(np.float32)
    return float(np.mean(np.sqrt(u32 ** 2 + v32 ** 2)))


def _apply_depth_mask(
    diff: np.ndarray,
    *,
    ignore_nan_inf: bool,
    ignore_zero_depth: bool,
    depth_t: Optional[np.ndarray] = None,
    depth_t1: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply validity masking and return the valid diff values as a 1-D array.

    Args:
        diff:              Absolute difference array ``(H, W)``, float32.
        ignore_nan_inf:    If ``True``, exclude pixels where ``diff`` is NaN or Inf.
        ignore_zero_depth: If ``True``, exclude pixels where ``depth_t`` or
                           ``depth_t1`` is exactly zero (common invalid sentinel).
        depth_t:           Original depth at t  — required when ``ignore_zero_depth=True``.
        depth_t1:          Original depth at t+1 — required when ``ignore_zero_depth=True``.

    Returns:
        1-D array of valid diff values (may be empty if all pixels are masked).

    Raises:
        ValueError: When ``ignore_zero_depth=True`` but depth arrays are not supplied.
    """
    mask = np.ones(diff.shape, dtype=bool)
    if ignore_nan_inf:
        mask &= np.isfinite(diff)
    if ignore_zero_depth:
        if depth_t is None or depth_t1 is None:
            raise ValueError(
                "ignore_zero_depth=True requires depth_t and depth_t1 to be supplied "
                "to _apply_depth_mask."
            )
        mask &= (depth_t != 0.0) & (depth_t1 != 0.0)
    return diff[mask]


# ---------------------------------------------------------------------------
# Result schema
# ---------------------------------------------------------------------------


class GroundTruthMetrics(BaseModel):
    """Scalar geometric motion metrics computed for one FramePairSample.

    Metric fields are populated only when the corresponding computation flag
    is enabled in ``GroundTruthComputer`` **and** the required input
    modalities are available in the sample.

    Unit conventions (explicit):
        ``translation_mag_m / _mm``  — meters / millimetres (robot_obs XYZ).
        ``gripper_disp_m / _mm``     — meters / millimetres (robot_obs gripper width).
        ``depth_change_mag``         — native dataset depth units; see ``depth_change_unit``.
        ``optical_flow_mag``         — pixel-motion units produced by the flow method.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # --- Provenance ---
    sample_id: str
    """Copied from the source FramePairSample for join-ability."""

    dataset_name: str
    """Canonical dataset name (e.g. ``'calvin'``)."""

    # --- Translation magnitude ---
    translation_mag_m: Optional[float] = None
    """Euclidean L2 norm of end-effector XYZ displacement (meters)."""

    translation_mag_mm: Optional[float] = None
    """``translation_mag_m * 1000`` (millimetres). Derived; always consistent."""

    z_translation_delta: Optional[float] = None
    """Signed Z-axis delta: ``robot_obs_t1[2] - robot_obs_t[2]`` (meters).
    Positive = moving away from the robot base along the Z axis.
    Sign convention is dataset-dependent."""

    # --- Gripper displacement ---
    gripper_disp_m: Optional[float] = None
    """Absolute change in gripper opening width (meters)."""

    gripper_disp_mm: Optional[float] = None
    """``gripper_disp_m * 1000`` (millimetres). Derived; always consistent."""

    gripper_delta_signed: Optional[float] = None
    """Signed gripper delta: ``robot_obs_t1[6] - robot_obs_t[6]`` (meters).
    Positive = opening; negative = closing."""

    # --- Depth change ---
    depth_change_mag: Optional[float] = None
    """Mean absolute pixel-wise depth difference over valid pixels."""

    depth_change_unit: str = "native"
    """Unit label for ``depth_change_mag``.
    Always ``'native'`` unless a verified per-dataset conversion is applied
    externally.  Do not assume metres."""

    # --- Optical flow ---
    optical_flow_mag: Optional[float] = None
    """Mean L2 flow magnitude in pixel-motion units."""

    # --- Orientation ---
    orientation_mag: Optional[float] = None
    """L2 norm of the wrapped Euler-angle delta across all three axes (radians)."""

    orientation_delta_roll: Optional[float] = None
    """Signed wrapped roll delta: arctan2(sin(Δ), cos(Δ)) of robot_obs[3] (radians)."""

    orientation_delta_pitch: Optional[float] = None
    """Signed wrapped pitch delta: arctan2(sin(Δ), cos(Δ)) of robot_obs[4] (radians)."""

    orientation_delta_yaw: Optional[float] = None
    """Signed wrapped yaw delta: arctan2(sin(Δ), cos(Δ)) of robot_obs[5] (radians)."""

    # --- Translation direction ---
    translation_dir_x: Optional[float] = None
    """X component of the unit vector along the end-effector displacement direction.
    None when translation magnitude is below the epsilon threshold."""

    translation_dir_y: Optional[float] = None
    """Y component of the unit vector along the end-effector displacement direction.
    None when translation magnitude is below the epsilon threshold."""

    translation_dir_z: Optional[float] = None
    """Z component of the unit vector along the end-effector displacement direction.
    None when translation magnitude is below the epsilon threshold."""

    # --- Extra metadata ---
    metadata: dict[str, Any] = Field(default_factory=dict)
    """Reserved for future per-metric diagnostics, e.g. valid pixel count,
    flow method name, crop region used."""


# ---------------------------------------------------------------------------
# Computer
# ---------------------------------------------------------------------------


class GroundTruthComputer:
    """Computes geometric motion metrics from a FramePairSample.

    Instantiate once and call :meth:`compute` for each sample.

    Args:
        compute_translation:            Enable translation magnitude metrics.
        compute_gripper:               Enable gripper displacement metrics.
        compute_depth_change:          Enable depth-change magnitude metric.
        compute_optical_flow:          Enable optical flow magnitude metric (expensive).
        compute_orientation:           Enable orientation (Euler-angle delta) metrics.
        compute_translation_direction: Enable 3-D unit-vector direction of displacement.
        translation_direction_epsilon_mm: Steps with translation below this threshold
                                          (mm) receive NaN direction components.
        strict:                        When ``True`` (default), raise ``ValueError`` if a
                                  required modality is missing.  When ``False``,
                                  leave the affected field as ``None``.
        depth_region:             Spatial region for depth metric.
        depth_center_crop_size:   Crop side length (pixels) for ``CENTER_CROP`` mode.
        ignore_nan_inf_depth:     Mask NaN/Inf depth pixels before averaging.
        ignore_zero_depth:        Mask zero-depth pixels before averaging.
        flow_method:              Optical flow algorithm.
        flow_region:              Spatial region for flow metric.
        flow_center_crop_size:    Crop side length (pixels) for ``CENTER_CROP`` mode.
        flow_use_grayscale:       Convert frames to grayscale before flow computation.
    """

    def __init__(
        self,
        compute_translation: bool = True,
        compute_gripper: bool = True,
        compute_depth_change: bool = True,
        compute_optical_flow: bool = False,
        compute_orientation: bool = False,
        compute_translation_direction: bool = False,
        translation_direction_epsilon_mm: float = 2.0,
        strict: bool = True,
        # depth ---
        depth_region: RegionMode = RegionMode.FULL,
        depth_center_crop_size: Optional[int] = None,
        ignore_nan_inf_depth: bool = True,
        ignore_zero_depth: bool = False,
        # flow ---
        flow_method: FlowMethod = FlowMethod.FARNEBACK,
        flow_region: RegionMode = RegionMode.FULL,
        flow_center_crop_size: Optional[int] = None,
        flow_use_grayscale: bool = True,
    ) -> None:
        self.compute_translation = compute_translation
        self.compute_gripper = compute_gripper
        self.compute_depth_change = compute_depth_change
        self.compute_optical_flow = compute_optical_flow
        self.compute_orientation = compute_orientation
        self.compute_translation_direction = compute_translation_direction
        self.translation_direction_epsilon_mm = translation_direction_epsilon_mm
        self.strict = strict
        self.depth_region = depth_region
        self.depth_center_crop_size = depth_center_crop_size
        self.ignore_nan_inf_depth = ignore_nan_inf_depth
        self.ignore_zero_depth = ignore_zero_depth
        self.flow_method = flow_method
        self.flow_region = flow_region
        self.flow_center_crop_size = flow_center_crop_size
        self.flow_use_grayscale = flow_use_grayscale

    @classmethod
    def from_config(cls, cfg: MetricConfig, *, strict: bool = True) -> "GroundTruthComputer":
        """Construct a ``GroundTruthComputer`` directly from a :class:`MetricConfig`.

        Args:
            cfg:    Validated :class:`MetricConfig` instance.
            strict: Missing-modality strictness; defaults to ``True``.
        """
        return cls(
            compute_translation=cfg.compute_translation,
            compute_gripper=cfg.compute_gripper,
            compute_depth_change=cfg.compute_depth_change,
            compute_optical_flow=cfg.compute_optical_flow,
            compute_orientation=cfg.compute_orientation,
            compute_translation_direction=cfg.compute_translation_direction,
            translation_direction_epsilon_mm=cfg.translation_direction_epsilon_mm,
            strict=strict,
            depth_region=cfg.depth_region,
            depth_center_crop_size=cfg.depth_center_crop_size,
            ignore_nan_inf_depth=cfg.ignore_nan_inf_depth,
            ignore_zero_depth=cfg.ignore_zero_depth,
            flow_method=cfg.flow_method,
            flow_region=cfg.flow_region,
            flow_center_crop_size=cfg.flow_center_crop_size,
            flow_use_grayscale=cfg.flow_use_grayscale,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(self, sample: FramePairSample) -> GroundTruthMetrics:
        """Compute all enabled metrics for a single sample.

        Args:
            sample: A normalised :class:`FramePairSample`.

        Returns:
            :class:`GroundTruthMetrics` with populated fields for every enabled
            metric whose required modalities are available.

        Raises:
            ValueError: In strict mode when a required modality is absent, when
                        a crop size exceeds the frame dimensions, or when no valid
                        pixels remain after depth masking.
        """
        result = GroundTruthMetrics(
            sample_id=sample.sample_id,
            dataset_name=sample.dataset_name,
        )

        if self.compute_translation:
            vals = self._translation_metrics(sample)
            if vals is not None:
                result.translation_mag_m = vals[0]
                result.translation_mag_mm = vals[1]
                result.z_translation_delta = vals[2]

        if self.compute_gripper:
            vals = self._gripper_metrics(sample)
            if vals is not None:
                result.gripper_disp_m = vals[0]
                result.gripper_disp_mm = vals[1]
                result.gripper_delta_signed = vals[2]

        if self.compute_depth_change:
            mag = self._depth_change_magnitude(sample)
            if mag is not None:
                result.depth_change_mag = mag

        if self.compute_optical_flow:
            mag = self._optical_flow_magnitude(sample)
            if mag is not None:
                result.optical_flow_mag = mag

        if self.compute_orientation:
            vals = self._orientation_metrics(sample)
            if vals is not None:
                result.orientation_mag = vals[0]
                result.orientation_delta_roll = vals[1]
                result.orientation_delta_pitch = vals[2]
                result.orientation_delta_yaw = vals[3]

        if self.compute_translation_direction:
            vals = self._translation_direction_metrics(sample)
            if vals is not None:
                result.translation_dir_x = vals[0]
                result.translation_dir_y = vals[1]
                result.translation_dir_z = vals[2]

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _missing_modality(self, name: str, sample_id: str) -> None:
        """Raise ``ValueError`` in strict mode; no-op in permissive mode."""
        if self.strict:
            raise ValueError(
                f"Metric requires '{name}' but the sample has no {name} arrays. "
                f"sample_id={sample_id!r}.  "
                "Pass strict=False to GroundTruthComputer to return None instead."
            )

    def _translation_metrics(
        self, sample: FramePairSample
    ) -> Optional[tuple[float, float, float]]:
        """Return ``(mag_m, mag_mm, z_delta)`` or ``None`` in permissive mode.

        Assumption: ``robot_obs[0:3]`` is the end-effector XYZ position in metres.

        Raises:
            ValueError: In strict mode when robot_obs is absent.
            ValueError: When robot_obs has fewer than 3 elements.
        """
        if sample.robot_obs_t is None or sample.robot_obs_t1 is None:
            self._missing_modality("robot_obs", sample.sample_id)
            return None

        obs_t = sample.robot_obs_t
        obs_t1 = sample.robot_obs_t1
        if obs_t.shape[0] < 3 or obs_t1.shape[0] < 3:
            raise ValueError(
                "robot_obs must have at least 3 elements for translation computation. "
                f"Got shapes {obs_t.shape} and {obs_t1.shape} "
                f"for sample_id={sample.sample_id!r}."
            )

        delta = obs_t1[:3].astype(np.float64) - obs_t[:3].astype(np.float64)
        mag_m = float(np.linalg.norm(delta, ord=2))
        mag_mm = mag_m * 1000.0
        z_delta = float(delta[2])
        return mag_m, mag_mm, z_delta

    def _gripper_metrics(
        self, sample: FramePairSample
    ) -> Optional[tuple[float, float, float]]:
        """Return ``(disp_m, disp_mm, delta_signed)`` or ``None`` in permissive mode.

        Assumption: ``robot_obs[6]`` is the gripper opening width in metres.

        Raises:
            ValueError: In strict mode when robot_obs is absent.
            ValueError: When robot_obs has fewer than 7 elements.
        """
        if sample.robot_obs_t is None or sample.robot_obs_t1 is None:
            self._missing_modality("robot_obs", sample.sample_id)
            return None

        obs_t = sample.robot_obs_t
        obs_t1 = sample.robot_obs_t1
        if obs_t.shape[0] < 7 or obs_t1.shape[0] < 7:
            raise ValueError(
                "robot_obs must have at least 7 elements for gripper computation. "
                f"Got shapes {obs_t.shape} and {obs_t1.shape} "
                f"for sample_id={sample.sample_id!r}."
            )

        g_t = float(obs_t[6])
        g_t1 = float(obs_t1[6])
        signed = g_t1 - g_t
        disp_m = abs(signed)
        disp_mm = disp_m * 1000.0
        return disp_m, disp_mm, signed

    def _orientation_metrics(
        self, sample: FramePairSample
    ) -> Optional[tuple[float, float, float, float]]:
        """Return ``(mag, delta_roll, delta_pitch, delta_yaw)`` or ``None``.

        Assumption: ``robot_obs[3:6]`` are end-effector Euler angles in radians
        (roll, pitch, yaw order as used by CALVIN).

        Each per-axis delta is angle-wrapped via ``arctan2(sin(Δ), cos(Δ))``
        to land in (-π, π] regardless of the raw difference.  The magnitude
        is the L2 norm of the three wrapped deltas.

        Raises:
            ValueError: In strict mode when robot_obs is absent.
            ValueError: When robot_obs has fewer than 6 elements.
        """
        if sample.robot_obs_t is None or sample.robot_obs_t1 is None:
            self._missing_modality("robot_obs", sample.sample_id)
            return None

        obs_t = sample.robot_obs_t
        obs_t1 = sample.robot_obs_t1
        if obs_t.shape[0] < 6 or obs_t1.shape[0] < 6:
            raise ValueError(
                "robot_obs must have at least 6 elements for orientation computation. "
                f"Got shapes {obs_t.shape} and {obs_t1.shape} "
                f"for sample_id={sample.sample_id!r}."
            )

        delta_raw = obs_t1[3:6].astype(np.float64) - obs_t[3:6].astype(np.float64)
        delta_wrapped = np.arctan2(np.sin(delta_raw), np.cos(delta_raw))
        mag = float(np.linalg.norm(delta_wrapped, ord=2))
        return mag, float(delta_wrapped[0]), float(delta_wrapped[1]), float(delta_wrapped[2])

    def _translation_direction_metrics(
        self, sample: FramePairSample
    ) -> Optional[tuple[float, float, float]]:
        """Return ``(ux, uy, uz)`` unit-vector components or ``None``.

        Returns ``None`` when:
        - ``robot_obs`` is absent (permissive mode) or too short.
        - Translation magnitude is below ``translation_direction_epsilon_mm``
          (near-zero motion; direction is numerically undefined).

        Raises:
            ValueError: In strict mode when robot_obs is absent.
            ValueError: When robot_obs has fewer than 3 elements.
        """
        if sample.robot_obs_t is None or sample.robot_obs_t1 is None:
            self._missing_modality("robot_obs", sample.sample_id)
            return None

        obs_t = sample.robot_obs_t
        obs_t1 = sample.robot_obs_t1
        if obs_t.shape[0] < 3 or obs_t1.shape[0] < 3:
            raise ValueError(
                "robot_obs must have at least 3 elements for direction computation. "
                f"Got shapes {obs_t.shape} and {obs_t1.shape} "
                f"for sample_id={sample.sample_id!r}."
            )

        delta = obs_t1[:3].astype(np.float64) - obs_t[:3].astype(np.float64)
        norm = float(np.linalg.norm(delta, ord=2))
        if norm * 1000.0 < self.translation_direction_epsilon_mm:
            return None  # near-zero motion — direction is undefined
        inv_norm = 1.0 / norm
        return float(delta[0] * inv_norm), float(delta[1] * inv_norm), float(delta[2] * inv_norm)

    def _depth_change_magnitude(self, sample: FramePairSample) -> Optional[float]:
        """Return mean absolute depth difference over valid pixels, or ``None``.

        Raises:
            ValueError: In strict mode when depth is absent.
            ValueError: When crop size exceeds frame dimensions.
            ValueError: When no valid pixels remain after masking (any mode).
        """
        if sample.depth_t is None or sample.depth_t1 is None:
            self._missing_modality("depth", sample.sample_id)
            return None

        d_t = sample.depth_t.astype(np.float32)
        d_t1 = sample.depth_t1.astype(np.float32)

        if self.depth_region == RegionMode.CENTER_CROP:
            if self.depth_center_crop_size is None:
                raise ValueError(
                    "depth_center_crop_size must be set when depth_region=CENTER_CROP."
                )
            d_t = _center_crop(d_t, self.depth_center_crop_size)
            d_t1 = _center_crop(d_t1, self.depth_center_crop_size)

        diff = np.abs(d_t1 - d_t)
        valid = _apply_depth_mask(
            diff,
            ignore_nan_inf=self.ignore_nan_inf_depth,
            ignore_zero_depth=self.ignore_zero_depth,
            depth_t=d_t,
            depth_t1=d_t1,
        )

        if valid.size == 0:
            raise ValueError(
                f"No valid pixels remain after masking for depth_change_magnitude "
                f"(sample_id={sample.sample_id!r}).  "
                "Check ignore_zero_depth / ignore_nan_inf_depth settings."
            )

        return float(np.mean(valid))

    def _optical_flow_magnitude(self, sample: FramePairSample) -> Optional[float]:
        """Return mean L2 flow magnitude in pixel-motion units.

        ``rgb_t`` and ``rgb_t1`` are mandatory fields in :class:`FramePairSample`,
        so this method never returns ``None``; the ``Optional`` return type is kept
        for API symmetry with the other metric helpers.

        Raises:
            ValueError: When crop size exceeds frame dimensions.
            ValueError: When an unsupported ``flow_method`` is configured.
            ImportError: When ``cv2`` is not installed.
        """
        rgb_t = sample.rgb_t
        rgb_t1 = sample.rgb_t1

        if self.flow_region == RegionMode.CENTER_CROP:
            if self.flow_center_crop_size is None:
                raise ValueError(
                    "flow_center_crop_size must be set when flow_region=CENTER_CROP."
                )
            rgb_t = _center_crop(rgb_t, self.flow_center_crop_size)
            rgb_t1 = _center_crop(rgb_t1, self.flow_center_crop_size)

        if self.flow_use_grayscale:
            frame_t = _rgb_to_grayscale(rgb_t)
            frame_t1 = _rgb_to_grayscale(rgb_t1)
        else:
            # Farnebäck requires a 2-D (H, W) uint8 input.  Without grayscale
            # conversion we use the red channel only.  A future multi-channel
            # flow method (e.g. RAFT) can accept 3-D input natively.
            frame_t = rgb_t[..., 0]
            frame_t1 = rgb_t1[..., 0]

        if self.flow_method == FlowMethod.FARNEBACK:
            u, v = _compute_farneback_flow(frame_t, frame_t1)
        else:
            raise ValueError(
                f"Unsupported flow_method: {self.flow_method!r}.  "
                "Currently supported: ['farneback']."
            )

        return _mean_flow_magnitude(u, v)
