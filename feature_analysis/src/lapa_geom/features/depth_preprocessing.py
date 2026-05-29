"""Pure depth encoding functions for the LAPA depth stream.

All functions are stateless and take two depth maps (frame t and frame t+1) as
input, returning a stacked multi-channel float32 array.

Shape convention
----------------
Input:  ``depth_t``, ``depth_t1`` — ``(H, W)`` float32 arrays (native depth units).
Output: ``(C, H, W)`` float32 array where C depends on the encoding.

Encoding-to-channel-count mapping::

    D_CONCAT  →  C = 2   [depth_t,  depth_t1]
    D_DIFF    →  C = 3   [depth_t,  depth_t1,  depth_t1 − depth_t]
    D_NORMAL  →  C = 6   [nx_t, ny_t, nz_t,  nx_t1, ny_t1, nz_t1]

NaN / Inf handling
------------------
All functions call :func:`_sanitize` before encoding, which replaces NaN and Inf
values with 0.0.  This keeps arithmetic well-defined without silently hiding
invalid data: the zero replacement is explicit and documented here.

D-Diff rationale
----------------
D-Diff is the recommended default encoding (``DepthEncoding.D_DIFF``) because:
- It includes both absolute depth context (t, t+1) and the explicit change signal.
- The change channel has direct semantic alignment with gripper motion magnitude.
- It is trivially invertible, preserving all original information.

D-Normal encoding
-----------------
Surface normals are estimated per-frame using NumPy's central-difference
``numpy.gradient``.  At each pixel (y, x):

  - ``dz/dx`` ≈ central finite difference of the depth values along x.
  - ``dz/dy`` ≈ central finite difference of the depth values along y.
  - Unnormalised normal: ``n_raw = (−dz/dx, −dz/dy, 1)``.
  - Unit normal: ``n = n_raw / ‖n_raw‖``.

The function :func:`_compute_surface_normals` returns a ``(3, H, W)`` array
``[nx, ny, nz]`` in the same spatial layout as the input depth map.
"""

from __future__ import annotations

import numpy as np

from lapa_geom.config import DepthEncoding

# ---------------------------------------------------------------------------
# Encoding output channel counts (public constant)
# ---------------------------------------------------------------------------

ENCODING_N_CHANNELS: dict[DepthEncoding, int] = {
    DepthEncoding.D_CONCAT: 2,
    DepthEncoding.D_DIFF: 3,
    DepthEncoding.D_NORMAL: 6,
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _sanitize(arr: np.ndarray) -> np.ndarray:
    """Return a float32 copy of *arr* with NaN and Inf replaced by 0.0.

    Args:
        arr: Input array (any shape).

    Returns:
        float32 array with the same shape as *arr*.
    """
    out = np.asarray(arr, dtype=np.float32).copy()
    out[~np.isfinite(out)] = 0.0
    return out


def _validate_pair(depth_t: np.ndarray, depth_t1: np.ndarray) -> None:
    """Assert that both depth maps are 2-D and have identical shapes.

    Args:
        depth_t:  Depth map at time t.
        depth_t1: Depth map at time t+1.

    Raises:
        ValueError: If either array is not 2-D or if shapes differ.
    """
    if depth_t.ndim != 2:
        raise ValueError(
            f"depth_t must be a 2-D array (H, W); got ndim={depth_t.ndim}, "
            f"shape={depth_t.shape}."
        )
    if depth_t1.ndim != 2:
        raise ValueError(
            f"depth_t1 must be a 2-D array (H, W); got ndim={depth_t1.ndim}, "
            f"shape={depth_t1.shape}."
        )
    if depth_t.shape != depth_t1.shape:
        raise ValueError(
            f"depth_t and depth_t1 must have the same shape; "
            f"got depth_t={depth_t.shape}, depth_t1={depth_t1.shape}."
        )


def _compute_surface_normals(depth: np.ndarray) -> np.ndarray:
    """Estimate unit surface normals from a depth map using finite differences.

    Uses ``numpy.gradient`` which applies central differences in the interior
    and one-sided differences at the boundary.

    The surface model assumes a camera-aligned XY plane where depth represents Z.
    For each pixel, the two surface tangent vectors are::

        tx = (1, 0, dz/dx)    ty = (0, 1, dz/dy)

    The unnormalised normal is ``n_raw = tx × ty = (−dz/dx, −dz/dy, 1)``.

    Args:
        depth: ``(H, W)`` float32 depth map (NaN/Inf already replaced).

    Returns:
        ``(3, H, W)`` float32 array of unit normals ``[nx, ny, nz]``.
        The ``nz`` component is always positive (≥ 1/√3 in practice).
    """
    d = _sanitize(depth)  # ensure clean input
    # numpy.gradient returns [dZ/dy, dZ/dx] (row-gradient first)
    grad_y, grad_x = np.gradient(d)
    nx = -grad_x.astype(np.float32)
    ny = -grad_y.astype(np.float32)
    nz = np.ones_like(nx)
    # Normalise to unit length; guard against zero-norm (flat zero-depth regions)
    norm = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    norm = np.maximum(norm, 1e-8)
    return np.stack([nx / norm, ny / norm, nz / norm], axis=0)  # (3, H, W)


# ---------------------------------------------------------------------------
# Public encoding functions
# ---------------------------------------------------------------------------


def encode_d_concat(depth_t: np.ndarray, depth_t1: np.ndarray) -> np.ndarray:
    """Stack depth_t and depth_t1 into a 2-channel representation.

    Output shape: ``(2, H, W)``
    Channels:     ``[depth_t, depth_t1]``

    Args:
        depth_t:  Depth map at time t.   Shape ``(H, W)``.
        depth_t1: Depth map at time t+1. Shape ``(H, W)``.

    Returns:
        ``(2, H, W)`` float32 array.

    Raises:
        ValueError: If either input is not 2-D or shapes differ.
    """
    _validate_pair(depth_t, depth_t1)
    t = _sanitize(depth_t)
    t1 = _sanitize(depth_t1)
    return np.stack([t, t1], axis=0)  # (2, H, W)


def encode_d_diff(depth_t: np.ndarray, depth_t1: np.ndarray) -> np.ndarray:
    """Stack [depth_t, depth_t1, depth_t1 − depth_t] into a 3-channel representation.

    This is the **recommended default** encoding.  The third channel is the
    signed frame-to-frame depth change, which is expected to align most strongly
    with gripper and end-effector motion magnitude.

    Output shape: ``(3, H, W)``
    Channels:     ``[depth_t, depth_t1, depth_t1 − depth_t]``

    Args:
        depth_t:  Depth map at time t.   Shape ``(H, W)``.
        depth_t1: Depth map at time t+1. Shape ``(H, W)``.

    Returns:
        ``(3, H, W)`` float32 array.

    Raises:
        ValueError: If either input is not 2-D or shapes differ.
    """
    _validate_pair(depth_t, depth_t1)
    t = _sanitize(depth_t)
    t1 = _sanitize(depth_t1)
    diff = t1 - t
    return np.stack([t, t1, diff], axis=0)  # (3, H, W)


def encode_d_normal(depth_t: np.ndarray, depth_t1: np.ndarray) -> np.ndarray:
    """Compute surface normals for each frame and stack them into 6 channels.

    Surface normals are estimated separately for depth_t and depth_t1 using
    :func:`_compute_surface_normals`.

    Output shape: ``(6, H, W)``
    Channels:     ``[nx_t, ny_t, nz_t,  nx_t1, ny_t1, nz_t1]``

    The normal representation encodes local surface orientation rather than
    absolute depth, making it scale-invariant within a frame.

    Args:
        depth_t:  Depth map at time t.   Shape ``(H, W)``.
        depth_t1: Depth map at time t+1. Shape ``(H, W)``.

    Returns:
        ``(6, H, W)`` float32 array of unit surface normals.

    Raises:
        ValueError: If either input is not 2-D or shapes differ.
    """
    _validate_pair(depth_t, depth_t1)
    normals_t = _compute_surface_normals(depth_t)    # (3, H, W)
    normals_t1 = _compute_surface_normals(depth_t1)  # (3, H, W)
    return np.concatenate([normals_t, normals_t1], axis=0)  # (6, H, W)


def apply_depth_encoding(
    depth_t: np.ndarray,
    depth_t1: np.ndarray,
    encoding: DepthEncoding,
) -> np.ndarray:
    """Dispatch to the correct encoding function based on *encoding*.

    Args:
        depth_t:   Depth map at time t.   Shape ``(H, W)``.
        depth_t1:  Depth map at time t+1. Shape ``(H, W)``.
        encoding:  Which encoding strategy to apply.

    Returns:
        ``(C, H, W)`` float32 array where C is determined by *encoding*
        (see :data:`ENCODING_N_CHANNELS`).

    Raises:
        ValueError: If *encoding* is not a recognised :class:`~lapa_geom.config.DepthEncoding`.
        ValueError: If input shape validation fails.
    """
    if encoding == DepthEncoding.D_CONCAT:
        return encode_d_concat(depth_t, depth_t1)
    if encoding == DepthEncoding.D_DIFF:
        return encode_d_diff(depth_t, depth_t1)
    if encoding == DepthEncoding.D_NORMAL:
        return encode_d_normal(depth_t, depth_t1)
    raise ValueError(
        f"Unknown DepthEncoding: {encoding!r}. "
        f"Choose from: {[e.value for e in DepthEncoding]}."
    )
