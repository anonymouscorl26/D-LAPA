"""Tests for the FramePairSample schema.

Validates field types, optional defaults, consistency validators, and helper
properties.  Does NOT test dataset loading logic.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from lapa_geom.data.sample import FramePairSample

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

RGB_SHAPE = (200, 200, 3)
DEPTH_SHAPE = (200, 200)
ROBOT_OBS_SHAPE = (15,)
ACTION_SHAPE = (7,)


def _minimal_sample(**overrides) -> FramePairSample:
    kwargs = dict(
        rgb_t=np.zeros(RGB_SHAPE, dtype=np.uint8),
        rgb_t1=np.zeros(RGB_SHAPE, dtype=np.uint8),
        trajectory_id="traj_001",
        timestep=0,
        dataset_name="test_dataset",
        sample_id="traj_001_step_0000",
    )
    kwargs.update(overrides)
    return FramePairSample(**kwargs)


# ---------------------------------------------------------------------------
# Required field tests
# ---------------------------------------------------------------------------


def test_minimal_sample_creation() -> None:
    s = _minimal_sample()
    assert s.dataset_name == "test_dataset"
    assert s.trajectory_id == "traj_001"
    assert s.timestep == 0
    assert s.sample_id == "traj_001_step_0000"


def test_rgb_arrays_stored_correctly() -> None:
    arr = np.random.randint(0, 255, RGB_SHAPE, dtype=np.uint8)
    s = _minimal_sample(rgb_t=arr, rgb_t1=arr)
    np.testing.assert_array_equal(s.rgb_t, arr)
    np.testing.assert_array_equal(s.rgb_t1, arr)


# ---------------------------------------------------------------------------
# Optional field defaults
# ---------------------------------------------------------------------------


def test_depth_fields_default_to_none() -> None:
    s = _minimal_sample()
    assert s.depth_t is None
    assert s.depth_t1 is None


def test_robot_obs_fields_default_to_none() -> None:
    s = _minimal_sample()
    assert s.robot_obs_t is None
    assert s.robot_obs_t1 is None


def test_action_field_defaults_to_none() -> None:
    s = _minimal_sample()
    assert s.action_t is None


def test_metadata_defaults_to_empty_dict() -> None:
    s = _minimal_sample()
    assert isinstance(s.metadata, dict)
    assert len(s.metadata) == 0


# ---------------------------------------------------------------------------
# Full sample round-trip
# ---------------------------------------------------------------------------


def test_full_sample_creation() -> None:
    rgb = np.zeros(RGB_SHAPE, dtype=np.uint8)
    depth = np.zeros(DEPTH_SHAPE, dtype=np.float32)
    robot_obs = np.zeros(ROBOT_OBS_SHAPE, dtype=np.float32)
    action = np.zeros(ACTION_SHAPE, dtype=np.float32)
    rel_action = np.zeros(ACTION_SHAPE, dtype=np.float32)

    s = FramePairSample(
        rgb_t=rgb,
        rgb_t1=rgb,
        depth_t=depth,
        depth_t1=depth,
        robot_obs_t=robot_obs,
        robot_obs_t1=robot_obs,
        action_t=action,
        trajectory_id="traj_002",
        timestep=5,
        dataset_name="calvin",
        sample_id="traj_002_step_0005",
        metadata={"rel_action_t": rel_action, "source": "test"},
    )

    assert s.depth_t is not None
    assert s.depth_t1 is not None
    assert s.action_t is not None
    assert s.robot_obs_t is not None
    assert "rel_action_t" in s.metadata
    assert s.metadata["source"] == "test"


# ---------------------------------------------------------------------------
# Dataset-agnostic invariants
# ---------------------------------------------------------------------------


def test_dataset_name_is_plain_string() -> None:
    s = _minimal_sample()
    assert isinstance(s.dataset_name, str)


def test_sample_id_is_plain_string() -> None:
    s = _minimal_sample()
    assert isinstance(s.sample_id, str)


def test_timestep_is_non_negative_integer() -> None:
    s = _minimal_sample()
    assert isinstance(s.timestep, int)
    assert s.timestep >= 0


# ---------------------------------------------------------------------------
# Consistency validators (new in pass 2)
# ---------------------------------------------------------------------------


def test_mismatched_rgb_shapes_raise() -> None:
    """rgb_t and rgb_t1 must have identical shapes."""
    with pytest.raises(ValidationError, match="same shape"):
        _minimal_sample(
            rgb_t=np.zeros((200, 200, 3), dtype=np.uint8),
            rgb_t1=np.zeros((84, 84, 3), dtype=np.uint8),
        )


def test_depth_t_without_depth_t1_raises() -> None:
    """Having depth_t but not depth_t1 violates the consistency invariant."""
    with pytest.raises(ValidationError, match="both be present or both be None"):
        _minimal_sample(
            depth_t=np.zeros(DEPTH_SHAPE, dtype=np.float32),
            depth_t1=None,
        )


def test_depth_t1_without_depth_t_raises() -> None:
    """Having depth_t1 but not depth_t violates the consistency invariant."""
    with pytest.raises(ValidationError, match="both be present or both be None"):
        _minimal_sample(
            depth_t=None,
            depth_t1=np.zeros(DEPTH_SHAPE, dtype=np.float32),
        )


def test_mismatched_depth_shapes_raise() -> None:
    """Both depth frames present but with different shapes must fail."""
    with pytest.raises(ValidationError, match="same shape"):
        _minimal_sample(
            depth_t=np.zeros((200, 200), dtype=np.float32),
            depth_t1=np.zeros((100, 100), dtype=np.float32),
        )


def test_robot_obs_t_without_robot_obs_t1_raises() -> None:
    """robot_obs_t and robot_obs_t1 must both be present or both be None."""
    with pytest.raises(ValidationError, match="both be present or both be None"):
        _minimal_sample(
            robot_obs_t=np.zeros(ROBOT_OBS_SHAPE, dtype=np.float32),
            robot_obs_t1=None,
        )


def test_both_depth_none_is_valid() -> None:
    """Explicitly setting both depth fields to None should pass validation."""
    s = _minimal_sample(depth_t=None, depth_t1=None)
    assert s.depth_t is None
    assert s.depth_t1 is None


def test_both_depth_present_same_shape_is_valid() -> None:
    depth = np.zeros(DEPTH_SHAPE, dtype=np.float32)
    s = _minimal_sample(depth_t=depth, depth_t1=depth)
    assert s.depth_t is not None
    assert s.depth_t1 is not None


# ---------------------------------------------------------------------------
# Helper properties (new in pass 2)
# ---------------------------------------------------------------------------


def test_has_depth_false_when_no_depth() -> None:
    s = _minimal_sample()
    assert s.has_depth is False


def test_has_depth_true_when_depth_present() -> None:
    depth = np.zeros(DEPTH_SHAPE, dtype=np.float32)
    s = _minimal_sample(depth_t=depth, depth_t1=depth)
    assert s.has_depth is True


def test_has_robot_obs_false_when_no_obs() -> None:
    s = _minimal_sample()
    assert s.has_robot_obs is False


def test_has_robot_obs_true_when_obs_present() -> None:
    obs = np.zeros(ROBOT_OBS_SHAPE, dtype=np.float32)
    s = _minimal_sample(robot_obs_t=obs, robot_obs_t1=obs)
    assert s.has_robot_obs is True

    assert s.action_t is None


def test_metadata_defaults_to_empty_dict() -> None:
    s = _minimal_sample()
    assert isinstance(s.metadata, dict)
    assert len(s.metadata) == 0


# ---------------------------------------------------------------------------
# Full sample round-trip
# ---------------------------------------------------------------------------


def test_full_sample_creation() -> None:
    rgb = np.zeros(RGB_SHAPE, dtype=np.uint8)
    depth = np.zeros(DEPTH_SHAPE, dtype=np.float32)
    robot_obs = np.zeros(ROBOT_OBS_SHAPE, dtype=np.float32)
    action = np.zeros(ACTION_SHAPE, dtype=np.float32)
    rel_action = np.zeros(ACTION_SHAPE, dtype=np.float32)

    s = FramePairSample(
        rgb_t=rgb,
        rgb_t1=rgb,
        depth_t=depth,
        depth_t1=depth,
        robot_obs_t=robot_obs,
        robot_obs_t1=robot_obs,
        action_t=action,
        trajectory_id="traj_002",
        timestep=5,
        dataset_name="calvin",
        sample_id="traj_002_step_0005",
        metadata={"rel_action_t": rel_action, "source": "test"},
    )

    assert s.depth_t is not None
    assert s.depth_t1 is not None
    assert s.action_t is not None
    assert s.robot_obs_t is not None
    assert "rel_action_t" in s.metadata
    assert s.metadata["source"] == "test"


# ---------------------------------------------------------------------------
# Dataset-agnostic invariant
# ---------------------------------------------------------------------------


def test_dataset_name_is_plain_string() -> None:
    """dataset_name must be a plain string so adapters can be identified."""
    s = _minimal_sample()
    assert isinstance(s.dataset_name, str)


def test_sample_id_is_plain_string() -> None:
    s = _minimal_sample()
    assert isinstance(s.sample_id, str)


def test_timestep_is_non_negative_integer() -> None:
    s = _minimal_sample()
    assert isinstance(s.timestep, int)
    assert s.timestep >= 0
