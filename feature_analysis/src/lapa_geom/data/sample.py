"""Dataset-agnostic normalised sample schema.

Every dataset adapter must map its raw fields into a FramePairSample.
Downstream modules (feature extractors, GT computers, analysers) must only
consume FramePairSample – never dataset-specific types.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class FramePairSample(BaseModel):
    """A consecutive (t, t+1) frame pair from any supported dataset.

    Required fields:
        rgb_t / rgb_t1 – uint8 RGB frames from the primary camera.

    Optional fields:
        Depth and robot-state fields are None when the dataset does not provide
        them.  Future RGB-only datasets omit depth fields; proprioception-free
        datasets omit robot_obs fields.  Both are fully supported.

    Consistency invariants (enforced by validator):
        - rgb_t and rgb_t1 must have identical shapes.
        - depth_t and depth_t1 must both be present or both be None.
        - robot_obs_t and robot_obs_t1 must both be present or both be None.

    Provenance fields (trajectory_id, timestep, dataset_name, sample_id) are
    mandatory so that results can be traced back to source data.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # ------------------------------------------------------------------
    # Visual modalities
    # ------------------------------------------------------------------
    rgb_t: np.ndarray
    """Primary camera RGB frame at time t.  Shape: (H, W, 3), dtype uint8."""

    rgb_t1: np.ndarray
    """Primary camera RGB frame at time t+1.  Shape: (H, W, 3), dtype uint8."""

    depth_t: Optional[np.ndarray] = None
    """Depth map at time t from the primary camera.  Shape: (H, W), dtype float32."""

    depth_t1: Optional[np.ndarray] = None
    """Depth map at time t+1 from the primary camera.  Shape: (H, W), dtype float32."""

    # ------------------------------------------------------------------
    # Robot state
    # ------------------------------------------------------------------
    robot_obs_t: Optional[np.ndarray] = None
    """Full robot observation vector at time t.  Shape dataset-dependent."""

    robot_obs_t1: Optional[np.ndarray] = None
    """Full robot observation vector at time t+1.  Shape dataset-dependent."""

    # ------------------------------------------------------------------
    # Action / ground-truth motion
    # ------------------------------------------------------------------
    action_t: Optional[np.ndarray] = None
    """Action executed at time t (absolute or relative, per dataset convention)."""

    # ------------------------------------------------------------------
    # Provenance
    # ------------------------------------------------------------------
    trajectory_id: str
    """Identifier for the source trajectory within the dataset."""

    timestep: int
    """Index of the first frame (t) within the trajectory."""

    dataset_name: str
    """Canonical dataset name, e.g. ``'calvin'``.  Must match adapter.dataset_name."""

    sample_id: str
    """Globally unique sample identifier, e.g. ``'{trajectory_id}_step_{timestep:04d}'``."""

    # ------------------------------------------------------------------
    # Extensible metadata
    # ------------------------------------------------------------------
    metadata: dict[str, Any] = Field(default_factory=dict)
    """Dataset-specific extras (e.g. gripper camera frames, relative actions).

    Keys are free-form strings.  Values may be numpy arrays or primitives.
    Downstream modules must not depend on specific metadata keys.
    """

    # ------------------------------------------------------------------
    # Cross-field consistency validation
    # ------------------------------------------------------------------

    @model_validator(mode="after")
    def _check_modality_consistency(self) -> "FramePairSample":
        """Enforce shape and presence consistency across paired modality fields."""
        if self.rgb_t.shape != self.rgb_t1.shape:
            raise ValueError(
                f"rgb_t and rgb_t1 must have the same shape, "
                f"got {self.rgb_t.shape} vs {self.rgb_t1.shape}."
            )
        if (self.depth_t is None) != (self.depth_t1 is None):
            raise ValueError(
                "depth_t and depth_t1 must both be present or both be None. "
                f"Got depth_t={'None' if self.depth_t is None else 'array'}, "
                f"depth_t1={'None' if self.depth_t1 is None else 'array'}."
            )
        if self.depth_t is not None and self.depth_t1 is not None:
            if self.depth_t.shape != self.depth_t1.shape:
                raise ValueError(
                    f"depth_t and depth_t1 must have the same shape, "
                    f"got {self.depth_t.shape} vs {self.depth_t1.shape}."
                )
        if (self.robot_obs_t is None) != (self.robot_obs_t1 is None):
            raise ValueError(
                "robot_obs_t and robot_obs_t1 must both be present or both be None. "
                f"Got robot_obs_t={'None' if self.robot_obs_t is None else 'array'}, "
                f"robot_obs_t1={'None' if self.robot_obs_t1 is None else 'array'}."
            )
        return self

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def has_depth(self) -> bool:
        """True when depth frames are present for both t and t+1."""
        return self.depth_t is not None

    @property
    def has_robot_obs(self) -> bool:
        """True when robot observation vectors are present for both t and t+1."""
        return self.robot_obs_t is not None
