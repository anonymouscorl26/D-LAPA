"""LIBERO-100 dataset adapter.

Responsibility: map raw LIBERO HDF5 demonstration data into ``FramePairSample``
objects.  All LIBERO-specific knowledge (file layout, observation key names,
unit conventions) is isolated in this module.

LIBERO-100 corpus
-----------------
``LIBERO-100 = LIBERO-90 (pre-train) + LIBERO-10 (downstream)``.

On the HuggingFace dataset ``yifengzhu-hf/LIBERO-datasets`` the data is laid
out as:

    <root>/
      libero_90/<TASK_NAME>_demo.hdf5   (90 task files)
      libero_10/<TASK_NAME>_demo.hdf5   (10 task files)

Every ``.hdf5`` file represents *one task*.  Inside the file, demos live under
the group ``/data``::

    /data/
      demo_0/
        obs/
          agentview_rgb        (T, H, W, 3)  uint8
          eye_in_hand_rgb      (T, H, W, 3)  uint8
          ee_pos               (T, 3)        float (meters, robot base frame)
          ee_ori               (T, 3)        float (axis-angle)
          gripper_states       (T, 2)        float
          joint_states         (T, 7)        float
        actions                (T, 7)
        dones / rewards / states
      demo_1/...

The agent-view RGB images are stored *vertically flipped* by robosuite; we flip
them on read so depth estimators (and any visual inspection) see natural
orientation.

Native depth
------------
LIBERO does **not** ship sensor depth.  When a depth-generation step has been
run (``python -m lapa_geom.cli generate-depth …``) the per-frame depth maps
are stored under::

    <generated_depth_root>/<task_name>/<demo_id>/<frame_idx>.npy

If both ``frame_idx`` and ``frame_idx + 1`` are present on disk the adapter
attaches them as ``depth_t`` / ``depth_t1`` and tags the sample's metadata
with ``depth_source = "generated_depth_anything_v2"``.  Otherwise depth fields
remain ``None`` and the sample is RGB-only.

Trajectory definition
---------------------
A trajectory is one demo within one task.  ``trajectory_id`` has the form
``"<task_stem>/<demo_name>"`` (e.g. ``"KITCHEN_SCENE1_open_the_top_drawer.../demo_3"``).
Pairs ``(t, t+1)`` never cross demo or task boundaries.

Validation split
----------------
``config.split`` accepts ``"train"`` / ``"validation"`` (with ``"val"`` /
``"training"`` / ``"testing"`` aliases).  The split is deterministic and
**per-task**: demos within each task are sorted by their numeric demo index;
the last ``_VALIDATION_FRACTION`` (10%) become the validation split, the
remainder the training split.  This guarantees identical demos go to the same
split regardless of file-system order, with no RNG dependence.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Iterator, NamedTuple, Optional

import numpy as np

from .base import BaseDatasetAdapter
from .sample import FramePairSample
from ..config import DatasetConfig

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

DATASET_NAME = "libero100"

# Fraction of demos (per task) reserved for each evaluation split.
# Layout per task (50 demos): [train | validation (last 10%) | test (10% before val)].
_VALIDATION_FRACTION: float = 0.10
_TEST_FRACTION: float = 0.10

# Subdirectories under <root> that hold the .hdf5 files for LIBERO-100.
_TASK_SUBDIRS: tuple[str, ...] = ("libero_90", "libero_10")

# Pattern used to discover ``.hdf5`` task files.
_TASK_PATTERN: re.Pattern[str] = re.compile(r".*_demo\.hdf5$")

# Pattern used to extract the integer demo index from a group name like ``demo_3``.
_DEMO_PATTERN: re.Pattern[str] = re.compile(r"^demo_(\d+)$")

# CALVIN-compatible 15-dim layout we synthesise so GroundTruthComputer works
# unchanged: [0:3]=ee_pos (m), [3:6]=ee_ori (axis-angle), [6]=gripper width,
# [7:14]=joint angles, [14]=0 placeholder.
_ROBOT_OBS_DIM: int = 15

_SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "training": "train",
    "val": "validation",
    "validation": "validation",
    "test": "test",
    "testing": "test",
}

# Tag stored in ``sample.metadata['depth_source']`` when depth is loaded from
# the generated-depth tree.
GENERATED_DEPTH_TAG: str = "generated_depth_anything_v2"


# ---------------------------------------------------------------------------
# Internal index record
# ---------------------------------------------------------------------------


class _PairRecord(NamedTuple):
    """One consecutive (t, t+1) pair entry in the pre-built index."""

    trajectory_id: str
    """``"<task_stem>/<demo_name>"`` identifier."""

    task_file: Path
    """Absolute path to the .hdf5 file for the enclosing task."""

    task_name: str
    """Task stem (file name without ``_demo.hdf5``)."""

    demo_name: str
    """Demo group name inside the .hdf5 (e.g. ``"demo_3"``)."""

    step_t: int
    """Frame index ``t`` within the demo."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _task_stem(path: Path) -> str:
    """Strip the trailing ``_demo.hdf5`` suffix to get the human task name."""
    name = path.name
    if name.endswith("_demo.hdf5"):
        return name[: -len("_demo.hdf5")]
    return path.stem


def _discover_task_files(root: Path) -> list[Path]:
    """Return all LIBERO-100 task ``.hdf5`` files under *root*, sorted."""
    files: list[Path] = []
    for sub in _TASK_SUBDIRS:
        sub_dir = root / sub
        if not sub_dir.is_dir():
            continue
        for p in sub_dir.iterdir():
            if _TASK_PATTERN.match(p.name):
                files.append(p)
    files.sort()
    return files


def _list_demo_names(h5_file: "h5py.File") -> list[str]:
    """Return all ``demo_*`` group names from a LIBERO ``.hdf5`` file, sorted by index."""
    if "data" not in h5_file:
        return []
    names = [name for name in h5_file["data"].keys() if _DEMO_PATTERN.match(name)]
    names.sort(key=lambda n: int(_DEMO_PATTERN.match(n).group(1)))
    return names


def _split_demos(demo_names: list[str], split: str) -> list[str]:
    """Return the subset of *demo_names* belonging to *split*.

    Three-way split, deterministic and per-task:
      - last ``_VALIDATION_FRACTION`` demos -> validation
      - the ``_TEST_FRACTION`` demos before validation -> test
      - the rest -> train
    Tasks with fewer than 3 demos cannot produce non-empty val+test sets;
    they fall back to all-train.
    """
    n = len(demo_names)
    if n == 0:
        return []
    if n < 3:
        return demo_names if split == "train" else []
    n_val = max(1, int(np.ceil(n * _VALIDATION_FRACTION)))
    n_test = max(1, int(np.ceil(n * _TEST_FRACTION)))
    n_train = n - n_val - n_test
    if split == "train":
        return demo_names[:n_train]
    if split == "test":
        return demo_names[n_train : n_train + n_test]
    return demo_names[n_train + n_test :]


def _build_robot_obs(
    ee_pos: np.ndarray,
    ee_ori: np.ndarray,
    gripper: np.ndarray,
    joints: np.ndarray,
) -> np.ndarray:
    """Synthesise a 15-dim CALVIN-compatible robot observation vector for one timestep.

    Args:
        ee_pos:  (3,) end-effector XYZ in metres (robot base frame).
        ee_ori:  (3,) axis-angle orientation.
        gripper: (k,) gripper state vector; first element used as scalar opening.
        joints:  (n,) joint angles; first 7 used (zero-padded if shorter).

    Returns:
        ``(15,)`` ``float32`` array; layout ``[ee_pos | ee_ori | gripper | joints[:7] | 0]``.
    """
    out = np.zeros(_ROBOT_OBS_DIM, dtype=np.float32)
    out[0:3] = ee_pos.astype(np.float32, copy=False)[:3]
    out[3:6] = ee_ori.astype(np.float32, copy=False)[:3]
    out[6] = float(gripper.flat[0]) if gripper.size > 0 else 0.0
    j = joints.astype(np.float32, copy=False).reshape(-1)
    take = min(7, j.shape[0])
    out[7 : 7 + take] = j[:take]
    return out


def _maybe_load_generated_depth(
    generated_root: Optional[Path],
    task_name: str,
    demo_name: str,
    step_t: int,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Try to load generated depth for frames ``step_t`` and ``step_t + 1``.

    Returns ``(None, None)`` unless **both** ``.npy`` files exist, mirroring
    the FramePairSample invariant that depth must be present for both frames
    or neither.
    """
    if generated_root is None:
        return None, None
    demo_dir = generated_root / task_name / demo_name
    p_t = demo_dir / f"{step_t:06d}.npy"
    p_t1 = demo_dir / f"{step_t + 1:06d}.npy"
    if not (p_t.exists() and p_t1.exists()):
        return None, None
    try:
        d_t = np.load(p_t).astype(np.float32, copy=False)
        d_t1 = np.load(p_t1).astype(np.float32, copy=False)
    except Exception as exc:  # noqa: BLE001
        _logger.warning("Failed loading generated depth %s/%s: %s", task_name, demo_name, exc)
        return None, None
    return d_t, d_t1


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class LiberoAdapter(BaseDatasetAdapter):
    """Adapter for the LIBERO-100 dataset (``libero_90`` + ``libero_10``).

    Args:
        config:                Standard :class:`DatasetConfig`.  ``config.root``
                               must point to the directory that contains
                               ``libero_90/`` and/or ``libero_10/`` subdirectories.
        generated_depth_root:  Optional directory under which per-frame depth
                               ``.npy`` files were written by ``generate-depth``.
                               When provided, depth fields are populated whenever
                               both ``t`` and ``t+1`` ``.npy`` files exist.
        flip_vertical:         When True (default) the LIBERO agent-view RGB is
                               flipped vertically on read to undo the robosuite
                               render orientation.

    The constructor scans every ``.hdf5`` task file once to enumerate demos and
    their lengths; pixel data is read lazily during iteration.
    """

    DATASET_NAME = DATASET_NAME

    def __init__(
        self,
        config: DatasetConfig,
        *,
        generated_depth_root: Optional[Path] = None,
        flip_vertical: bool = True,
    ) -> None:
        super().__init__(config)
        self.generated_depth_root = (
            Path(generated_depth_root) if generated_depth_root is not None else None
        )
        self.flip_vertical = flip_vertical
        self._index: list[_PairRecord] = self._build_index()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._index)

    @property
    def dataset_name(self) -> str:
        return self.DATASET_NAME

    def validate(self) -> bool:
        if not (self.config.root.exists() and self.config.root.is_dir()):
            return False
        files = _discover_task_files(self.config.root)
        return len(files) > 0

    def __iter__(self) -> Iterator[FramePairSample]:
        # Import h5py lazily so unit tests that don't iterate don't pay the cost.
        import h5py  # noqa: PLC0415

        # Group records by file so we open each .hdf5 only once.
        current_file: Optional[Path] = None
        h5: Optional[h5py.File] = None
        try:
            for record in self._index:
                if current_file != record.task_file:
                    if h5 is not None:
                        h5.close()
                    h5 = h5py.File(record.task_file, "r")
                    current_file = record.task_file
                yield self._build_sample(h5, record)
        finally:
            if h5 is not None:
                h5.close()

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def _resolve_split(self) -> str:
        return _SPLIT_ALIASES.get(self.config.split, self.config.split)

    def _build_index(self) -> list[_PairRecord]:
        if not self.config.root.is_dir():
            return []
        try:
            import h5py  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "h5py is required for LIBERO support. Install with `pip install h5py`."
            ) from exc

        split = self._resolve_split()
        if split not in ("train", "validation", "test"):
            _logger.warning(
                "Unknown LIBERO split %r; defaulting to 'train'.", self.config.split
            )
            split = "train"

        task_files = _discover_task_files(self.config.root)
        pairs: list[_PairRecord] = []
        stride = max(1, int(self.config.stride))

        for task_file in task_files:
            task_name = _task_stem(task_file)
            try:
                with h5py.File(task_file, "r") as h5:
                    demo_names = _list_demo_names(h5)
                    selected = _split_demos(demo_names, split)
                    for demo_name in selected:
                        demo_grp = h5["data"][demo_name]
                        # Length is determined by ee_pos to be safe across versions.
                        if "obs" not in demo_grp or "ee_pos" not in demo_grp["obs"]:
                            continue
                        n_frames = int(demo_grp["obs"]["ee_pos"].shape[0])
                        traj_id = f"{task_name}/{demo_name}"
                        i = 0
                        while i + 1 < n_frames:
                            pairs.append(
                                _PairRecord(
                                    trajectory_id=traj_id,
                                    task_file=task_file,
                                    task_name=task_name,
                                    demo_name=demo_name,
                                    step_t=i,
                                )
                            )
                            i += stride
            except Exception as exc:  # noqa: BLE001
                _logger.warning("Skipping task file %s: %s", task_file, exc)

        if self.config.max_samples is not None:
            pairs = pairs[: self.config.max_samples]
        return pairs

    # ------------------------------------------------------------------
    # Sample construction
    # ------------------------------------------------------------------

    def _build_sample(self, h5: Any, record: _PairRecord) -> FramePairSample:
        demo_grp = h5["data"][record.demo_name]
        obs_grp = demo_grp["obs"]
        t = record.step_t

        rgb_t = np.asarray(obs_grp["agentview_rgb"][t])
        rgb_t1 = np.asarray(obs_grp["agentview_rgb"][t + 1])
        if self.flip_vertical:
            rgb_t = rgb_t[::-1].copy()
            rgb_t1 = rgb_t1[::-1].copy()
        # Ensure dtype is uint8 as required by the FramePairSample contract.
        if rgb_t.dtype != np.uint8:
            rgb_t = rgb_t.astype(np.uint8)
            rgb_t1 = rgb_t1.astype(np.uint8)

        ee_pos = np.asarray(obs_grp["ee_pos"])
        ee_ori = np.asarray(obs_grp.get("ee_ori", np.zeros((ee_pos.shape[0], 3), dtype=np.float32)))
        gripper = np.asarray(obs_grp.get("gripper_states", np.zeros((ee_pos.shape[0], 2), dtype=np.float32)))
        joints = np.asarray(obs_grp.get("joint_states", np.zeros((ee_pos.shape[0], 7), dtype=np.float32)))

        robot_obs_t = _build_robot_obs(ee_pos[t], ee_ori[t], gripper[t], joints[t])
        robot_obs_t1 = _build_robot_obs(ee_pos[t + 1], ee_ori[t + 1], gripper[t + 1], joints[t + 1])

        action_t: Optional[np.ndarray] = None
        if "actions" in demo_grp:
            action_t = np.asarray(demo_grp["actions"][t]).astype(np.float32, copy=False)

        depth_t, depth_t1 = _maybe_load_generated_depth(
            self.generated_depth_root, record.task_name, record.demo_name, t
        )

        metadata: dict[str, Any] = {
            "task_name": record.task_name,
            "demo_name": record.demo_name,
            "source_file": str(record.task_file),
        }
        if "eye_in_hand_rgb" in obs_grp:
            wrist_t = np.asarray(obs_grp["eye_in_hand_rgb"][t])
            wrist_t1 = np.asarray(obs_grp["eye_in_hand_rgb"][t + 1])
            if self.flip_vertical:
                wrist_t = wrist_t[::-1].copy()
                wrist_t1 = wrist_t1[::-1].copy()
            metadata["rgb_gripper_t"] = wrist_t
            metadata["rgb_gripper_t1"] = wrist_t1
        if depth_t is not None:
            metadata["depth_source"] = GENERATED_DEPTH_TAG

        sample_id = f"{DATASET_NAME}__{record.trajectory_id}__t{t:06d}"
        return FramePairSample(
            rgb_t=rgb_t,
            rgb_t1=rgb_t1,
            depth_t=depth_t,
            depth_t1=depth_t1,
            robot_obs_t=robot_obs_t,
            robot_obs_t1=robot_obs_t1,
            action_t=action_t,
            trajectory_id=record.trajectory_id,
            timestep=t,
            dataset_name=DATASET_NAME,
            sample_id=sample_id,
            metadata=metadata,
        )
