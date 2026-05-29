"""Unit tests for the LIBERO-100 adapter and split logic."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from lapa_geom.config import DatasetConfig
from lapa_geom.data.libero_adapter import (
    GENERATED_DEPTH_TAG,
    LiberoAdapter,
    _split_demos,
    _task_stem,
)
from lapa_geom.data.sample import FramePairSample


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_demo(group: h5py.Group, n_frames: int, base_pos: float = 0.0) -> None:
    """Populate one ``demo_*`` group with synthetic LIBERO-shaped data."""
    obs = group.create_group("obs")
    rng = np.random.default_rng(int(base_pos * 1000) & 0xFFFF)
    obs.create_dataset(
        "agentview_rgb", data=rng.integers(0, 256, (n_frames, 8, 8, 3), dtype=np.uint8)
    )
    obs.create_dataset(
        "eye_in_hand_rgb", data=rng.integers(0, 256, (n_frames, 8, 8, 3), dtype=np.uint8)
    )
    pos = np.linspace(base_pos, base_pos + 0.001 * n_frames, n_frames)
    ee_pos = np.stack([pos, pos * 0.5, pos * 0.0 + 1.1], axis=1)
    obs.create_dataset("ee_pos", data=ee_pos)
    obs.create_dataset("ee_ori", data=np.zeros((n_frames, 3)))
    obs.create_dataset("gripper_states", data=np.zeros((n_frames, 2)))
    obs.create_dataset("joint_states", data=np.zeros((n_frames, 7)))
    group.create_dataset("actions", data=np.zeros((n_frames, 7)))


@pytest.fixture
def libero_root(tmp_path: Path) -> Path:
    """Build a minimal libero_90 + libero_10 layout with two demos per task."""
    for sub, n_tasks, demos_per_task, frames in [
        ("libero_90", 2, 4, 6),  # 4 demos => 1 val (ceil(0.4)=1), 3 train
        ("libero_10", 1, 4, 6),
    ]:
        d = tmp_path / sub
        d.mkdir()
        for ti in range(n_tasks):
            f = d / f"TASK_{sub}_{ti}_demo.hdf5"
            with h5py.File(f, "w") as h:
                data = h.create_group("data")
                # Use non-sorted insertion order to verify our index sort.
                order = [0, 2, 1, 3][:demos_per_task]
                for di in order:
                    _make_demo(data.create_group(f"demo_{di}"), frames, base_pos=di * 0.1)
    return tmp_path


# ---------------------------------------------------------------------------
# Helper-level tests
# ---------------------------------------------------------------------------


def test_task_stem_strips_demo_suffix() -> None:
    assert _task_stem(Path("/x/y/MY_TASK_demo.hdf5")) == "MY_TASK"


def test_split_demos_train_validation_partition() -> None:
    demos = [f"demo_{i}" for i in range(10)]
    train = _split_demos(demos, "train")
    val = _split_demos(demos, "validation")
    assert len(train) + len(val) == 10
    # Validation is the tail; deterministic.
    assert val == ["demo_9"]
    assert train == demos[:9]


def test_split_demos_handles_small_task() -> None:
    # 2 demos -> 1 val, 1 train.
    demos = ["demo_0", "demo_1"]
    assert _split_demos(demos, "validation") == ["demo_1"]
    assert _split_demos(demos, "train") == ["demo_0"]
    # 1 demo -> all train, no val.
    assert _split_demos(["demo_0"], "validation") == []
    assert _split_demos(["demo_0"], "train") == ["demo_0"]


# ---------------------------------------------------------------------------
# Adapter behaviour
# ---------------------------------------------------------------------------


def test_validate_true_on_real_layout(libero_root: Path) -> None:
    cfg = DatasetConfig(name="libero100", root=libero_root, split="train")
    adapter = LiberoAdapter(cfg)
    assert adapter.validate() is True


def test_validate_false_on_empty_root(tmp_path: Path) -> None:
    cfg = DatasetConfig(name="libero100", root=tmp_path, split="train")
    adapter = LiberoAdapter(cfg)
    assert adapter.validate() is False


def test_iter_yields_framepair_samples(libero_root: Path) -> None:
    cfg = DatasetConfig(name="libero100", root=libero_root, split="train")
    adapter = LiberoAdapter(cfg)
    samples = list(adapter)
    assert len(samples) > 0
    assert len(samples) == len(adapter)
    for s in samples:
        assert isinstance(s, FramePairSample)
        assert s.dataset_name == "libero100"
        assert s.rgb_t.dtype == np.uint8
        assert s.rgb_t.shape == s.rgb_t1.shape
        assert s.robot_obs_t is not None and s.robot_obs_t.shape == (15,)
        assert s.depth_t is None  # no generated depth in this fixture


def test_train_val_partition_is_disjoint(libero_root: Path) -> None:
    cfg_train = DatasetConfig(name="libero100", root=libero_root, split="train")
    cfg_val = DatasetConfig(name="libero100", root=libero_root, split="validation")
    train_ids = {s.trajectory_id for s in LiberoAdapter(cfg_train)}
    val_ids = {s.trajectory_id for s in LiberoAdapter(cfg_val)}
    assert train_ids and val_ids
    assert train_ids.isdisjoint(val_ids)


def test_pairs_never_cross_demo_boundary(libero_root: Path) -> None:
    cfg = DatasetConfig(name="libero100", root=libero_root, split="train")
    adapter = LiberoAdapter(cfg)
    for s in adapter:
        # Reconstruct demo length: 6 frames -> max valid step_t = 4 (pair (4,5))
        assert s.timestep < 5


def test_max_samples_is_respected(libero_root: Path) -> None:
    cfg = DatasetConfig(name="libero100", root=libero_root, split="train", max_samples=3)
    adapter = LiberoAdapter(cfg)
    assert len(adapter) == 3


def test_generated_depth_is_attached_when_present(libero_root: Path, tmp_path: Path) -> None:
    cfg = DatasetConfig(name="libero100", root=libero_root, split="train", max_samples=1)
    adapter_no_depth = LiberoAdapter(cfg)
    sample = next(iter(adapter_no_depth))

    # Build a generated_depth tree containing exactly the two frames of *sample*.
    depth_root = tmp_path / "generated_depth"
    demo_dir = depth_root / sample.metadata["task_name"] / sample.metadata["demo_name"]
    demo_dir.mkdir(parents=True)
    np.save(demo_dir / f"{sample.timestep:06d}.npy", np.full((8, 8), 0.25, np.float32))
    np.save(demo_dir / f"{sample.timestep + 1:06d}.npy", np.full((8, 8), 0.5, np.float32))

    cfg2 = DatasetConfig(name="libero100", root=libero_root, split="train", max_samples=1)
    adapter_with_depth = LiberoAdapter(cfg2, generated_depth_root=depth_root)
    s = next(iter(adapter_with_depth))
    assert s.depth_t is not None and s.depth_t1 is not None
    assert s.depth_t.shape == (8, 8)
    assert s.metadata["depth_source"] == GENERATED_DEPTH_TAG


def test_translation_magnitude_is_consistent_with_ee_pos(libero_root: Path) -> None:
    """Verify CALVIN-compatible robot_obs layout produces correct translation GT."""
    from lapa_geom.config import MetricConfig
    from lapa_geom.metrics.gt_computer import GroundTruthComputer

    cfg = DatasetConfig(name="libero100", root=libero_root, split="train", max_samples=4)
    adapter = LiberoAdapter(cfg)
    computer = GroundTruthComputer.from_config(
        MetricConfig(
            compute_translation=True,
            compute_gripper=False,
            compute_depth_change=False,
            compute_translation_direction=True,
            translation_direction_epsilon_mm=0.0,
        ),
        strict=False,
    )
    for s in adapter:
        m = computer.compute(s)
        delta = s.robot_obs_t1[:3] - s.robot_obs_t[:3]
        expected_mm = float(np.linalg.norm(delta)) * 1000.0
        assert m.translation_mag_mm == pytest.approx(expected_mm, rel=1e-5, abs=1e-6)
