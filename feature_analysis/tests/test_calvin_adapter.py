"""Tests for the CalvinAdapter dataset layer.

Uses synthetic CALVIN-like .npz fixtures built in temporary directories.
No real CALVIN data is required.

Directory layout created by the ``calvin_root`` fixture:
    <tmp>/
      training/
        episode_0000000.npz  ... episode_0000004.npz   (5 valid files, 1 trajectory)
        ep_start_end_ids.npy  (single trajectory: [0, 4])

Additional fixtures build specialised directories for edge-case tests.

Assumption about CALVIN field shapes (mirrors real dataset):
    rgb_static:    (200, 200, 3) uint8
    rgb_gripper:   (84, 84, 3)  uint8
    depth_static:  (200, 200)   float32
    depth_gripper: (84, 84)     float32
    robot_obs:     (15,)        float32
    actions:       (7,)         float32
    rel_actions:   (7,)         float32
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lapa_geom.config import DatasetConfig
from lapa_geom.data.calvin_adapter import (
    CalvinAdapter,
    build_trajectory_lookup,
    trajectory_id_for_pair,
)
from lapa_geom.data.sample import FramePairSample


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _write_episode(
    path: Path,
    *,
    seed: int = 0,
    missing_field: str | None = None,
) -> None:
    """Write a synthetic CALVIN episode .npz file.

    Args:
        path:          Destination path (parent dir must exist).
        seed:          RNG seed for deterministic but varied data.
        missing_field: If set, omit this field to simulate a malformed file.
    """
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {
        "rgb_static": rng.integers(0, 255, (200, 200, 3), dtype=np.uint8),
        "rgb_gripper": rng.integers(0, 255, (84, 84, 3), dtype=np.uint8),
        "depth_static": rng.random((200, 200)).astype(np.float32),
        "depth_gripper": rng.random((84, 84)).astype(np.float32),
        "robot_obs": rng.random(15).astype(np.float32),
        "actions": rng.random(7).astype(np.float32),
        "rel_actions": rng.random(7).astype(np.float32),
    }
    if missing_field is not None:
        del data[missing_field]
    np.savez(path, **data)


def _make_calvin_split(
    tmp_path: Path,
    split_name: str,
    n_steps: int,
    n_trajectories: int = 1,
    missing_field: str | None = None,
    missing_at_step: int | None = None,
) -> Path:
    """Create a synthetic CALVIN split directory.

    Args:
        tmp_path:         Temporary root directory.
        split_name:       Name of the split subdirectory (e.g. ``'training'``).
        n_steps:          Total number of episode files to write.
        n_trajectories:   How many equal-length trajectories to define in the
                          index file.  Files are divided evenly.
        missing_field:    If set alongside missing_at_step, that specific file
                          will be written without this field.
        missing_at_step:  File index (0-based) at which to apply missing_field.

    Returns:
        The root ``tmp_path`` (parent of the split directory).
    """
    split_dir = tmp_path / split_name
    split_dir.mkdir(parents=True)

    for i in range(n_steps):
        is_malformed = (missing_field is not None) and (i == missing_at_step)
        _write_episode(
            split_dir / f"episode_{i:07d}.npz",
            seed=i,
            missing_field=missing_field if is_malformed else None,
        )

    # Build ep_start_end_ids.npy.
    # Divides n_steps as evenly as possible across n_trajectories.
    rows: list[list[int]] = []
    steps_per_traj = n_steps // n_trajectories
    for t in range(n_trajectories):
        start = t * steps_per_traj
        end = start + steps_per_traj - 1
        rows.append([start, end])
    np.save(split_dir / "ep_start_end_ids.npy", np.array(rows))

    return tmp_path


# ---------------------------------------------------------------------------
# pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def calvin_root(tmp_path: Path) -> Path:
    """Synthetic CALVIN root with one 5-step training trajectory."""
    return _make_calvin_split(tmp_path, "training", n_steps=5)


@pytest.fixture
def calvin_root_no_index(tmp_path: Path) -> Path:
    """Synthetic CALVIN root without ep_start_end_ids.npy (fallback mode)."""
    split_dir = (tmp_path / "training")
    split_dir.mkdir()
    for i in range(4):
        _write_episode(split_dir / f"episode_{i:07d}.npz", seed=i)
    # Deliberately do NOT write ep_start_end_ids.npy.
    return tmp_path


@pytest.fixture
def calvin_root_two_trajs(tmp_path: Path) -> Path:
    """Synthetic CALVIN root with two 3-step trajectories (6 files total)."""
    return _make_calvin_split(tmp_path, "training", n_steps=6, n_trajectories=2)


@pytest.fixture
def calvin_root_malformed(tmp_path: Path) -> Path:
    """Synthetic CALVIN root where file index 2 is missing 'robot_obs'."""
    return _make_calvin_split(
        tmp_path,
        "training",
        n_steps=5,
        missing_field="robot_obs",
        missing_at_step=2,
    )


# ---------------------------------------------------------------------------
# Construction and index building
# ---------------------------------------------------------------------------


def test_adapter_construction_succeeds_on_valid_root(calvin_root: Path) -> None:
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    assert isinstance(adapter, CalvinAdapter)


def test_adapter_construction_succeeds_on_nonexistent_root() -> None:
    """Construction must not raise even for a missing root; index is empty."""
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=Path("/nonexistent/xyz"), split="training")
    )
    assert len(adapter) == 0


def test_adapter_construction_with_split_alias(calvin_root: Path) -> None:
    """config.split='train' should resolve to the 'training' directory."""
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="train"))
    assert len(adapter) > 0


def test_len_equals_n_pairs_for_single_traj(calvin_root: Path) -> None:
    """A 5-step trajectory should yield 4 consecutive pairs with stride=1."""
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    assert len(adapter) == 4


def test_len_zero_for_nonexistent_root() -> None:
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=Path("/nonexistent/xyz"), split="training")
    )
    assert len(adapter) == 0


# ---------------------------------------------------------------------------
# Trajectory grouping
# ---------------------------------------------------------------------------


def test_two_trajectories_yield_correct_pair_count(calvin_root_two_trajs: Path) -> None:
    """Two 3-step trajectories -> 2 pairs each -> 4 total pairs."""
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=calvin_root_two_trajs, split="training")
    )
    assert len(adapter) == 4


def test_no_index_file_fallback(calvin_root_no_index: Path) -> None:
    """Without ep_start_end_ids.npy, all files form one trajectory."""
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=calvin_root_no_index, split="training")
    )
    # 4 files -> 3 pairs
    assert len(adapter) == 3


# ---------------------------------------------------------------------------
# Iteration and FramePairSample content
# ---------------------------------------------------------------------------


def test_iter_yields_frame_pair_samples(calvin_root: Path) -> None:
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    samples = list(adapter)
    assert all(isinstance(s, FramePairSample) for s in samples)


def test_iter_yields_correct_count(calvin_root: Path) -> None:
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    assert len(list(adapter)) == 4


def test_samples_dataset_name_is_calvin(calvin_root: Path) -> None:
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    for s in adapter:
        assert s.dataset_name == "calvin"


def test_samples_have_correct_rgb_shape(calvin_root: Path) -> None:
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    s = next(iter(adapter))
    assert s.rgb_t.shape == (200, 200, 3)
    assert s.rgb_t1.shape == (200, 200, 3)
    assert s.rgb_t.dtype == np.uint8


def test_samples_have_depth(calvin_root: Path) -> None:
    """All synthetic fixtures include depth_static; has_depth should be True."""
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    s = next(iter(adapter))
    assert s.has_depth is True
    assert s.depth_t is not None
    assert s.depth_t.shape == (200, 200)
    assert s.depth_t.dtype == np.float32


def test_samples_have_robot_obs(calvin_root: Path) -> None:
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    s = next(iter(adapter))
    assert s.has_robot_obs is True
    assert s.robot_obs_t.shape == (15,)
    assert s.robot_obs_t1.shape == (15,)


def test_samples_have_action(calvin_root: Path) -> None:
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    s = next(iter(adapter))
    assert s.action_t is not None
    assert s.action_t.shape == (7,)


def test_samples_timestep_increments(calvin_root: Path) -> None:
    """With stride=1, step_t values within one trajectory are 0,1,2,3
    (file-index offsets from the episode start).
    """
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    timesteps = [s.timestep for s in adapter]
    assert timesteps == [0, 1, 2, 3]


def test_samples_are_consecutive_pairs(calvin_root: Path) -> None:
    """Each sample's rgb_t1 should match the rgb_t of the next sample
    when stride=1, because pairs overlap by one frame.

    Assumption: consecutive pairs (t,t+1) and (t+1,t+2) share frame t+1.
    """
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    samples = list(adapter)
    for i in range(len(samples) - 1):
        np.testing.assert_array_equal(
            samples[i].rgb_t1,
            samples[i + 1].rgb_t,
            err_msg=(
                f"Sample {i} rgb_t1 should equal sample {i+1} rgb_t "
                "(consecutive frame overlap with stride=1)"
            ),
        )


# ---------------------------------------------------------------------------
# Sample ID format
# ---------------------------------------------------------------------------


def test_sample_id_format(calvin_root: Path) -> None:
    """sample_id must embed the trajectory_id and timestep in a stable format."""
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    s = next(iter(adapter))
    # Expected format: calvin__{trajectory_id}__t{step:06d}
    assert s.sample_id.startswith("calvin__")
    assert "__t" in s.sample_id
    assert s.trajectory_id in s.sample_id


def test_sample_ids_are_unique(calvin_root: Path) -> None:
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    ids = [s.sample_id for s in adapter]
    assert len(ids) == len(set(ids)), "sample_ids must be unique across all samples"


# ---------------------------------------------------------------------------
# Metadata content
# ---------------------------------------------------------------------------


def test_metadata_contains_source_files(calvin_root: Path) -> None:
    """metadata must carry source file paths for debugging."""
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    s = next(iter(adapter))
    assert "source_file_t" in s.metadata
    assert "source_file_t1" in s.metadata
    assert s.metadata["source_file_t"].endswith(".npz")
    assert s.metadata["source_file_t1"].endswith(".npz")


def test_metadata_contains_gripper_frames(calvin_root: Path) -> None:
    """Gripper camera frames are stored in metadata when present in the file."""
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    s = next(iter(adapter))
    assert "rgb_gripper_t" in s.metadata
    assert "rgb_gripper_t1" in s.metadata
    assert s.metadata["rgb_gripper_t"].shape == (84, 84, 3)


def test_metadata_contains_rel_action(calvin_root: Path) -> None:
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    s = next(iter(adapter))
    assert "rel_action_t" in s.metadata
    assert s.metadata["rel_action_t"].shape == (7,)


def test_metadata_source_files_are_different(calvin_root: Path) -> None:
    """source_file_t and source_file_t1 must point to different episode files."""
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    s = next(iter(adapter))
    assert s.metadata["source_file_t"] != s.metadata["source_file_t1"]


# ---------------------------------------------------------------------------
# stride behaviour
# ---------------------------------------------------------------------------


def test_stride_2_halves_pair_count(calvin_root: Path) -> None:
    """
    5-step trajectory (indices 0-4) with stride=2:
      candidate starts: 0, 2  -> pairs (0,1), (2,3)  -> 2 pairs
      (start=4 is skipped because 4+1=5 > end=4)
    """
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=calvin_root, split="training", stride=2)
    )
    assert len(adapter) == 2


def test_stride_2_yields_correct_timesteps(calvin_root: Path) -> None:
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=calvin_root, split="training", stride=2)
    )
    timesteps = [s.timestep for s in adapter]
    assert timesteps == [0, 2]


def test_stride_4_yields_one_pair(calvin_root: Path) -> None:
    """5-step trajectory with stride=4: only pair starting at 0 fits (0+1<=4)."""
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=calvin_root, split="training", stride=4)
    )
    assert len(adapter) == 1


def test_stride_must_be_at_least_1() -> None:
    from pydantic import ValidationError
    with pytest.raises(ValidationError, match="stride"):
        DatasetConfig(name="calvin", root=Path("/tmp"), stride=0)


# ---------------------------------------------------------------------------
# max_samples behaviour
# ---------------------------------------------------------------------------


def test_max_samples_truncates_index(calvin_root: Path) -> None:
    """max_samples=2 must cap the returned pairs at 2."""
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=calvin_root, split="training", max_samples=2)
    )
    assert len(adapter) == 2
    samples = list(adapter)
    assert len(samples) == 2


def test_max_samples_larger_than_available(calvin_root: Path) -> None:
    """max_samples larger than the total pair count must not error."""
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=calvin_root, split="training", max_samples=100)
    )
    assert len(adapter) == 4  # only 4 pairs exist


def test_max_samples_1(calvin_root: Path) -> None:
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=calvin_root, split="training", max_samples=1)
    )
    assert len(adapter) == 1
    samples = list(adapter)
    assert len(samples) == 1


def test_max_samples_must_be_at_least_1() -> None:
    from pydantic import ValidationError
    with pytest.raises(ValidationError, match="max_samples"):
        DatasetConfig(name="calvin", root=Path("/tmp"), max_samples=0)


# ---------------------------------------------------------------------------
# validate()
# ---------------------------------------------------------------------------


def test_validate_returns_true_for_valid_root(calvin_root: Path) -> None:
    adapter = CalvinAdapter(DatasetConfig(name="calvin", root=calvin_root, split="training"))
    assert adapter.validate() is True


def test_validate_returns_false_for_nonexistent_root() -> None:
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=Path("/nonexistent/xyz"), split="training")
    )
    assert adapter.validate() is False


def test_validate_returns_false_for_wrong_split(calvin_root: Path) -> None:
    """Split 'validation' does not exist in our fixture; validate must return False."""
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=calvin_root, split="validation")
    )
    assert adapter.validate() is False


# ---------------------------------------------------------------------------
# Malformed file handling
# ---------------------------------------------------------------------------


def test_malformed_file_raises_value_error_at_iter_time(
    calvin_root_malformed: Path,
) -> None:
    """
    A file missing 'robot_obs' (a required field) must raise ValueError when
    that pair is iterated, NOT silently skip or corrupt the sample.

    The malformed file is at index 2 (episode_0000002.npz), which is used in
    pairs (1,2) and (2,3).  Pair index 0 (files 0,1) loads cleanly.
    """
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=calvin_root_malformed, split="training")
    )
    # First pair (files 0 and 1) should be fine.
    it = iter(adapter)
    s0 = next(it)
    assert isinstance(s0, FramePairSample)

    # Second pair (files 1 and 2) – file 2 is malformed – must raise.
    with pytest.raises(ValueError, match="robot_obs"):
        next(it)


# ---------------------------------------------------------------------------
# Two-trajectory indexing correctness
# ---------------------------------------------------------------------------


def test_two_traj_trajectory_ids_are_distinct(calvin_root_two_trajs: Path) -> None:
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=calvin_root_two_trajs, split="training")
    )
    traj_ids = {s.trajectory_id for s in adapter}
    assert len(traj_ids) == 2, "Expected distinct trajectory IDs for 2 trajectories"


def test_two_traj_no_cross_boundary_pairs(calvin_root_two_trajs: Path) -> None:
    """
    Pairs must not cross trajectory boundaries.
    With 2 trajectories of 3 steps each (files 0-2 and 3-5), the pair
    (step 2 in traj 0, step 0 in traj 1) must NOT appear.

    Assumption: ep_start_end_ids.npy correctly encodes [0,2] and [3,5].
    """
    adapter = CalvinAdapter(
        DatasetConfig(name="calvin", root=calvin_root_two_trajs, split="training")
    )
    samples = list(adapter)
    for s in samples:
        # Both frames must come from the same trajectory.
        # We verify this indirectly: source_file_t and source_file_t1 must
        # both have consecutive file indices within the trajectory.
        ft = Path(s.metadata["source_file_t"])
        ft1 = Path(s.metadata["source_file_t1"])
        # Extract file indices from the filenames.
        idx_t = int(ft.stem.split("_")[-1])
        idx_t1 = int(ft1.stem.split("_")[-1])
        assert idx_t1 == idx_t + 1, (
            f"Files {ft.name} and {ft1.name} are not consecutive; "
            "this pair may cross a trajectory boundary."
        )


# ===========================================================================
# New tests: trajectory helper functions
# ===========================================================================


class TestBuildTrajectoryLookup:
    """Unit tests for build_trajectory_lookup()."""

    def test_valid_single_episode(self) -> None:
        ids = np.array([[0, 4]], dtype=np.int64)
        result = build_trajectory_lookup(ids)
        assert result == [(0, 4, 0)]

    def test_valid_multiple_episodes(self) -> None:
        ids = np.array([[0, 2], [3, 5], [6, 9]], dtype=np.int64)
        result = build_trajectory_lookup(ids)
        assert result == [(0, 2, 0), (3, 5, 1), (6, 9, 2)]

    def test_large_file_indices(self) -> None:
        """ep_start_end_ids uses global file indices that can be large."""
        ids = np.array([[358482, 361252]], dtype=np.int64)
        result = build_trajectory_lookup(ids)
        assert result == [(358482, 361252, 0)]

    def test_single_step_episode(self) -> None:
        """Episode with start == end has 1 file; valid but yields 0 pairs."""
        ids = np.array([[5, 5]], dtype=np.int64)
        result = build_trajectory_lookup(ids)
        assert result == [(5, 5, 0)]

    def test_end_less_than_start_is_skipped(self) -> None:
        ids = np.array([[3, 1]], dtype=np.int64)
        result = build_trajectory_lookup(ids)
        assert result == [], "Episode with end < start must be skipped"

    def test_mixed_valid_and_invalid_episodes(self) -> None:
        """Bad row is skipped; good rows are kept with original traj_idx."""
        ids = np.array([[0, 4], [9, 5], [10, 14]], dtype=np.int64)
        result = build_trajectory_lookup(ids)
        # Row 1 (9,5) is skipped; rows 0 and 2 survive with their original indices.
        assert result == [(0, 4, 0), (10, 14, 2)]

    def test_wrong_shape_1d_raises(self) -> None:
        ids = np.array([0, 4], dtype=np.int64)
        with pytest.raises(ValueError, match="shape"):
            build_trajectory_lookup(ids)

    def test_wrong_shape_3_columns_raises(self) -> None:
        ids = np.array([[0, 4, 8]], dtype=np.int64)
        with pytest.raises(ValueError, match="shape"):
            build_trajectory_lookup(ids)

    def test_float_dtype_is_cast(self) -> None:
        """Float arrays should be accepted and cast to int64."""
        ids = np.array([[0.0, 4.0], [5.0, 9.0]], dtype=np.float64)
        result = build_trajectory_lookup(ids)
        assert result == [(0, 4, 0), (5, 9, 1)]

    def test_overlapping_episodes_warns(self) -> None:
        """Overlapping episodes must not raise and must return both episodes."""
        ids = np.array([[0, 5], [3, 8]], dtype=np.int64)
        # The overlap warning goes to the logging system, not Python warnings.
        # We only assert that no exception is raised and both rows are returned.
        result = build_trajectory_lookup(ids)
        assert len(result) == 2

    def test_empty_array_returns_empty(self) -> None:
        ids = np.zeros((0, 2), dtype=np.int64)
        result = build_trajectory_lookup(ids)
        assert result == []


class TestTrajectoryIdForPair:
    """Unit tests for trajectory_id_for_pair()."""

    @pytest.fixture
    def three_episodes(self) -> list:
        # Episodes: [0,4], [5,9], [10,14]
        return [(0, 4, 0), (5, 9, 1), (10, 14, 2)]

    def test_pair_inside_first_episode(self, three_episodes: list) -> None:
        assert trajectory_id_for_pair(0, 1, three_episodes) == 0

    def test_pair_inside_second_episode(self, three_episodes: list) -> None:
        assert trajectory_id_for_pair(7, 8, three_episodes) == 1

    def test_pair_inside_last_episode(self, three_episodes: list) -> None:
        assert trajectory_id_for_pair(13, 14, three_episodes) == 2

    def test_pair_at_episode_boundary_is_rejected(self, three_episodes: list) -> None:
        """t=4 is end of episode 0; t1=5 is start of episode 1 -> not valid."""
        assert trajectory_id_for_pair(4, 5, three_episodes) is None

    def test_pair_at_second_boundary_is_rejected(self, three_episodes: list) -> None:
        assert trajectory_id_for_pair(9, 10, three_episodes) is None

    def test_non_consecutive_pair_is_rejected(self, three_episodes: list) -> None:
        """t1 != t+1 must always return None regardless of episode ranges."""
        assert trajectory_id_for_pair(2, 4, three_episodes) is None
        assert trajectory_id_for_pair(2, 0, three_episodes) is None

    def test_gap_of_one_is_rejected(self, three_episodes: list) -> None:
        """t=4, t1=6 skips file 5 — non-consecutive."""
        assert trajectory_id_for_pair(4, 6, three_episodes) is None

    def test_t_at_episode_end_excluded(self, three_episodes: list) -> None:
        """t=4 is the last file of episode 0; pair (4,5) must not belong to ep0."""
        assert trajectory_id_for_pair(4, 5, three_episodes) is None

    def test_first_pair_of_episode(self, three_episodes: list) -> None:
        assert trajectory_id_for_pair(5, 6, three_episodes) == 1

    def test_no_episodes_returns_none(self) -> None:
        assert trajectory_id_for_pair(0, 1, []) is None

    def test_single_episode_boundary(self) -> None:
        ep = [(10, 12, 0)]
        assert trajectory_id_for_pair(10, 11, ep) == 0
        assert trajectory_id_for_pair(11, 12, ep) == 0
        assert trajectory_id_for_pair(12, 13, ep) is None  # t1 beyond end


# ===========================================================================
# New integration tests
# ===========================================================================


class TestCrossEpisodeBoundaryRejection:
    """The adapter must never produce pairs that cross an episode boundary."""

    def test_boundary_pair_absent_from_index(self, tmp_path: Path) -> None:
        """
        Build two episodes: [0, 2] and [3, 5].
        Files 0-5 exist.  The pair (2, 3) straddles the boundary and must not
        appear in the adapter index.
        """
        split_dir = tmp_path / "training"
        split_dir.mkdir()
        for i in range(6):
            _write_episode(split_dir / f"episode_{i:07d}.npz", seed=i)
        # Episode 0: files 0-2; Episode 1: files 3-5
        np.save(split_dir / "ep_start_end_ids.npy", np.array([[0, 2], [3, 5]]))

        adapter = CalvinAdapter(
            DatasetConfig(name="calvin", root=tmp_path, split="training")
        )
        for s in adapter:
            idx_t = int(Path(s.metadata["source_file_t"]).stem.split("_")[-1])
            idx_t1 = int(Path(s.metadata["source_file_t1"]).stem.split("_")[-1])
            assert not (idx_t == 2 and idx_t1 == 3), (
                "Pair (file 2, file 3) crosses the episode boundary and must be absent."
            )

    def test_exactly_four_pairs_two_episodes(self, tmp_path: Path) -> None:
        """Two 3-file episodes -> 2 pairs each -> 4 total (not 5 if boundary excluded)."""
        split_dir = tmp_path / "training"
        split_dir.mkdir()
        for i in range(6):
            _write_episode(split_dir / f"episode_{i:07d}.npz", seed=i)
        np.save(split_dir / "ep_start_end_ids.npy", np.array([[0, 2], [3, 5]]))

        adapter = CalvinAdapter(
            DatasetConfig(name="calvin", root=tmp_path, split="training")
        )
        assert len(adapter) == 4, (
            "Two 3-file episodes yield 2 pairs each = 4 total (boundary pair excluded)."
        )

    def test_trajectory_ids_partition_samples(self, tmp_path: Path) -> None:
        """Every sample's trajectory_id is 'traj_0000' or 'traj_0001', never mixed."""
        split_dir = tmp_path / "training"
        split_dir.mkdir()
        for i in range(6):
            _write_episode(split_dir / f"episode_{i:07d}.npz", seed=i)
        np.save(split_dir / "ep_start_end_ids.npy", np.array([[0, 2], [3, 5]]))

        adapter = CalvinAdapter(
            DatasetConfig(name="calvin", root=tmp_path, split="training")
        )
        traj_ids = {s.trajectory_id for s in adapter}
        assert traj_ids == {"traj_0000", "traj_0001"}


class TestMissingFilesWithinEpisode:
    """Pairs involving a missing file must be silently skipped; others must proceed."""

    def test_missing_middle_file_skips_two_pairs(self, tmp_path: Path) -> None:
        """
        Episode [0, 4] with file 2 deleted on disk.
        Valid pairs: (0,1), (3,4).  Pairs (1,2) and (2,3) are skipped.
        """
        split_dir = tmp_path / "training"
        split_dir.mkdir()
        for i in range(5):
            _write_episode(split_dir / f"episode_{i:07d}.npz", seed=i)
        np.save(split_dir / "ep_start_end_ids.npy", np.array([[0, 4]]))

        # Delete file 2 from disk (not malformed — just absent).
        (split_dir / "episode_0000002.npz").unlink()

        adapter = CalvinAdapter(
            DatasetConfig(name="calvin", root=tmp_path, split="training")
        )
        # Only (0,1) and (3,4) are valid.
        assert len(adapter) == 2

    def test_missing_middle_file_no_non_consecutive_pair(self, tmp_path: Path) -> None:
        """
        Even if file 2 is missing, pair (1, 3) must never be created.
        Only truly consecutive pairs are emitted.
        """
        split_dir = tmp_path / "training"
        split_dir.mkdir()
        for i in range(5):
            _write_episode(split_dir / f"episode_{i:07d}.npz", seed=i)
        np.save(split_dir / "ep_start_end_ids.npy", np.array([[0, 4]]))
        (split_dir / "episode_0000002.npz").unlink()

        adapter = CalvinAdapter(
            DatasetConfig(name="calvin", root=tmp_path, split="training")
        )
        for s in adapter:
            idx_t = int(Path(s.metadata["source_file_t"]).stem.split("_")[-1])
            idx_t1 = int(Path(s.metadata["source_file_t1"]).stem.split("_")[-1])
            assert idx_t1 == idx_t + 1, (
                f"Non-consecutive pair ({idx_t}, {idx_t1}) found after file deletion."
            )


class TestMalformedEpStartEndIds:
    """ep_start_end_ids with bad shape/content must fail loudly."""

    def test_1d_array_falls_back_to_single_traj(self, tmp_path: Path) -> None:
        """A 1-D array in ep_start_end_ids.npy falls back to single-trajectory mode."""
        split_dir = tmp_path / "training"
        split_dir.mkdir()
        for i in range(4):
            _write_episode(split_dir / f"episode_{i:07d}.npz", seed=i)
        # Write malformed 1-D array.
        np.save(split_dir / "ep_start_end_ids.npy", np.array([0, 3]))

        adapter = CalvinAdapter(
            DatasetConfig(name="calvin", root=tmp_path, split="training")
        )
        # Falls back to single trajectory: 4 files -> 3 pairs.
        assert len(adapter) == 3

    def test_3_column_array_falls_back(self, tmp_path: Path) -> None:
        split_dir = tmp_path / "training"
        split_dir.mkdir()
        for i in range(4):
            _write_episode(split_dir / f"episode_{i:07d}.npz", seed=i)
        np.save(split_dir / "ep_start_end_ids.npy", np.array([[0, 3, 99]]))

        adapter = CalvinAdapter(
            DatasetConfig(name="calvin", root=tmp_path, split="training")
        )
        assert len(adapter) == 3

    def test_end_lt_start_row_skipped(self, tmp_path: Path) -> None:
        """Episode with end < start is skipped; remaining episodes still produce pairs."""
        split_dir = tmp_path / "training"
        split_dir.mkdir()
        for i in range(6):
            _write_episode(split_dir / f"episode_{i:07d}.npz", seed=i)
        # Row 0 is invalid (end < start); Row 1 is valid.
        np.save(split_dir / "ep_start_end_ids.npy", np.array([[4, 1], [3, 5]]))

        adapter = CalvinAdapter(
            DatasetConfig(name="calvin", root=tmp_path, split="training")
        )
        # Only episode [3,5] is valid: 2 pairs.
        assert len(adapter) == 2
        for s in adapter:
            assert s.trajectory_id == "traj_0001"


class TestMultipleEpisodeNTrajectories:
    """Verify that n_trajectories in analysis reflects actual episode grouping."""

    def test_five_episodes_produce_five_trajectory_ids(self, tmp_path: Path) -> None:
        n_eps = 5
        steps_per_ep = 4
        total = n_eps * steps_per_ep
        split_dir = tmp_path / "training"
        split_dir.mkdir()
        for i in range(total):
            _write_episode(split_dir / f"episode_{i:07d}.npz", seed=i)
        rows = [[t * steps_per_ep, t * steps_per_ep + steps_per_ep - 1] for t in range(n_eps)]
        np.save(split_dir / "ep_start_end_ids.npy", np.array(rows))

        adapter = CalvinAdapter(
            DatasetConfig(name="calvin", root=tmp_path, split="training")
        )
        traj_ids = {s.trajectory_id for s in adapter}
        assert len(traj_ids) == n_eps, (
            f"Expected {n_eps} distinct trajectory IDs, got {len(traj_ids)}: {traj_ids}"
        )

    def test_per_episode_pair_counts(self, tmp_path: Path) -> None:
        """Each 4-file episode should produce exactly 3 pairs."""
        n_eps = 3
        steps_per_ep = 4
        total = n_eps * steps_per_ep
        split_dir = tmp_path / "training"
        split_dir.mkdir()
        for i in range(total):
            _write_episode(split_dir / f"episode_{i:07d}.npz", seed=i)
        rows = [[t * steps_per_ep, t * steps_per_ep + steps_per_ep - 1] for t in range(n_eps)]
        np.save(split_dir / "ep_start_end_ids.npy", np.array(rows))

        adapter = CalvinAdapter(
            DatasetConfig(name="calvin", root=tmp_path, split="training")
        )
        from collections import Counter
        counts = Counter(s.trajectory_id for s in adapter)
        for traj_id, count in counts.items():
            assert count == 3, f"{traj_id}: expected 3 pairs, got {count}"


class TestValidationSplitLoading:
    """Validation split must work exactly like training split."""

    def test_validation_split_loads(self, tmp_path: Path) -> None:
        _make_calvin_split(tmp_path, "validation", n_steps=4)
        adapter = CalvinAdapter(
            DatasetConfig(name="calvin", root=tmp_path, split="validation")
        )
        assert len(adapter) == 3

    def test_val_alias_resolves(self, tmp_path: Path) -> None:
        _make_calvin_split(tmp_path, "validation", n_steps=4)
        adapter = CalvinAdapter(
            DatasetConfig(name="calvin", root=tmp_path, split="val")
        )
        assert len(adapter) == 3

    def test_different_splits_independent(self, tmp_path: Path) -> None:
        """Training and validation adapters are independent and correct."""
        _make_calvin_split(tmp_path, "training", n_steps=6, n_trajectories=2)
        _make_calvin_split(tmp_path, "validation", n_steps=4)

        train = CalvinAdapter(DatasetConfig(name="calvin", root=tmp_path, split="training"))
        val = CalvinAdapter(DatasetConfig(name="calvin", root=tmp_path, split="validation"))
        # Two 3-file episodes -> 4 pairs; one 4-file episode -> 3 pairs.
        assert len(train) == 4
        assert len(val) == 3


