"""Regression tests for CALVIN evaluation data splitting.

Goal: ensure the full validation set is used rather than a debug single-trajectory
subset.  These tests document the exact behaviour that revealed the n_test=42 bug:
the debug dataset has exactly 1 trajectory regardless of split name.

What is tested
--------------
1. Single-trajectory datasets (debug/D split) emit a WARNING.
2. Multi-trajectory datasets (full CALVIN) do NOT emit the single-traj warning.
3. The number of pairs produced by the debug-like vs multi-traj datasets differ.
4. stride and max_samples interact correctly with the pair count.
5. `_build_index` reports n_pairs_raw, n_trajectories at INFO level.
6. Regression: at stride=8, a 1-trajectory 1674-pair dataset yields the same
   n_samples that produced n_test=42 (i.e. ≈209 pairs → 20 % test ≈ 42).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from lapa_geom.config import DatasetConfig
from lapa_geom.data.calvin_adapter import CalvinAdapter


# ---------------------------------------------------------------------------
# Synthetic dataset helpers (mirror test_calvin_adapter.py pattern)
# ---------------------------------------------------------------------------

def _write_episode(path: Path, *, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    np.savez(
        path,
        rgb_static=rng.integers(0, 255, (200, 200, 3), dtype=np.uint8),
        robot_obs=rng.random(15).astype(np.float32),
        actions=rng.random(7).astype(np.float32),
        depth_static=rng.random((200, 200)).astype(np.float32),
    )


def _make_split(
    root: Path,
    split_name: str,
    *,
    n_steps: int,
    n_trajectories: int = 1,
    start_offset: int = 0,
) -> None:
    """Create <root>/<split_name>/ with n_steps episode files and an index.

    Files are named episode_<start_offset + i>.npz (0-padded to 7 digits).
    Trajectories are divided as evenly as possible.
    """
    split_dir = root / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_steps):
        _write_episode(split_dir / f"episode_{start_offset + i:07d}.npz", seed=i)

    steps_per = n_steps // n_trajectories
    rows: list[list[int]] = []
    for t in range(n_trajectories):
        s = start_offset + t * steps_per
        e = s + steps_per - 1
        rows.append([s, e])
    np.save(split_dir / "ep_start_end_ids.npy", np.array(rows, dtype=np.int64))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def debug_root(tmp_path: Path) -> Path:
    """1 trajectory, 1675 steps — mirrors the real CALVIN debug validation split."""
    _make_split(tmp_path, "validation", n_steps=1675, n_trajectories=1, start_offset=553567)
    return tmp_path


@pytest.fixture
def full_root(tmp_path: Path) -> Path:
    """10 trajectories, 100 steps each — represents a full CALVIN split."""
    _make_split(tmp_path, "validation", n_steps=100, n_trajectories=10, start_offset=0)
    return tmp_path


@pytest.fixture
def tiny_single_traj(tmp_path: Path) -> Path:
    """Minimal 1-trajectory root (5 steps) for fast warning tests."""
    _make_split(tmp_path, "training", n_steps=5, n_trajectories=1)
    return tmp_path


@pytest.fixture
def tiny_two_traj(tmp_path: Path) -> Path:
    """Minimal 2-trajectory root (6 steps) for fast no-warning tests."""
    _make_split(tmp_path, "training", n_steps=6, n_trajectories=2)
    return tmp_path


# ---------------------------------------------------------------------------
# 1. Single-trajectory warning
# ---------------------------------------------------------------------------

def test_single_trajectory_emits_warning(tiny_single_traj: Path, caplog: pytest.LogCaptureFixture) -> None:
    """_build_index must emit a WARNING when only 1 trajectory is present."""
    with caplog.at_level(logging.WARNING, logger="lapa_geom.data.calvin_adapter"):
        CalvinAdapter(DatasetConfig(name="calvin", root=tiny_single_traj, split="training"))

    warning_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("Only 1 trajectory" in m for m in warning_msgs), (
        f"Expected 'Only 1 trajectory' warning. Got warnings: {warning_msgs}"
    )


def test_single_trajectory_warning_mentions_debug(tiny_single_traj: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The single-trajectory warning must mention the debug dataset."""
    with caplog.at_level(logging.WARNING, logger="lapa_geom.data.calvin_adapter"):
        CalvinAdapter(DatasetConfig(name="calvin", root=tiny_single_traj, split="training"))

    warning_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("debug" in m.lower() for m in warning_msgs), (
        f"Expected 'debug' in warning. Got: {warning_msgs}"
    )


# ---------------------------------------------------------------------------
# 2. Multi-trajectory: no single-traj warning
# ---------------------------------------------------------------------------

def test_multi_trajectory_no_single_traj_warning(tiny_two_traj: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Multi-trajectory dataset must NOT emit the single-trajectory warning."""
    with caplog.at_level(logging.WARNING, logger="lapa_geom.data.calvin_adapter"):
        CalvinAdapter(DatasetConfig(name="calvin", root=tiny_two_traj, split="training"))

    warning_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert not any("Only 1 trajectory" in m for m in warning_msgs), (
        f"Unexpected single-trajectory warning for multi-traj dataset: {warning_msgs}"
    )


# ---------------------------------------------------------------------------
# 3. Pair counts: debug vs full
# ---------------------------------------------------------------------------

def test_debug_dataset_has_one_trajectory(debug_root: Path) -> None:
    """Debug validation split: exactly 1 trajectory in ep_start_end_ids."""
    ids = np.load(debug_root / "validation" / "ep_start_end_ids.npy")
    assert ids.shape == (1, 2), f"Expected 1 episode row, got {ids.shape}"


def test_full_dataset_has_multiple_trajectories(full_root: Path) -> None:
    """Full validation split: multiple trajectories in ep_start_end_ids."""
    ids = np.load(full_root / "validation" / "ep_start_end_ids.npy")
    assert ids.shape[0] > 1, f"Expected >1 episode rows, got {ids.shape}"


def test_debug_and_full_pair_counts_differ(tmp_path: Path) -> None:
    """The debug and full datasets must yield different raw pair counts.

    Uses separate subdirectories to avoid the shared-tmp_path fixture issue.
    """
    debug_root = tmp_path / "debug"
    full_root = tmp_path / "full"
    _make_split(debug_root, "validation", n_steps=20, n_trajectories=1, start_offset=0)
    _make_split(full_root, "validation", n_steps=20, n_trajectories=5, start_offset=0)

    debug_adapter = CalvinAdapter(DatasetConfig(name="calvin", root=debug_root, split="validation"))
    full_adapter = CalvinAdapter(DatasetConfig(name="calvin", root=full_root, split="validation"))
    # Full has cross-boundary exclusions so fewer pairs; single traj has more.
    assert len(debug_adapter) != len(full_adapter), (
        "Debug (1 traj) and full (5 traj) datasets should have different pair counts, "
        f"but both returned {len(debug_adapter)}"
    )


# ---------------------------------------------------------------------------
# 4. stride and max_samples interaction
# ---------------------------------------------------------------------------

def test_stride_reduces_pair_count(tiny_two_traj: Path) -> None:
    """stride=2 must roughly halve the pair count vs stride=1."""
    cfg1 = DatasetConfig(name="calvin", root=tiny_two_traj, split="training", stride=1)
    cfg2 = DatasetConfig(name="calvin", root=tiny_two_traj, split="training", stride=2)
    n1 = len(CalvinAdapter(cfg1))
    n2 = len(CalvinAdapter(cfg2))
    assert n2 < n1, f"stride=2 should give fewer pairs than stride=1, got {n2} >= {n1}"


def test_max_samples_caps_pair_count(tiny_two_traj: Path) -> None:
    """max_samples=2 must return exactly 2 pairs."""
    cfg = DatasetConfig(name="calvin", root=tiny_two_traj, split="training", max_samples=2)
    adapter = CalvinAdapter(cfg)
    assert len(adapter) == 2


def test_max_samples_none_returns_all(tiny_two_traj: Path) -> None:
    """max_samples=None must return all pairs (no cap)."""
    cfg_capped = DatasetConfig(name="calvin", root=tiny_two_traj, split="training", max_samples=1)
    cfg_all = DatasetConfig(name="calvin", root=tiny_two_traj, split="training")
    assert len(CalvinAdapter(cfg_all)) > len(CalvinAdapter(cfg_capped))


# ---------------------------------------------------------------------------
# 5. INFO diagnostics are logged
# ---------------------------------------------------------------------------

def test_build_index_logs_n_trajectories(tiny_two_traj: Path, caplog: pytest.LogCaptureFixture) -> None:
    """_build_index must log n_trajectories at INFO level."""
    with caplog.at_level(logging.INFO, logger="lapa_geom.data.calvin_adapter"):
        CalvinAdapter(DatasetConfig(name="calvin", root=tiny_two_traj, split="training"))

    info_msgs = [r.message for r in caplog.records if r.levelno == logging.INFO]
    assert any("n_trajectories" in m for m in info_msgs), (
        f"Expected 'n_trajectories' in INFO log. Got: {info_msgs}"
    )


def test_build_index_logs_n_pairs_raw(tiny_two_traj: Path, caplog: pytest.LogCaptureFixture) -> None:
    """_build_index must log n_pairs_raw at INFO level."""
    with caplog.at_level(logging.INFO, logger="lapa_geom.data.calvin_adapter"):
        CalvinAdapter(DatasetConfig(name="calvin", root=tiny_two_traj, split="training"))

    info_msgs = [r.message for r in caplog.records if r.levelno == logging.INFO]
    assert any("n_pairs_raw" in m for m in info_msgs), (
        f"Expected 'n_pairs_raw' in INFO log. Got: {info_msgs}"
    )


def test_build_index_logs_split_dir(tiny_two_traj: Path, caplog: pytest.LogCaptureFixture) -> None:
    """_build_index must log the resolved split directory."""
    with caplog.at_level(logging.INFO, logger="lapa_geom.data.calvin_adapter"):
        CalvinAdapter(DatasetConfig(name="calvin", root=tiny_two_traj, split="training"))

    info_msgs = [r.message for r in caplog.records if r.levelno == logging.INFO]
    assert any("split_dir" in m for m in info_msgs), (
        f"Expected 'split_dir' in INFO log. Got: {info_msgs}"
    )


def test_max_samples_logged_when_set(tiny_two_traj: Path, caplog: pytest.LogCaptureFixture) -> None:
    """When max_samples is set, _build_index logs it."""
    with caplog.at_level(logging.INFO, logger="lapa_geom.data.calvin_adapter"):
        CalvinAdapter(DatasetConfig(name="calvin", root=tiny_two_traj, split="training", max_samples=1))

    info_msgs = [r.message for r in caplog.records if r.levelno == logging.INFO]
    assert any("max_samples" in m for m in info_msgs), (
        f"Expected 'max_samples' in INFO log. Got: {info_msgs}"
    )


# ---------------------------------------------------------------------------
# 6. Regression: debug dataset + stride=8 reproduces the n_test=42 scenario
# ---------------------------------------------------------------------------

def test_stride8_on_debug_validation_gives_approx_209_pairs() -> None:
    """Regression: the actual debug validation split has 1674 consecutive steps.

    With stride=8, we expect floor((1674) / 8) ≈ 209 pairs.
    20 % test split of 209 → n_test = 41 or 42.
    This matches the suspicious n_test=42 from earlier runs.

    We verify with a synthetic dataset that mirrors the real episode length.
    """
    # 1675 files → episode [0, 1674] inclusive → 1674 consecutive pairs at stride=1
    n_steps = 1675
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_split(root, "validation", n_steps=n_steps, n_trajectories=1, start_offset=0)
        adapter_stride1 = CalvinAdapter(
            DatasetConfig(name="calvin", root=root, split="validation", stride=1)
        )
        n_pairs_stride1 = len(adapter_stride1)  # should be 1674

        adapter_stride8 = CalvinAdapter(
            DatasetConfig(name="calvin", root=root, split="validation", stride=8)
        )
        n_pairs_stride8 = len(adapter_stride8)

    assert n_pairs_stride1 == 1674, f"Expected 1674 pairs at stride=1, got {n_pairs_stride1}"

    # stride=8: i = 0, 8, 16, ..., while i+1 <= 1674 → i <= 1673
    # last valid start: 1672 (1672+1=1673 ≤ 1674), next is 1680 > 1673
    expected_stride8 = len(range(0, 1674, 8))  # = 210 (0,8,...,1672)
    assert n_pairs_stride8 == expected_stride8, (
        f"Expected {expected_stride8} pairs at stride=8, got {n_pairs_stride8}"
    )

    # Confirm that 20% of n_pairs_stride8 ≈ 42
    n_test_approx = round(n_pairs_stride8 * 0.2)
    assert 40 <= n_test_approx <= 44, (
        f"Expected n_test ≈ 42, got {n_test_approx} (20% of {n_pairs_stride8})"
    )
