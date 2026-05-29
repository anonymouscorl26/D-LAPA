"""CALVIN dataset adapter.

Responsibility: map raw CALVIN NPZ timestep data into FramePairSample objects.
All CALVIN-specific knowledge (field names, shapes, file layout) is isolated here.

Directory layout assumption (documented, not hardcoded):
    <root>/
      <split>/                  e.g. "training" or "validation"
        episode_0000000.npz
        episode_0000001.npz
        ...
        ep_start_end_ids.npy   optional; shape (N_episodes, 2),
                                each row = [start_file_idx, end_file_idx] (inclusive)

If ep_start_end_ids.npy is absent, all discovered episode files are treated as a
single trajectory.  This is a deliberate fallback for small test datasets and
custom subsets that omit the index file.

Split directory resolution order:
    1. <root>/<config.split>  (exact match)
    2. <root>/<_SPLIT_ALIASES[config.split]>  if an alias exists
This allows config.split = "train" to resolve CALVIN's "training" directory.

Known CALVIN per-timestep field shapes:
    rgb_static:    (200, 200, 3)  uint8   -> rgb_t / rgb_t1           [REQUIRED]
    robot_obs:     (15,)          float32 -> robot_obs_t / robot_obs_t1 [REQUIRED]
    actions:       (7,)           float32 -> action_t                  [REQUIRED]
    rgb_gripper:   (84, 84, 3)   uint8   -> metadata["rgb_gripper_t/t1"]
    depth_static:  (200, 200)    float32 -> depth_t / depth_t1
    depth_gripper: (84, 84)      float32 -> metadata["depth_gripper_t/t1"]
    rel_actions:   (7,)          float32 -> metadata["rel_action_t"]

Trajectory ID assignment
------------------------
A "trajectory" corresponds to one row in ``ep_start_end_ids.npy``.  Each row
encodes an inclusive file-index interval ``[start, end]``.  A consecutive pair
``(t, t+1)`` belongs to trajectory *k* if and only if:

  1. ``t1 == t + 1``              (indices are truly adjacent, no gap)
  2. ``start_k <= t < end_k``    (t is not the last file of the episode, and
                                  t+1 <= end_k, so both frames lie within it)
  3. Both ``episode_t.npz`` and ``episode_{t+1}.npz`` exist on disk.

Pairs that straddle episode boundaries (t == end_k of some episode) are
excluded.  Pairs where either file is missing from disk are also excluded.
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
# Module-level constants (all CALVIN-specific knowledge lives here)
# ---------------------------------------------------------------------------

DATASET_NAME = "calvin"

# Fields that MUST be present in every valid timestep file.
_REQUIRED_FIELDS: frozenset[str] = frozenset({"rgb_static", "robot_obs", "actions"})

# Fields that are loaded when present; silently absent fields are fine.
_OPTIONAL_FIELDS: frozenset[str] = frozenset(
    {"rgb_gripper", "depth_static", "depth_gripper", "rel_actions"}
)

# Split name aliases: keys are normalised names, values are CALVIN directory names.
_SPLIT_ALIASES: dict[str, str] = {
    "train": "training",
    "val": "validation",
    "test": "testing",
}

# Regex matching CALVIN episode file names, capturing the file index.
_EPISODE_PATTERN: re.Pattern[str] = re.compile(r"^episode_(\d+)\.npz$")


# ---------------------------------------------------------------------------
# Internal index record
# ---------------------------------------------------------------------------


class _PairRecord(NamedTuple):
    """One consecutive (t, t+1) pair entry in the pre-built index."""

    trajectory_id: str
    """Trajectory identifier string, e.g. ``'traj_0002'``."""

    step_t: int
    """File-index offset of frame t from the episode start (0-based)."""

    file_t: Path
    """Absolute path to the timestep-t .npz file."""

    file_t1: Path
    """Absolute path to the timestep-(t+1) .npz file."""


# ---------------------------------------------------------------------------
# Public trajectory helpers
# ---------------------------------------------------------------------------

#: Type alias for a parsed episode range: (start_idx, end_idx, traj_idx)
EpisodeRange = tuple[int, int, int]


def build_trajectory_lookup(ep_start_end_ids: np.ndarray) -> list[EpisodeRange]:
    """Validate and parse ``ep_start_end_ids`` into a list of episode ranges.

    Each returned triple ``(start, end, traj_idx)`` describes one episode:
      - ``start``    inclusive first file index in the episode
      - ``end``      inclusive last file index in the episode
      - ``traj_idx`` 0-based row position in the original array (stable ID)

    Overlapping intervals are logged as warnings but do not raise.  Episodes
    where ``end < start`` are skipped with a warning.

    Args:
        ep_start_end_ids: Array of shape ``(N, 2)`` with integer-compatible dtype.

    Returns:
        List of ``(start, end, traj_idx)`` triples in original row order.

    Raises:
        ValueError: If the array is not 2-D, does not have exactly 2 columns,
                    or cannot be cast to an integer dtype.
    """
    if ep_start_end_ids.ndim != 2 or ep_start_end_ids.shape[1] != 2:
        raise ValueError(
            f"ep_start_end_ids must have shape (N, 2), got {ep_start_end_ids.shape}."
        )
    if ep_start_end_ids.dtype.kind not in ("i", "u"):
        try:
            ep_start_end_ids = ep_start_end_ids.astype(np.int64)
        except Exception as exc:
            raise ValueError(
                f"ep_start_end_ids has non-integer dtype {ep_start_end_ids.dtype} "
                "and cannot be cast to int64."
            ) from exc

    result: list[EpisodeRange] = []
    for traj_idx in range(len(ep_start_end_ids)):
        start = int(ep_start_end_ids[traj_idx, 0])
        end = int(ep_start_end_ids[traj_idx, 1])
        if end < start:
            _logger.warning(
                "Episode %d has end (%d) < start (%d); skipping this episode.",
                traj_idx,
                end,
                start,
            )
            continue
        result.append((start, end, traj_idx))

    # Warn on overlapping intervals (common data issue worth surfacing).
    sorted_ranges = sorted(result, key=lambda r: r[0])
    for i in range(len(sorted_ranges) - 1):
        curr_end = sorted_ranges[i][1]
        next_start = sorted_ranges[i + 1][0]
        if curr_end >= next_start:
            _logger.warning(
                "Overlapping episodes: episode ending at file index %d overlaps "
                "with episode starting at file index %d.",
                curr_end,
                next_start,
            )

    return result


def trajectory_id_for_pair(
    t: int,
    t1: int,
    ep_ranges: list[EpisodeRange],
) -> Optional[int]:
    """Return the trajectory index for a consecutive file-index pair, or None.

    A pair ``(t, t1)`` is valid for trajectory *k* if and only if:
      - ``t1 == t + 1``                (truly adjacent file indices)
      - ``start_k <= t`` and ``t1 <= end_k``  (both within the episode)

    If the pair straddles a boundary (t == end_k of one episode, t1 == start of
    the next) it correctly returns None.

    Args:
        t:         File index of the first frame (e.g. 358482).
        t1:        File index of the second frame (expected to be ``t + 1``).
        ep_ranges: List of ``(start, end, traj_idx)`` from
                   :func:`build_trajectory_lookup`.

    Returns:
        ``traj_idx`` of the enclosing episode, or ``None`` if the pair is not
        valid for any episode.
    """
    if t1 != t + 1:
        return None
    for start, end, traj_idx in ep_ranges:
        if start <= t and t1 <= end:
            return traj_idx
    return None


# ---------------------------------------------------------------------------
# Module-level private helpers (not exported)
# ---------------------------------------------------------------------------


def _discover_episode_files(split_dir: Path) -> list[tuple[int, Path]]:
    """Return (file_index, path) pairs for all episode .npz files, sorted by index.

    Args:
        split_dir: Path to the split directory to scan.

    Returns:
        Sorted list of (integer_file_index, absolute_path) tuples.
    """
    results: list[tuple[int, Path]] = []
    for p in split_dir.iterdir():
        m = _EPISODE_PATTERN.match(p.name)
        if m:
            results.append((int(m.group(1)), p))
    results.sort(key=lambda x: x[0])
    return results


def _load_ep_start_end_ids(ids_file: Path) -> Optional[np.ndarray]:
    """Load ``ep_start_end_ids.npy`` and return the raw array, or None on failure.

    Logs a warning (does not raise) if the file cannot be loaded, allowing the
    caller to fall back to single-trajectory mode.

    Args:
        ids_file: Path to ``ep_start_end_ids.npy``.

    Returns:
        The loaded numpy array, or ``None`` if loading failed.
    """
    try:
        arr = np.load(ids_file)
    except Exception as exc:
        _logger.warning(
            "Failed to load %s (%s); falling back to single-trajectory mode.",
            ids_file,
            exc,
        )
        return None
    return arr


def _build_pairs_within_episode(
    traj_id: str,
    traj_idx: int,
    start: int,
    end: int,
    file_map: dict[int, Path],
    stride: int,
) -> list[_PairRecord]:
    """Generate valid consecutive-pair records for one episode interval.

    Iterates file-index positions ``i = start, start+stride, start+2*stride, …``
    while ``i + 1 <= end``.  A pair ``(i, i+1)`` is only emitted when both
    ``file_map[i]`` and ``file_map[i+1]`` exist; missing files cause that
    specific pair to be skipped rather than creating a non-consecutive pair.

    ``step_t`` is the file-index offset of the first frame from ``start``
    (i.e. ``i - start``), not a list position.  This is stable regardless of
    which files happen to be missing.

    Args:
        traj_id:  Trajectory identifier string (e.g. ``'traj_0003'``).
        traj_idx: Numeric trajectory index (for logging only).
        start:    Inclusive first file index of the episode.
        end:      Inclusive last file index of the episode.
        file_map: Mapping from file index to absolute path.
        stride:   Step size between pair start-frames.

    Returns:
        List of :class:`_PairRecord` entries.
    """
    pairs: list[_PairRecord] = []
    i = start
    while i + 1 <= end:
        if i in file_map and (i + 1) in file_map:
            pairs.append(
                _PairRecord(
                    trajectory_id=traj_id,
                    step_t=i - start,
                    file_t=file_map[i],
                    file_t1=file_map[i + 1],
                )
            )
        else:
            missing = [idx for idx in (i, i + 1) if idx not in file_map]
            _logger.debug(
                "Episode %d: skipping pair (%d, %d) — file(s) missing: %s",
                traj_idx,
                i,
                i + 1,
                missing,
            )
        i += stride
    return pairs


def _group_into_trajectories(
    split_dir: Path,
    episode_files: list[tuple[int, Path]],
    stride: int,
) -> list[_PairRecord]:
    """Build the flat pair list from episode files and the index file.

    When ``ep_start_end_ids.npy`` is present, episodes are defined by that
    file.  Each episode interval is processed by :func:`_build_pairs_within_episode`
    which correctly rejects cross-boundary and missing-file pairs.

    When the index file is absent or fails to load, all episode files are
    treated as one trajectory (fallback mode).

    Args:
        split_dir:     Split directory (searched for ``ep_start_end_ids.npy``).
        episode_files: Sorted ``(file_index, path)`` list.
        stride:        Step size for :func:`_build_pairs_within_episode`.

    Returns:
        Flat list of :class:`_PairRecord` for all episodes in index order.
    """
    file_map: dict[int, Path] = {idx: path for idx, path in episode_files}
    ids_file = split_dir / "ep_start_end_ids.npy"

    if ids_file.exists():
        raw = _load_ep_start_end_ids(ids_file)
        if raw is not None:
            try:
                ep_ranges = build_trajectory_lookup(raw)
            except ValueError as exc:
                _logger.warning(
                    "Malformed ep_start_end_ids.npy (%s): %s  "
                    "Falling back to single-trajectory mode.",
                    ids_file,
                    exc,
                )
                ep_ranges = None

            if ep_ranges is not None:
                pairs: list[_PairRecord] = []
                for start, end, traj_idx in ep_ranges:
                    traj_id = f"traj_{traj_idx:04d}"
                    pairs.extend(
                        _build_pairs_within_episode(
                            traj_id=traj_id,
                            traj_idx=traj_idx,
                            start=start,
                            end=end,
                            file_map=file_map,
                            stride=stride,
                        )
                    )
                return pairs

    # Fallback: all files form one trajectory.
    _logger.debug(
        "No ep_start_end_ids.npy found in %s; using single-trajectory fallback.",
        split_dir,
    )
    if not episode_files:
        return []
    all_indices = [idx for idx, _ in episode_files]
    start_fb = all_indices[0]
    end_fb = all_indices[-1]
    return _build_pairs_within_episode(
        traj_id="traj_0000",
        traj_idx=0,
        start=start_fb,
        end=end_fb,
        file_map=file_map,
        stride=stride,
    )


def _load_timestep(path: Path) -> dict[str, np.ndarray]:
    """Open a CALVIN .npz file and return a validated field dictionary.

    Args:
        path: Absolute path to the episode .npz file.

    Returns:
        Dict mapping field name -> numpy array for all fields in the file.

    Raises:
        ValueError: If the file cannot be opened or is missing required fields.
    """
    try:
        data = np.load(path)
    except Exception as exc:
        raise ValueError(
            f"Could not open CALVIN episode file {path}: {exc}"
        ) from exc

    found = set(data.files)
    missing = _REQUIRED_FIELDS - found
    if missing:
        raise ValueError(
            f"CALVIN file {path} is missing required fields: {sorted(missing)}. "
            f"Present fields: {sorted(found)}."
        )

    return {k: data[k] for k in data.files}


def _build_sample(
    data_t: dict[str, np.ndarray],
    data_t1: dict[str, np.ndarray],
    trajectory_id: str,
    step_t: int,
    file_t: Path,
    file_t1: Path,
) -> FramePairSample:
    """Map a pair of raw CALVIN timestep dicts into a FramePairSample.

    Depth is included only when BOTH frames carry it; if either is absent, both
    depth fields are set to None to satisfy the consistency invariant.

    CALVIN-specific field mapping (all logic is private to this function):
        rgb_static   -> rgb_t / rgb_t1
        depth_static -> depth_t / depth_t1  (optional)
        robot_obs    -> robot_obs_t / robot_obs_t1
        actions      -> action_t
        rgb_gripper  -> metadata["rgb_gripper_t"], metadata["rgb_gripper_t1"]
        depth_gripper-> metadata["depth_gripper_t"], metadata["depth_gripper_t1"]
        rel_actions  -> metadata["rel_action_t"]
        source paths -> metadata["source_file_t"], metadata["source_file_t1"]

    Args:
        data_t:        Raw dict from the timestep-t npz file.
        data_t1:       Raw dict from the timestep-(t+1) npz file.
        trajectory_id: Trajectory identifier string.
        step_t:        File-index offset of frame t from the episode start.
        file_t:        Source file path for frame t (stored in metadata).
        file_t1:       Source file path for frame t+1 (stored in metadata).

    Returns:
        A fully populated FramePairSample.
    """
    # Depth: only carry through when both frames have it.
    depth_t: np.ndarray | None = data_t.get("depth_static")
    depth_t1: np.ndarray | None = data_t1.get("depth_static")
    if depth_t is None or depth_t1 is None:
        depth_t = depth_t1 = None

    # Build metadata dict with CALVIN extras.
    metadata: dict[str, Any] = {
        "source_file_t": str(file_t),
        "source_file_t1": str(file_t1),
    }
    if "rgb_gripper" in data_t and "rgb_gripper" in data_t1:
        metadata["rgb_gripper_t"] = data_t["rgb_gripper"]
        metadata["rgb_gripper_t1"] = data_t1["rgb_gripper"]
    if "depth_gripper" in data_t and "depth_gripper" in data_t1:
        metadata["depth_gripper_t"] = data_t["depth_gripper"]
        metadata["depth_gripper_t1"] = data_t1["depth_gripper"]
    if "rel_actions" in data_t:
        metadata["rel_action_t"] = data_t["rel_actions"]

    sample_id = f"calvin__{trajectory_id}__t{step_t:06d}"

    return FramePairSample(
        rgb_t=data_t["rgb_static"],
        rgb_t1=data_t1["rgb_static"],
        depth_t=depth_t,
        depth_t1=depth_t1,
        robot_obs_t=data_t["robot_obs"],
        robot_obs_t1=data_t1["robot_obs"],
        action_t=data_t["actions"],
        trajectory_id=trajectory_id,
        timestep=step_t,
        dataset_name=DATASET_NAME,
        sample_id=sample_id,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# CalvinAdapter
# ---------------------------------------------------------------------------


class CalvinAdapter(BaseDatasetAdapter):
    """Adapter for the CALVIN benchmark dataset.

    Discovers episode .npz files under ``config.root / config.split``, groups
    them into trajectories using ``ep_start_end_ids.npy`` when available, and
    yields normalised consecutive (t, t+1) FramePairSample objects.

    Gripper camera frames and relative actions are stored in ``metadata`` so
    downstream modules that do not need them can ignore them without branching.

    Configuration fields consumed (from DatasetConfig):
        root:        Path to the CALVIN dataset root directory.
        split:       Split name.  Tries exact match then ``_SPLIT_ALIASES``.
        stride:      Step between consecutive pair start-frames (default 1).
        max_samples: Hard cap on yielded samples (default None = no cap).

    Trajectory ID assignment
    ~~~~~~~~~~~~~~~~~~~~~~~~
    Each row of ``ep_start_end_ids.npy`` defines one trajectory.  A pair
    ``(t, t+1)`` is assigned to trajectory *k* iff both file indices fall
    within ``[start_k, end_k]`` inclusive and both files exist on disk.
    Cross-boundary pairs are excluded.  Missing files within an episode cause
    only those specific pairs to be skipped; the rest of the episode continues.

    Error policy:
        Malformed .npz files (missing required fields) raise ``ValueError`` at
        iteration time with a message identifying the offending file.  No silent
        skipping occurs unless a deliberate validation path is added in a later
        pass.
    """

    DATASET_NAME = DATASET_NAME

    def __init__(
        self,
        config: DatasetConfig,
        *,
        generated_depth_root: Optional[Path] = None,
    ) -> None:
        """Build the pair index from the dataset directory.

        Args:
            config: Dataset configuration.
            generated_depth_root: Optional directory containing pre-computed
                Depth-Anything-V2 depth maps. Layout expected:
                ``<generated_depth_root>/<split>/episode_<NNNNNNN>.npy``.
                When provided AND a frame's .npy exists, it overrides any
                native ``depth_static`` from the npz (per-frame override).
        """
        super().__init__(config)
        self._generated_depth_root: Optional[Path] = (
            Path(generated_depth_root) if generated_depth_root is not None else None
        )
        self._index: list[_PairRecord] = self._build_index()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Return the total number of consecutive frame-pair samples in the index."""
        return len(self._index)

    def __iter__(self) -> Iterator[FramePairSample]:
        """Yield FramePairSample objects for all indexed (t, t+1) pairs.

        Iterates in trajectory order, then timestep order within each trajectory.

        Raises:
            ValueError: If a .npz file is malformed (missing required fields).
        """
        for record in self._index:
            data_t = _load_timestep(record.file_t)
            data_t1 = _load_timestep(record.file_t1)
            # Overlay generated Depth-Anything-V2 depth if configured.
            if self._generated_depth_root is not None:
                gen_t = self._lookup_generated_depth(record.trajectory_id, record.step_t)
                gen_t1 = self._lookup_generated_depth(record.trajectory_id, record.step_t + 1)
                if gen_t is not None:
                    data_t = {**data_t, "depth_static": gen_t}
                if gen_t1 is not None:
                    data_t1 = {**data_t1, "depth_static": gen_t1}
            yield _build_sample(
                data_t=data_t,
                data_t1=data_t1,
                trajectory_id=record.trajectory_id,
                step_t=record.step_t,
                file_t=record.file_t,
                file_t1=record.file_t1,
            )

    def validate(self) -> bool:
        """Check that the CALVIN dataset root and split directory exist with files.

        Returns:
            True only when:
              - ``config.root`` is an existing directory.
              - The split directory resolves to an existing directory.
              - At least one episode .npz file is found in the split directory.
        """
        if not (self.config.root.exists() and self.config.root.is_dir()):
            return False
        split_dir = self._resolve_split_dir()
        if split_dir is None:
            return False
        files = _discover_episode_files(split_dir)
        return len(files) > 0

    @property
    def dataset_name(self) -> str:
        """Return the canonical dataset name ``'calvin'``."""
        return self.DATASET_NAME

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _lookup_generated_depth(self, trajectory_id: str, step: int) -> Optional[np.ndarray]:
        """Return generated Depth-Anything-V2 depth for (trajectory_id, step) or None.

        Looks up ``<generated_depth_root>/<trajectory_id>/<step:06d>.npy``
        which is the layout written by ``generate_depth_for_dataset``.
        """
        if self._generated_depth_root is None:
            return None
        cand = self._generated_depth_root / trajectory_id / f"{step:06d}.npy"
        if not cand.exists():
            return None
        try:
            return np.load(cand).astype(np.float32, copy=False)
        except Exception:
            return None

    def _resolve_split_dir(self) -> Path | None:
        """Resolve the split directory, trying aliases when the exact name misses.

        Returns:
            Resolved directory path, or None if no candidate exists.
        """
        split = self.config.split
        candidates: list[Path] = [self.config.root / split]
        if split in _SPLIT_ALIASES:
            candidates.append(self.config.root / _SPLIT_ALIASES[split])
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
        return None

    def _build_index(self) -> list[_PairRecord]:
        """Scan the split directory and build the flat pair index.

        Logs dataset-size diagnostics (n_episodes, n_pairs before/after cap,
        unique trajectories) at INFO level.  Emits a WARNING when only a single
        trajectory is found, which is the hallmark of the CALVIN debug dataset
        and almost certainly a misconfiguration for a real evaluation.

        Returns:
            List of _PairRecord entries respecting stride and max_samples.
            Returns an empty list if the split directory cannot be resolved.
        """
        split_dir = self._resolve_split_dir()
        if split_dir is None:
            _logger.warning(
                "[CalvinAdapter] Could not resolve split directory for root=%s split=%s. "
                "Returning empty index.",
                self.config.root,
                self.config.split,
            )
            return []

        episode_files = _discover_episode_files(split_dir)
        _logger.info(
            "[CalvinAdapter] split_dir=%s  episode_files_on_disk=%d",
            split_dir,
            len(episode_files),
        )
        if len(episode_files) < 2:
            _logger.warning(
                "[CalvinAdapter] Fewer than 2 episode files found in %s (%d file(s)). "
                "Cannot build any pairs.",
                split_dir,
                len(episode_files),
            )
            return []

        pairs = _group_into_trajectories(split_dir, episode_files, self.config.stride)
        n_pairs_raw = len(pairs)

        # Count unique trajectories for the single-trajectory warning.
        unique_trajs = len({r.trajectory_id for r in pairs})

        _logger.info(
            "[CalvinAdapter] n_trajectories=%d  n_pairs_raw=%d  stride=%d",
            unique_trajs,
            n_pairs_raw,
            self.config.stride,
        )

        if unique_trajs == 1:
            _logger.warning(
                "[CalvinAdapter] Only 1 trajectory found in %s (split=%s). "
                "This is the signature of the CALVIN debug/D-split dataset. "
                "For a real evaluation, the full CALVIN dataset has many trajectories. "
                "Check that CALVIN_DATA_ROOT (or the script's DATA_HOST) points to "
                "the full dataset, not the debug subset.",
                split_dir,
                self.config.split,
            )

        if self.config.max_samples is not None:
            pairs = pairs[: self.config.max_samples]
            _logger.info(
                "[CalvinAdapter] max_samples=%d applied: %d -> %d pairs",
                self.config.max_samples,
                n_pairs_raw,
                len(pairs),
            )
        else:
            _logger.info(
                "[CalvinAdapter] max_samples=None (no cap): using all %d pairs",
                n_pairs_raw,
            )

        return pairs


