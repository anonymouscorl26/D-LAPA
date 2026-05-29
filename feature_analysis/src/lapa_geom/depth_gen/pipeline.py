"""Walk a dataset adapter and persist generated depth frames to disk.

Output layout (matches what :class:`LiberoAdapter` reads):

    <output_root>/<task_name>/<demo_name>/<frame_idx:06d>.npy
    <output_root>/<task_name>/<demo_name>/meta.json

For datasets where the adapter does not provide ``task_name`` / ``demo_name``
in metadata, ``trajectory_id`` is used and slashes inside it create
subdirectories naturally (e.g. ``"task_X/demo_3"`` -> ``task_X/demo_3/``).

Both frames of every emitted ``FramePairSample`` are written.  We track the
``(trajectory_id, frame_idx)`` set to avoid generating the same frame twice
even though most pairs overlap (``t`` of pair *i* equals ``t+1`` of pair *i-1*).
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from ..data.base import BaseDatasetAdapter
from ..data.sample import FramePairSample
from .base import DepthGenerator

_logger = logging.getLogger(__name__)


def _trajectory_dir(output_root: Path, sample: FramePairSample) -> Path:
    """Return the directory in which depth frames for *sample*'s trajectory live."""
    task_name = sample.metadata.get("task_name")
    demo_name = sample.metadata.get("demo_name")
    if task_name and demo_name:
        return output_root / str(task_name) / str(demo_name)
    return output_root / sample.trajectory_id


def _frame_path(traj_dir: Path, frame_idx: int) -> Path:
    return traj_dir / f"{frame_idx:06d}.npy"


def _write_meta(traj_dir: Path, generator: DepthGenerator) -> None:
    meta_path = traj_dir / "meta.json"
    payload = {
        **generator.meta.as_dict(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def generate_depth_for_dataset(
    adapter: BaseDatasetAdapter,
    generator: DepthGenerator,
    output_root: Path,
    *,
    force: bool = False,
    log_every: int = 200,
    progress: Optional[Iterable[None]] = None,  # placeholder for tqdm injection
    shard_id: int = 0,
    num_shards: int = 1,
) -> dict[str, int]:
    """Iterate *adapter*, run *generator* on each frame, persist outputs.

    Each ``FramePairSample`` provides two frames (``rgb_t``, ``rgb_t1``).  We
    track the ``(trajectory_id, frame_idx)`` pairs already written so that the
    overlap between consecutive samples produces no duplicated work.

    Args:
        adapter:     Source dataset (must yield ``FramePairSample`` with
                     ``trajectory_id`` and ``timestep`` correctly set).
        generator:   Loaded :class:`DepthGenerator`.
        output_root: Directory where ``<task>/<demo>/<frame_idx>.npy`` will be written.
        force:       When False (default) skip frames whose ``.npy`` already exists.
        log_every:   Emit a progress log every N written frames.
        shard_id:    Index of this shard (0-indexed). Trajectories are distributed
                     across shards by consistent hashing so parallel workers cover
                     disjoint subsets without needing coordination.
        num_shards:  Total number of parallel shards. 1 = no sharding (all trajectories).

    Returns:
        Dict with counts: ``{"frames_written", "frames_skipped", "trajectories"}``.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"shard_id must be in [0, num_shards), got shard_id={shard_id} num_shards={num_shards}")

    # Pre-filter the adapter's internal index to this shard's trajectories so that
    # we never open .npz files for pairs we will discard.  The adapter builds its
    # full pair list (list[_PairRecord]) at construction time; filtering it here
    # means __iter__ only loads files for this shard's trajectories.
    if num_shards > 1 and hasattr(adapter, "_index"):
        # Sort unique trajectory IDs for deterministic, balanced assignment.
        # This works correctly even when there are very few trajectories (e.g. 4),
        # where MD5 hashing would give an unequal distribution.
        unique_trajs = sorted({r.trajectory_id for r in adapter._index})  # type: ignore[attr-defined]
        shard_trajs = {traj for i, traj in enumerate(unique_trajs) if i % num_shards == shard_id}
        adapter._index = [r for r in adapter._index if r.trajectory_id in shard_trajs]  # type: ignore[attr-defined]
        _logger.info(
            "[depth-gen] shard=%d/%d pre-filtered to %d trajectories, %d pairs",
            shard_id, num_shards, len(shard_trajs), len(adapter._index),  # type: ignore[attr-defined]
        )

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    trajectories: set[str] = set()
    seen: set[tuple[str, int]] = set()
    meta_written: set[Path] = set()

    _use_batch = hasattr(generator, "generate_batch")
    _BATCH_SIZE = 8
    _pending_paths: list[Path] = []
    _pending_rgbs: list[np.ndarray] = []

    def _flush() -> None:
        nonlocal written
        if not _pending_paths:
            return
        depths = generator.generate_batch(_pending_rgbs) if _use_batch else [generator.generate(r) for r in _pending_rgbs]  # type: ignore[union-attr]
        for out_path, depth in zip(_pending_paths, depths):
            np.save(out_path, depth.astype(np.float32, copy=False))
            written += 1
            if log_every > 0 and written % log_every == 0:
                _logger.info("[depth-gen] written=%d skipped=%d trajectories=%d",
                             written, skipped, len(trajectories))
        _pending_paths.clear()
        _pending_rgbs.clear()

    for sample in adapter:
        traj_dir = _trajectory_dir(output_root, sample)
        traj_dir.mkdir(parents=True, exist_ok=True)
        if traj_dir not in meta_written:
            _write_meta(traj_dir, generator)
            meta_written.add(traj_dir)
        trajectories.add(sample.trajectory_id)

        for frame_idx, rgb in (
            (sample.timestep, sample.rgb_t),
            (sample.timestep + 1, sample.rgb_t1),
        ):
            key = (sample.trajectory_id, frame_idx)
            if key in seen:
                continue
            seen.add(key)
            out_path = _frame_path(traj_dir, frame_idx)
            if out_path.exists() and not force:
                skipped += 1
                continue
            _pending_paths.append(out_path)
            _pending_rgbs.append(rgb)
            if len(_pending_paths) >= _BATCH_SIZE:
                _flush()

    _flush()  # flush remaining frames

    if num_shards > 1:
        _logger.info(
            "[depth-gen] DONE shard=%d/%d written=%d skipped=%d trajectories=%d output_root=%s",
            shard_id, num_shards, written, skipped, len(trajectories), output_root,
        )
    else:
        _logger.info(
            "[depth-gen] DONE written=%d skipped=%d trajectories=%d output_root=%s",
            written, skipped, len(trajectories), output_root,
        )
    return {
        "frames_written": written,
        "frames_skipped": skipped,
        "trajectories": len(trajectories),
    }
