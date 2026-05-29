"""Unit tests for the depth-generation pipeline (no real model required)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest

from lapa_geom.data.base import BaseDatasetAdapter
from lapa_geom.data.sample import FramePairSample
from lapa_geom.config import DatasetConfig
from lapa_geom.depth_gen.base import DepthGenerator, DepthGenMeta
from lapa_geom.depth_gen.pipeline import generate_depth_for_dataset


class _ConstantDepthGen(DepthGenerator):
    """Tiny in-memory generator returning a constant array; counts call sites."""

    def __init__(self, value: float = 0.5) -> None:
        self.value = value
        self.calls = 0

    def generate(self, rgb_uint8: np.ndarray) -> np.ndarray:
        self.calls += 1
        h, w = rgb_uint8.shape[:2]
        return np.full((h, w), self.value, dtype=np.float32)

    @property
    def meta(self) -> DepthGenMeta:
        return DepthGenMeta(
            backend="constant_test",
            model_id="test/constant",
        )


class _StubAdapter(BaseDatasetAdapter):
    """Yields N pairs in one trajectory."""

    def __init__(self, n_pairs: int = 3, image_hw: tuple[int, int] = (4, 4)) -> None:
        super().__init__(DatasetConfig(name="stub", root=Path("/tmp"), split="train"))
        self.n_pairs = n_pairs
        self.image_hw = image_hw

    def __len__(self) -> int:
        return self.n_pairs

    def __iter__(self) -> Iterator[FramePairSample]:
        h, w = self.image_hw
        rng = np.random.default_rng(0)
        for t in range(self.n_pairs):
            rgb_t = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            rgb_t1 = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            yield FramePairSample(
                rgb_t=rgb_t,
                rgb_t1=rgb_t1,
                trajectory_id="task_X/demo_0",
                timestep=t,
                dataset_name="stub",
                sample_id=f"stub__task_X/demo_0__t{t:06d}",
                metadata={"task_name": "task_X", "demo_name": "demo_0"},
            )

    def validate(self) -> bool:
        return True

    @property
    def dataset_name(self) -> str:
        return "stub"


def test_generates_unique_frames_with_layout(tmp_path: Path) -> None:
    adapter = _StubAdapter(n_pairs=3, image_hw=(4, 4))
    gen = _ConstantDepthGen(value=0.7)
    stats = generate_depth_for_dataset(adapter, gen, tmp_path)

    # 3 pairs share frame indices 0,1,2,3 -> 4 unique frames.
    assert stats["frames_written"] == 4
    assert stats["frames_skipped"] == 0
    assert stats["trajectories"] == 1
    # The generator was called exactly once per unique frame.
    assert gen.calls == 4

    demo_dir = tmp_path / "task_X" / "demo_0"
    assert (demo_dir / "000000.npy").exists()
    assert (demo_dir / "000003.npy").exists()
    arr = np.load(demo_dir / "000000.npy")
    assert arr.shape == (4, 4) and arr.dtype == np.float32
    assert np.allclose(arr, 0.7)

    meta = json.loads((demo_dir / "meta.json").read_text())
    assert meta["backend"] == "constant_test"
    assert meta["dtype"] == "float32"
    assert "generated_at" in meta


def test_skip_existing_unless_force(tmp_path: Path) -> None:
    adapter = _StubAdapter(n_pairs=2, image_hw=(4, 4))
    gen = _ConstantDepthGen(value=0.1)
    generate_depth_for_dataset(adapter, gen, tmp_path)
    first_calls = gen.calls

    # Re-run without force: every frame should be skipped.
    stats = generate_depth_for_dataset(adapter, gen, tmp_path)
    assert stats["frames_written"] == 0
    assert stats["frames_skipped"] == 3
    assert gen.calls == first_calls  # generator not invoked again

    # Re-run with force: every frame should be regenerated.
    stats = generate_depth_for_dataset(adapter, gen, tmp_path, force=True)
    assert stats["frames_written"] == 3
    assert stats["frames_skipped"] == 0
    assert gen.calls == first_calls + 3


def test_uses_trajectory_id_when_metadata_missing(tmp_path: Path) -> None:
    class _NoMetaAdapter(_StubAdapter):
        def __iter__(self) -> Iterator[FramePairSample]:
            for s in super().__iter__():
                s.metadata = {}
                yield s

    adapter = _NoMetaAdapter(n_pairs=1)
    gen = _ConstantDepthGen()
    generate_depth_for_dataset(adapter, gen, tmp_path)
    assert (tmp_path / "task_X" / "demo_0" / "000000.npy").exists()
