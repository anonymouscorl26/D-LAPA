"""Align pretrained-LAPA features (Drive download) with libero3 .pt shards.

Downloads layout:
    downloads/pretrained_lapa/z_rgb_train_shard0_0_libero_300k/
        z_rgb_train_shard0_0_part{00000..00037}.pt
        z_rgb_train_shard0_0_manifest.json

Each .pt has keys: ids (list[str]), video_ids, z_rgb_features (N,4096) fp16,
z_rgb_indices (N,4) int64.

The libero3 dataset at /mnt/hdd/Linh/datasets/libero3/ has ids in the same
format. This script reads every libero3 row id, looks up the matching
pretrained feature row, and writes an npz cache aligned to libero3 row order:

    outputs/_pretrained_lapa_cache__libero3__n{N}.npz
        last_mlp:     (N, 4096) float32   — pretrained LAPA hidden state (LLaMA-2 hidden, immediate input to action head)
        post_vq_idx:  (N, 4)    int32     — pretrained LAPA action codes (vocab 8 per slot)
        ids:          list[str]           — libero3 row ids (sanity check)
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
from lapa_geom.utils.paths import load_paths  # noqa: E402

_PATHS = load_paths()
LIBERO3_DIR = Path(_PATHS["datasets"]["libero3_features"])
PRETRAINED_DIR = Path(_PATHS["downloads"]["pretrained_lapa"])
OUT_DIR = Path(_PATHS["outputs"]["root"])


def main() -> None:
    print("[pretrained_align] loading libero3 ids ...", flush=True)
    libero3_ids: list[str] = []
    for p in sorted(LIBERO3_DIR.glob("*.pt")):
        d = torch.load(p, map_location="cpu", weights_only=False)
        libero3_ids.extend(d["id"])
    N = len(libero3_ids)
    print(f"[pretrained_align] libero3: {N} rows", flush=True)

    print("[pretrained_align] loading pretrained shards ...", flush=True)
    pre_id_to_idx: dict[str, tuple[int, int]] = {}  # id -> (shard_idx, row)
    shard_paths = sorted(PRETRAINED_DIR.glob("z_rgb_train_shard0_0_part*.pt"))
    shards: list[dict] = []
    for si, p in enumerate(shard_paths):
        d = torch.load(p, map_location="cpu", weights_only=False)
        shards.append(d)
        for ri, sid in enumerate(d["ids"]):
            pre_id_to_idx[sid] = (si, ri)
        if si % 8 == 0:
            print(f"  shard {si}: cumulative ids={len(pre_id_to_idx)}", flush=True)
    print(f"[pretrained_align] pretrained: {len(pre_id_to_idx)} unique ids", flush=True)

    missing = [sid for sid in libero3_ids if sid not in pre_id_to_idx]
    if missing:
        raise SystemExit(f"[pretrained_align] {len(missing)} libero3 ids missing from pretrained. examples: {missing[:5]}")

    last_mlp = np.zeros((N, 4096), dtype=np.float32)
    post_vq_idx = np.zeros((N, 4), dtype=np.int32)
    print("[pretrained_align] aligning rows ...", flush=True)
    for i, sid in enumerate(libero3_ids):
        si, ri = pre_id_to_idx[sid]
        last_mlp[i] = shards[si]["z_rgb_features"][ri].float().numpy()
        post_vq_idx[i] = shards[si]["z_rgb_indices"][ri].numpy().astype(np.int32)
        if (i + 1) % 50000 == 0:
            print(f"  aligned {i + 1}/{N}", flush=True)

    out_path = OUT_DIR / f"_pretrained_lapa_cache__libero3__n{N}.npz"
    np.savez(out_path, last_mlp=last_mlp, post_vq_idx=post_vq_idx, ids=np.array(libero3_ids, dtype=object))
    print(f"[pretrained_align] wrote {out_path}", flush=True)
    print(f"  last_mlp: {last_mlp.shape} {last_mlp.dtype}  ({last_mlp.nbytes/1e9:.2f} GB)", flush=True)
    print(f"  post_vq_idx: {post_vq_idx.shape} {post_vq_idx.dtype}  range=[{post_vq_idx.min()},{post_vq_idx.max()}]", flush=True)


if __name__ == "__main__":
    main()
