"""Build the LAQ-OpenX feature cache aligned to libero3 row order.

Reads downloaded `downloads/laq_openx/z_rgb_train_shard0/z_rgb_train_shard0_stage1_part*.pt`
files (38 parts, total 304504 samples), and writes
`outputs/_laq_openx_cache__libero3__n304504.npz` with:
  features (N, 1024) float32  — z_rgb pre-VQ features from LAQ pretrained on OpenX
  indices  (N, 4)    int32    — z_rgb post-VQ codebook indices
  ids      (N,)      object   — same `ids` strings as the libero3 shards

Alignment is verified against the existing pretrained_lapa cache id list.
"""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from lapa_geom.utils.paths import load_paths  # noqa: E402

_PATHS = load_paths()
DL_DIR = Path(_PATHS["downloads"]["laq_openx"])
_OUT_ROOT = Path(_PATHS["outputs"]["root"])
OUT = _OUT_ROOT / "_laq_openx_cache__libero3__n304504.npz"
REF_CACHE = _OUT_ROOT / "_pretrained_lapa_cache__libero3__n304504.npz"


def main():
    parts = sorted(DL_DIR.glob("z_rgb_train_shard0_stage1_part*.pt"))
    print(f"[laq_openx] found {len(parts)} parts in {DL_DIR}", flush=True)
    assert len(parts) == 38, f"expected 38 parts, got {len(parts)}"

    feats, idxs, ids = [], [], []
    for p in parts:
        d = torch.load(p, map_location="cpu", weights_only=False)
        feats.append(d["z_rgb_feature"].float().numpy().astype(np.float32))
        idxs.append(d["z_rgb_indices"].numpy().astype(np.int32))
        ids.extend(d["id"])
        print(f"  {p.name}: features={tuple(d['z_rgb_feature'].shape)}", flush=True)
    feats = np.concatenate(feats, axis=0)
    idxs = np.concatenate(idxs, axis=0)
    ids = np.array(ids, dtype=object)
    print(f"[laq_openx] concatenated: features={feats.shape}, indices={idxs.shape}, ids={ids.shape}", flush=True)

    # Verify alignment against existing cache row order
    ref = np.load(REF_CACHE, allow_pickle=True)
    ref_ids = ref["ids"]
    assert len(ref_ids) == len(ids) == 304504
    if not np.array_equal(ref_ids, ids):
        print("[laq_openx] id order differs — reindexing to match reference cache row order", flush=True)
        id2i = {i: k for k, i in enumerate(ids)}
        order = np.array([id2i[i] for i in ref_ids], dtype=np.int64)
        feats = feats[order]
        idxs = idxs[order]
        ids = ids[order]
        assert np.array_equal(ids, ref_ids), "reindex failed"
    else:
        print("[laq_openx] id order matches reference cache exactly", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, features=feats, indices=idxs, ids=ids)
    print(f"[laq_openx] wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
