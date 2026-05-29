"""Figure X5 — Quantization-collapse evidence on libero3.

Companion to figX1–X3. Two panels:
  (a) Distinct per-step feature vectors per representation (log-scale bars).
  (b) Sorted cumulative-occupancy curves for the *post-VQ* representations.

Goal: make it visually obvious that the LAQ depth post-VQ codebook (vocab=8,
4 slots → 4096 possible codes) collapses to a tiny set of distinct codes,
while the LAPA RGB post-VQ codebook (vocab=8192, 4 slots) is broadly used.
Continuous representations (pre-VQ, MLP hidden states) are all-unique by
construction.

Inputs:
  - libero3 shards (for z_depth_indices, z_depth_feature, feature_model{2,4})
  - outputs/_lapa_rgb_cache__libero3__n304504.npz       (codes_4, pre_vq)
  - outputs/_pretrained_lapa_cache__libero3__n304504.npz (post_vq_idx, last_mlp)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import apply_style, save_figure  # type: ignore

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from lapa_geom.utils.paths import load_paths  # noqa: E402

_PATHS = load_paths()
DATA_DIR = Path(_PATHS["datasets"]["libero3_features"])
_OUT = Path(_PATHS["outputs"]["root"])
RGB_CACHE = _OUT / "_lapa_rgb_cache__libero3__n304504.npz"
PRE_CACHE = _OUT / "_pretrained_lapa_cache__libero3__n304504.npz"


# Reuse colours from figX_grouped_probe_report so panels match.
COLORS = {
    "lapa_rgb_pre_vq":           "#8da0cb",
    "lapa_rgb_post_vq_concat":   "#1b9e77",
    "z_depth_feature":           "#7570b3",
    "z_depth_indices":           "#386cb0",
    "feature_model4":            "#a6761d",
    "feature_model2":            "#e78ac3",
    "pretrained_lapa_last_mlp":  "#fc8d62",
}
LABELS = {
    "lapa_rgb_pre_vq":           "LAPA-libero RGB\npre-VQ (64d)",
    "lapa_rgb_post_vq_concat":   "LAPA-libero RGB\npost-VQ (4×8192 codes)",
    "z_depth_feature":           "Pre-VQ Depth Model\n(1024d)",
    "z_depth_indices":           "Post-VQ Depth Model\n(4×8 codes)",
    "feature_model4":            "Model 4 Output\nFeatures (1024d)",
    "feature_model2":            "Model 2 Output\nFeatures (1024d)",
    "pretrained_lapa_last_mlp":  "Pretrained LAPA\nfeatures (4096d)",
}
ORDER = [
    "lapa_rgb_post_vq_concat",
    "z_depth_indices",
    "lapa_rgb_pre_vq",
    "z_depth_feature",
    "feature_model4",
    "feature_model2",
    "pretrained_lapa_last_mlp",
]
POST_VQ_KEYS = ["lapa_rgb_post_vq_concat", "z_depth_indices"]


def _row_unique_counts(X: np.ndarray) -> tuple[int, np.ndarray]:
    """Return (n_distinct, sorted-descending counts of distinct rows)."""
    Xv = np.ascontiguousarray(X).view([("", X.dtype)] * X.shape[1])
    _, counts = np.unique(Xv, return_counts=True)
    counts = np.sort(counts)[::-1]
    return int(len(counts)), counts


def _load_libero3_codes_and_continuous() -> dict[str, np.ndarray]:
    """Load only what we need for libero3, sequentially across 38 shards."""
    shards = sorted(DATA_DIR.glob("z_depth_train_shard0_merged_part*.pt"))
    assert len(shards) == 38, f"expected 38 shards, got {len(shards)}"
    z_idx, z_feat, fm2, fm4 = [], [], [], []
    for p in shards:
        d = torch.load(p, map_location="cpu", weights_only=False)
        z_idx.append(d["z_depth_indices"].cpu().numpy().astype(np.int32))
        z_feat.append(d["z_depth_feature"].cpu().numpy().astype(np.float32))
        fm2.append(d["feature_model2"].cpu().numpy().astype(np.float32))
        fm4.append(d["feature_model4"].cpu().numpy().astype(np.float32))
    return {
        "z_depth_indices": np.concatenate(z_idx, axis=0),     # (N, 4) int32
        "z_depth_feature": np.concatenate(z_feat, axis=0),    # (N, 1024) f32
        "feature_model2":  np.concatenate(fm2, axis=0),
        "feature_model4":  np.concatenate(fm4, axis=0),
    }


def main():
    apply_style()

    print("[loader] reading libero3 shards (depth+finetuned features) …", flush=True)
    libero = _load_libero3_codes_and_continuous()
    N = libero["z_depth_indices"].shape[0]
    print(f"[loader] N = {N:,}", flush=True)

    print("[loader] reading RGB cache …", flush=True)
    drgb = np.load(RGB_CACHE)
    rgb_pre_vq        = drgb["pre_vq"].astype(np.float32, copy=False)   # (N, 64)
    rgb_post_vq_codes = drgb["codes_4"].astype(np.int32, copy=False)    # (N, 4)
    print("[loader] reading pretrained LAPA cache …", flush=True)
    dpre = np.load(PRE_CACHE, allow_pickle=True)
    pretrained_mlp = dpre["last_mlp"].astype(np.float32, copy=False)    # (N, 4096)

    feats: dict[str, np.ndarray] = {
        "lapa_rgb_pre_vq":          rgb_pre_vq,
        "lapa_rgb_post_vq_concat":  rgb_post_vq_codes,    # use raw codes (4 ints) for unique-row counts
        "z_depth_feature":          libero["z_depth_feature"],
        "z_depth_indices":          libero["z_depth_indices"],  # (N, 4) int32
        "feature_model4":           libero["feature_model4"],
        "feature_model2":           libero["feature_model2"],
        "pretrained_lapa_last_mlp": pretrained_mlp,
    }

    print("[count] computing distinct-row counts …", flush=True)
    n_distinct: dict[str, int] = {}
    occupancy_counts: dict[str, np.ndarray] = {}
    for k, X in feats.items():
        n, counts = _row_unique_counts(X)
        n_distinct[k] = n
        if k in POST_VQ_KEYS:
            occupancy_counts[k] = counts
        print(f"  {k:30s}  shape={tuple(X.shape)}  distinct={n:,}", flush=True)

    # ---------------- Figure ----------------
    fig = plt.figure(figsize=(13.5, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.24)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ---- (a) distinct vector counts ----
    keys = ORDER
    n_arr = np.array([n_distinct[k] for k in keys], dtype=np.int64)
    x = np.arange(len(keys))
    bars = ax_a.bar(x, n_arr, color=[COLORS[k] for k in keys],
                    edgecolor="black", linewidth=0.6)
    ax_a.set_yscale("log")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([LABELS[k] for k in keys], rotation=28, ha="right",
                         fontsize=7.4)
    ax_a.set_ylabel("distinct per-step feature vectors  (log scale)")
    ax_a.set_title("(a) Codebook usage — distinct vectors over $N$ = "
                   f"{N:,} steps")
    ax_a.axhline(N, color="0.55", lw=0.8, ls="--", zorder=0)
    ax_a.text(-0.45, N * 1.6, f"$N$ = {N:,} steps",
              color="0.35", fontsize=7.5, ha="left", va="bottom")
    for rect, n in zip(bars, n_arr):
        ax_a.text(rect.get_x() + rect.get_width() / 2, n * 1.18,
                  f"{n:,}", ha="center", va="bottom", fontsize=7.4)
    ax_a.set_ylim(0.7, N * 8)
    ax_a.grid(True, axis="y", alpha=0.18, lw=0.5)

    # ---- (b) sorted cumulative occupancy ----
    for k in POST_VQ_KEYS:
        counts = occupancy_counts[k]
        share = counts / counts.sum()
        cum = np.cumsum(share)
        rank = np.arange(1, len(share) + 1)
        ax_b.plot(rank, cum, "-", color=COLORS[k], lw=1.8,
                  label=f"{LABELS[k].replace(chr(10), ' ')}  ({len(counts):,} codes)")
        # Annotate codes-to-90% threshold
        n90 = int(np.searchsorted(cum, 0.9) + 1)
        ax_b.axvline(n90, color=COLORS[k], lw=0.6, ls=":", alpha=0.7)
        ax_b.text(n90, 0.15, f"{n90} codes\n→ 90% mass",
                  color=COLORS[k], fontsize=7.0, ha="left", va="bottom",
                  rotation=0)
    ax_b.set_xscale("log")
    ax_b.set_xlabel("code rank  (descending frequency, log scale)")
    ax_b.set_ylabel("cumulative sample share")
    ax_b.set_title("(b) Cumulative occupancy of post-VQ codes")
    ax_b.set_ylim(0, 1.02)
    ax_b.axhline(1.0, color="0.7", lw=0.5, zorder=0)
    ax_b.axhline(0.9, color="0.7", lw=0.5, ls="--", zorder=0)
    ax_b.grid(True, alpha=0.25, lw=0.5)
    ax_b.legend(loc="lower right", frameon=False, fontsize=8.0)

    fig.suptitle("Quantization collapse on libero3 — LAQ depth post-VQ collapses to a tiny code subset",
                 fontsize=10.5, y=0.99)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.30, wspace=0.24)

    meta = {
        "n_steps": int(N),
        "n_distinct": {k: int(v) for k, v in n_distinct.items()},
        "post_vq_codes_to_90pct": {
            k: int(np.searchsorted(np.cumsum(occupancy_counts[k] / occupancy_counts[k].sum()), 0.9) + 1)
            for k in POST_VQ_KEYS
        },
    }
    paths = save_figure(fig, "figX5_quant_collapse_libero3", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
