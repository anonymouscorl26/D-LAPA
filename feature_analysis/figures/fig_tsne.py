#!/usr/bin/env python3
"""Four-panel t-SNE figure for Section 3 (Feature Analysis).

Panels:
  (a) LAPA RGB baseline  (z_rgb_feature_input, 4096-d)
  (b) Stage-1 GT depth   (z_depth_feature_gt, 1024-d)  ← Teacher 1.2 target
  (c) Model 7.1 @ 15k    (z_depth_feature_pred_model7_1, 1024-d)  ← ours
  (d) Model 1  @ 15k     (z_depth_feature_pred_model1, 1024-d)   ← Teacher 1.1

All panels are coloured by normalised end-effector translation magnitude.
Points are a random stratified sample of N_SAMPLE pairs (for speed).

Usage:
    conda run -n lapa python3 figures/fig_tsne.py
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from mpl_toolkits.axes_grid1 import make_axes_locatable

import sys
sys.path.insert(0, str(Path(__file__).parent))
from fig_utils import apply_style

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SSV2_15K  = Path("/mnt/hdd/Linh/datasets/libero10_ssv2_steps/15k")
SHARD_GLOB = "all_models_val_libero10_part*.pt"

# Number of random samples drawn for t-SNE (keep ≤ 15k for reasonable speed)
N_SAMPLE = 12_000
TSNE_PERPLEXITY = 40
TSNE_ITER = 1_500
PCA_COMPONENTS = 50   # pre-reduction before t-SNE for high-d features
SEED = 42

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"

PANELS = [
    dict(
        key   = "z_rgb_feature_input",
        label = "(a) LAPA RGB baseline",
        title = r"LAPA RGB features ($4096$-d)",
        pca   = True,   # 4096-d → PCA first
    ),
    dict(
        key   = "z_depth_feature_pred_model6_1",
        label = "(b) Model 6.1 — index prediction",
        title = r"Model 6.1 @ 15k steps ($1024$-d)",
        pca   = False,
    ),
    dict(
        key   = "z_depth_feature_pred_model7_1",
        label = "(c) Model 7.1 — feat. distillation (ours)",
        title = r"Model 7.1 @ 15k steps ($1024$-d)",
        pca   = False,
    ),
    dict(
        key   = "z_depth_feature_pred_model1",
        label = "(d) Model 1 — Teacher 1.1 (collapsed)",
        title = r"Model 1 @ 15k steps ($1024$-d)",
        pca   = False,
    ),
]

# ---------------------------------------------------------------------------
# Load shards
# ---------------------------------------------------------------------------
def load_fields(shard_dir: Path, glob: str, keys: list[str],
                mag_key: str = "magnitude") -> tuple[dict, np.ndarray]:
    """Return {key: ndarray} and magnitude array from all shards."""
    arrays = {k: [] for k in keys}
    magnitudes = []
    for path in sorted(shard_dir.glob(glob)):
        shard = torch.load(path, map_location="cpu", weights_only=False)
        for k in keys:
            arrays[k].append(shard[k].float().numpy())
        magnitudes.append(np.asarray(shard[mag_key], dtype=np.float32).reshape(-1))
    return {k: np.concatenate(arrays[k], axis=0) for k in keys}, \
           np.concatenate(magnitudes, axis=0)


# ---------------------------------------------------------------------------
# t-SNE helper
# ---------------------------------------------------------------------------
def run_tsne(X: np.ndarray, use_pca: bool) -> np.ndarray:
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    if use_pca or X.shape[1] > PCA_COMPONENTS:
        X = PCA(n_components=PCA_COMPONENTS, random_state=SEED).fit_transform(X)
    emb = TSNE(
        n_components=2,
        perplexity=TSNE_PERPLEXITY,
        max_iter=TSNE_ITER,
        init="pca",
        learning_rate="auto",
        random_state=SEED,
        n_jobs=-1,
    ).fit_transform(X)
    return emb


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    apply_style()

    print(f"[load] {SSV2_15K}", flush=True)
    keys_needed = [p["key"] for p in PANELS]
    arrays, magnitude = load_fields(SSV2_15K, SHARD_GLOB, keys_needed)
    n_total = magnitude.shape[0]
    print(f"  loaded {n_total:,} pairs", flush=True)

    # --- stratified sample by magnitude quantile -------------------------
    rng = np.random.default_rng(SEED)
    n_sample = min(N_SAMPLE, n_total)
    # split into 10 equal-width bins, draw proportionally
    bins = np.percentile(magnitude, np.linspace(0, 100, 11))
    bins[-1] += 1e-6
    bin_idx = np.digitize(magnitude, bins) - 1
    chosen = []
    per_bin = n_sample // 10
    for b in range(10):
        idxs = np.where(bin_idx == b)[0]
        k = min(per_bin, len(idxs))
        chosen.append(rng.choice(idxs, size=k, replace=False))
    idx = np.concatenate(chosen)
    rng.shuffle(idx)
    print(f"  sampling {len(idx):,} points (stratified by magnitude)", flush=True)

    mag_sub = magnitude[idx]
    # clip top 1% to reduce outlier influence on colormap
    vmin, vmax = np.percentile(mag_sub, 1), np.percentile(mag_sub, 99)

    # --- compute t-SNE embeddings ----------------------------------------
    embeddings = []
    for panel in PANELS:
        k = panel["key"]
        X = arrays[k][idx]
        print(f"\n[tsne] {panel['label']}  X.shape={X.shape}", flush=True)
        emb = run_tsne(X, panel["pca"])
        embeddings.append(emb)
        print(f"  done.", flush=True)

    # --- figure ----------------------------------------------------------
    cmap = "plasma"
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.6))
    fig.subplots_adjust(wspace=0.05, left=0.01, right=0.885, top=0.91, bottom=0.02)

    scatter_kw = dict(s=1.1, linewidths=0, rasterized=True, cmap=cmap,
                      vmin=vmin, vmax=vmax, alpha=0.55)

    jitter_scale = 0.015  # fraction of range — breaks rendering artifacts from exact overlaps
    panel_letters = ["(a)", "(b)", "(c)", "(d)"]
    for ax, emb, panel, letter in zip(axes, embeddings, PANELS, panel_letters):
        ax.set_facecolor("#f7f7f7")
        rng2 = np.random.default_rng(SEED + 1)
        span = emb.ptp(axis=0)
        jitter = rng2.normal(0, jitter_scale * span, size=emb.shape)
        sc = ax.scatter(emb[:, 0] + jitter[:, 0], emb[:, 1] + jitter[:, 1],
                        c=mag_sub, **scatter_kw)

        ax.set_title(panel["title"], pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.5)
            sp.set_color("#cccccc")
        # panel letter in lower-left
        ax.text(0.03, 0.04, letter, transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="bottom",
                color="#222222")

    # --- shared colorbar ------------------------------------------------
    # place it to the right of the last axis
    cbar_ax = fig.add_axes([0.898, 0.12, 0.012, 0.68])
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax)
    cb.set_label(r"$|\Delta t|$ (normalised)", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)

    # --- save -----------------------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig_tsne.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
        print(f"[save] {out}", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
