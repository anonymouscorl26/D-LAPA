"""Figure A (t-SNE) — alternate manifold view to companion the PCA Fig A.

Two variants per dataset:
  v1: perplexity=30 (conservative; close to default for ~5K points)
  v2: perplexity=80 (more separated; emphasizes coarse structure)

Both are deterministic (random_state=42). Coordinates are cached.

Renders:
  outputs/figures/figA_manifold_tsne_libero100_test_v1.png
  outputs/figures/figA_manifold_tsne_libero100_test_v2.png
  outputs/figures/figA_manifold_tsne_calvin_full_v1.png
  outputs/figures/figA_manifold_tsne_calvin_full_v2.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import (
    CANONICAL_LIBERO_TEST,
    CANONICAL_CALVIN_FULL,
    PANEL_TITLES,
    SEED,
    apply_style,
    colormap,
    get_probe_predictions,
    get_tsne2,
    load_run_or_none,
    save_figure,
)


def _render(panels, runs, perplexity, dataset_label, out_name, n_subsample=4000):
    apply_style()
    cmap = colormap()
    panel_keys = ["rgb_pre_vq", "rgb_post_vq", "depth_pre_vq", "depth_post_vq"]
    panel_letters = ["a", "b", "c", "d"]

    # Shared colour scale (2–98% of union of magnitudes)
    y_all = np.concatenate([runs[k].y_mag[np.isfinite(runs[k].y_mag)] for k in panel_keys])
    vmin, vmax = np.percentile(y_all, [2, 98])

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.4))
    sc = None
    meta = {"perplexity": float(perplexity), "n_subsample": int(n_subsample),
            "seed": SEED, "dataset": dataset_label, "color_target": "translation_mag_mm",
            "vmin": float(vmin), "vmax": float(vmax), "runs": {}}
    for ax, key, letter in zip(axes, panel_keys, panel_letters):
        run = runs[key]
        ts = get_tsne2(run, perplexity=perplexity, init="pca",
                       n_iter=1000, subsample=n_subsample, seed=SEED)
        coords = ts["coords"]
        idx = ts["idx"]
        c = run.y_mag[idx]
        finite = np.isfinite(c)
        order = np.argsort(c[finite])
        sc = ax.scatter(coords[finite][order, 0], coords[finite][order, 1],
                        c=c[finite][order], cmap=cmap, vmin=vmin, vmax=vmax,
                        s=6, alpha=0.55, linewidths=0, rasterized=True)
        probe = get_probe_predictions(run, "mag")
        ax.set_title(f"({letter}) {PANEL_TITLES[key]}", pad=4)
        ax.set_xlabel("t-SNE 1")
        if ax is axes[0]:
            ax.set_ylabel("t-SNE 2")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ("left","bottom"):
            ax.spines[s].set_visible(True)
        footer = (f"$R^2_{{\\mathrm{{lin}}}}$={float(probe['r2_lin']):.2f}  "
                  f"$R^2_{{\\mathrm{{MLP}}}}$={float(probe['r2_mlp']):.2f}  "
                  f"$\\rho_{{\\mathrm{{MLP}}}}$={float(probe['spearman_mlp']):.2f}")
        ax.text(0.02, -0.10, footer, transform=ax.transAxes,
                fontsize=7.5, ha="left", va="top", color="0.25")
        meta["runs"][key] = {
            "rel_path": str(run.path).split("LAPA-Geo-Correlation/")[-1],
            "n_total": int(run.X.shape[0]),
            "n_plotted": int(np.isfinite(c).sum()),
            "feature_dim": int(run.X.shape[1]),
        }

    fig.subplots_adjust(left=0.04, right=0.91, top=0.86, bottom=0.18, wspace=0.18)
    cax = fig.add_axes([0.925, 0.20, 0.012, 0.62])
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label("translation magnitude (mm)")
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle(f"t-SNE (perplexity={perplexity:g}) of latent features colored by translation magnitude — {dataset_label}",
                 fontsize=10.5, y=0.99)

    paths = save_figure(fig, out_name, meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


def main():
    libero = {k: load_run_or_none(v) for k, v in CANONICAL_LIBERO_TEST.items()}
    libero = {k: v for k, v in libero.items() if v is not None}
    if not libero:
        print("[figA_manifold_tsne] no runs available — skipping", flush=True)
        return
    _render(None, libero, perplexity=30, dataset_label="LIBERO-100 test (4,000 sampled)",
            out_name="figA_manifold_tsne_libero100_test_v1", n_subsample=4000)
    _render(None, libero, perplexity=80, dataset_label="LIBERO-100 test (4,000 sampled)",
            out_name="figA_manifold_tsne_libero100_test_v2", n_subsample=4000)

    calvin = {k: load_run_or_none(v) for k, v in CANONICAL_CALVIN_FULL.items()}
    calvin = {k: v for k, v in calvin.items() if v is not None}
    if not calvin:
        print("[figA_manifold_tsne] no runs available — skipping", flush=True)
        return
    _render(None, calvin, perplexity=30, dataset_label="CALVIN val (5,000 sampled)",
            out_name="figA_manifold_tsne_calvin_full_v1", n_subsample=5000)
    _render(None, calvin, perplexity=80, dataset_label="CALVIN val (5,000 sampled)",
            out_name="figA_manifold_tsne_calvin_full_v2", n_subsample=5000)


if __name__ == "__main__":
    main()
