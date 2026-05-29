"""Figure A — main manifold figure.

2D PCA of cached features for the four canonical conditions on LIBERO-100 test,
colored by translation magnitude. Shared colorbar across all panels.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import (
    CANONICAL_LIBERO_TEST,
    PANEL_TITLES,
    apply_style,
    colormap,
    get_pca2,
    get_probe_predictions,
    load_run_or_none,
    save_figure,
    SEED,
)


def main():
    apply_style()
    cmap = colormap()

    runs = {k: load_run_or_none(v) for k, v in CANONICAL_LIBERO_TEST.items()}

    runs = {k: v for k, v in runs.items() if v is not None}
    if not runs:
        print("[figA_manifold] no runs available — skipping", flush=True)
        return
    # Subsample consistently for visual clarity (use same seed across panels).
    N_PLOT = 4000
    rng = np.random.default_rng(SEED)
    n_total = next(iter(runs.values())).X.shape[0]
    plot_idx = rng.choice(n_total, size=min(N_PLOT, n_total), replace=False)

    # Color normalization shared across panels — use percentiles on the union
    # of finite y_mag values to be robust to outliers.
    y_all = np.concatenate([r.y_mag[np.isfinite(r.y_mag)] for r in runs.values()])
    vmin, vmax = np.percentile(y_all, [2, 98])

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.4), constrained_layout=False)
    panel_keys = ["rgb_pre_vq", "rgb_post_vq", "depth_pre_vq", "depth_post_vq"]
    panel_letters = ["a", "b", "c", "d"]

    meta = {"runs": {}, "n_plotted": int(len(plot_idx)), "vmin": float(vmin), "vmax": float(vmax),
            "seed": SEED, "projection": "PCA-2", "color_target": "translation_mag_mm"}

    for ax, key, letter in zip(axes, panel_keys, panel_letters):
        run = runs[key]
        pca = get_pca2(run, n_components=2)
        coords = pca["coords"][plot_idx]
        c = run.y_mag[plot_idx]
        finite = np.isfinite(coords).all(axis=1) & np.isfinite(c)
        # Sort so high-magnitude points draw on top.
        order = np.argsort(c[finite])
        sc = ax.scatter(
            coords[finite][order, 0], coords[finite][order, 1],
            c=c[finite][order], cmap=cmap, vmin=vmin, vmax=vmax,
            s=6, alpha=0.55, linewidths=0,
            rasterized=True,
        )
        # Probe metrics footer
        probe = get_probe_predictions(run, target="mag")
        evr = pca["evr"]
        title = f"({letter}) {PANEL_TITLES[key]}"
        ax.set_title(title, pad=4)
        ax.set_xlabel(f"PC1 ({100*evr[0]:.1f}%)")
        if ax is axes[0]:
            ax.set_ylabel(f"PC2 ({100*evr[1]:.1f}%)")
        else:
            ax.set_ylabel(f"PC2 ({100*evr[1]:.1f}%)")
        ax.set_aspect("auto")
        ax.tick_params(length=2.5)
        # Footer with probe metrics
        footer = (f"$R^2_{{\\mathrm{{lin}}}}$={float(probe['r2_lin']):.2f}  "
                  f"$R^2_{{\\mathrm{{MLP}}}}$={float(probe['r2_mlp']):.2f}  "
                  f"$\\rho_{{\\mathrm{{MLP}}}}$={float(probe['spearman_mlp']):.2f}")
        ax.text(0.02, -0.22, footer, transform=ax.transAxes,
                fontsize=7.5, ha="left", va="top", color="0.25")
        meta["runs"][key] = {
            "path": str(run.path.relative_to(run.path.parents[2])),
            "n_total": int(run.X.shape[0]),
            "feature_dim": int(run.X.shape[1]),
            "model": run.meta.get("model_type"),
            "embed_mode": run.meta.get("embed_mode"),
            "explained_variance_ratio": [float(v) for v in evr],
            "probe": {k: float(probe[k]) for k in ("r2_lin","r2_mlp","mae_lin","mae_mlp",
                                                    "spearman_lin","spearman_mlp","baseline_mae")},
        }

    fig.subplots_adjust(left=0.05, right=0.91, top=0.88, bottom=0.20, wspace=0.28)
    cax = fig.add_axes([0.925, 0.22, 0.012, 0.62])
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label("translation magnitude (mm)")
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle("PCA(2) of latent features colored by per-step translation magnitude — LIBERO-100 test",
                 fontsize=10.5, y=0.99)

    paths = save_figure(fig, "figA_manifold_pca_libero100_test", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
