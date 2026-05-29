"""Figure D — 3D manifold view (PCA xy + magnitude as z-axis).

For each of the 4 LIBERO conditions:
  x, y = PC1, PC2 of cached features
  z    = ground-truth translation magnitude
  color also = magnitude (so it reads on a 2D companion view)

Saves two variants:
  v1: 4-panel 3D figure, single fixed camera angle
  v2: 2D companion (PC1 on x, magnitude on y) for the same data — easier
      to read in print and acts as a sanity check.

If the manifold has a clean "magnitude sheet", points should rise smoothly
along z without folding back. Post-VQ panels should look discontinuous.
"""
from __future__ import annotations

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


N_PLOT = 3000


def _subsample(run):
    rng = np.random.default_rng(SEED)
    n = run.X.shape[0]
    pca = get_pca2(run, n_components=2)
    coords = pca["coords"]
    finite = np.isfinite(coords).all(axis=1) & np.isfinite(run.y_mag)
    idx = np.where(finite)[0]
    if len(idx) > N_PLOT:
        idx = rng.choice(idx, N_PLOT, replace=False)
    return coords[idx], run.y_mag[idx]


def _v1_3d(runs):
    apply_style()
    cmap = colormap()
    panel_keys = ["rgb_pre_vq", "rgb_post_vq", "depth_pre_vq", "depth_post_vq"]
    panel_letters = ["a", "b", "c", "d"]

    y_all = np.concatenate([runs[k].y_mag[np.isfinite(runs[k].y_mag)] for k in panel_keys])
    vmin, vmax = np.percentile(y_all, [2, 98])

    fig = plt.figure(figsize=(13.5, 4.2))
    sc_last = None
    for i, (key, letter) in enumerate(zip(panel_keys, panel_letters)):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        coords, c = _subsample(runs[key])
        order = np.argsort(c)
        sc_last = ax.scatter(coords[order, 0], coords[order, 1], c[order],
                             c=c[order], cmap=cmap, vmin=vmin, vmax=vmax,
                             s=4, alpha=0.55, depthshade=False, linewidths=0)
        ax.set_title(f"({letter}) {PANEL_TITLES[key]}", pad=2, y=0.98)
        ax.set_xlabel("PC1", labelpad=-6, fontsize=7.5)
        ax.set_ylabel("PC2", labelpad=-6, fontsize=7.5)
        ax.set_zlabel("|$\\Delta t$| (mm)", labelpad=-6, fontsize=7.5)
        ax.view_init(elev=18, azim=-58)
        ax.tick_params(axis="both", which="major", labelsize=6.5, pad=-2)
        ax.set_box_aspect((1.0, 1.0, 0.9))
        # Probe metric in title's secondary line
        probe = get_probe_predictions(runs[key], "mag")
        ax.text2D(0.04, 0.02,
                  f"$R^2_{{\\mathrm{{MLP}}}}$={float(probe['r2_mlp']):.2f}",
                  transform=ax.transAxes, fontsize=7.5, color="0.25")

    fig.subplots_adjust(left=0.02, right=0.92, top=0.92, bottom=0.06, wspace=0.10)
    cax = fig.add_axes([0.94, 0.18, 0.012, 0.62])
    cbar = fig.colorbar(sc_last, cax=cax)
    cbar.set_label("translation magnitude (mm)")

    fig.suptitle("PCA-2 (xy) + ground-truth translation magnitude (z) — LIBERO-100 test (3,000 sampled)",
                 fontsize=10.5, y=1.0)

    meta = {"version": "v1_3d", "n_plotted": N_PLOT, "vmin": float(vmin), "vmax": float(vmax),
            "view": {"elev": 18, "azim": -58},
            "runs": {k: str(runs[k].path).split("LAPA-Geo-Correlation/")[-1] for k in panel_keys}}
    paths = save_figure(fig, "figD_3d_manifold_libero_v1", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


def _v2_2d_companion(runs):
    apply_style()
    cmap = colormap()
    panel_keys = ["rgb_pre_vq", "rgb_post_vq", "depth_pre_vq", "depth_post_vq"]
    panel_letters = ["a", "b", "c", "d"]

    y_all = np.concatenate([runs[k].y_mag[np.isfinite(runs[k].y_mag)] for k in panel_keys])
    vmin, vmax = np.percentile(y_all, [2, 98])

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.4), sharey=True)
    sc_last = None
    for ax, key, letter in zip(axes, panel_keys, panel_letters):
        coords, c = _subsample(runs[key])
        order = np.argsort(c)
        sc_last = ax.scatter(coords[order, 0], c[order],
                             c=c[order], cmap=cmap, vmin=vmin, vmax=vmax,
                             s=6, alpha=0.55, linewidths=0, rasterized=True)
        ax.set_title(f"({letter}) {PANEL_TITLES[key]}", pad=4)
        ax.set_xlabel("PC1")
        if ax is axes[0]:
            ax.set_ylabel("translation magnitude (mm)")
        ax.grid(True, alpha=0.18, lw=0.5)
    fig.subplots_adjust(left=0.05, right=0.92, top=0.88, bottom=0.16, wspace=0.10)
    cax = fig.add_axes([0.935, 0.20, 0.012, 0.60])
    fig.colorbar(sc_last, cax=cax, label="translation magnitude (mm)")
    fig.suptitle("PC1 vs translation magnitude (companion to 3D figure) — LIBERO-100 test",
                 fontsize=10.5, y=0.99)

    meta = {"version": "v2_2d_companion", "n_plotted": N_PLOT,
            "runs": {k: str(runs[k].path).split("LAPA-Geo-Correlation/")[-1] for k in panel_keys}}
    paths = save_figure(fig, "figD_3d_manifold_libero_v2_2d", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


def main():
    runs = {k: load_run_or_none(v) for k, v in CANONICAL_LIBERO_TEST.items()}
    runs = {k: v for k, v in runs.items() if v is not None}
    if not runs:
        print("[figD_3d_manifold] no runs available — skipping", flush=True)
        return
    _v1_3d(runs)
    _v2_2d_companion(runs)


if __name__ == "__main__":
    main()
