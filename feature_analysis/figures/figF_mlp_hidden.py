"""Figure F — PCA manifold of MLP-probe penultimate activations.

For each of the 4 LIBERO-100 conditions, train (or load cached) the same
MLPRegressor used by figA/figB, extract the second hidden layer (256-D)
activations on the held-out test fold, project to PCA-2, and plot.

Companion: alongside each MLP-hidden panel, draw the original input-feature
PCA panel for the same samples — so the reader can see whether the MLP has
sharpened the magnitude organisation.

Saves:
  figF_mlp_hidden_pca_libero_v1.png — single row of 4 MLP-hidden PCA panels
  figF_mlp_hidden_vs_input_libero_v2.png — 2 rows × 4 cols (input vs hidden)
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
    get_mlp_hidden,
    get_pca2,
    load_run_or_none,
    save_figure,
    SEED,
)


def _pca_of(H):
    from sklearn.decomposition import PCA
    p = PCA(n_components=2, random_state=SEED)
    return p.fit_transform(H), p.explained_variance_ratio_


def _v1(runs, hiddens):
    apply_style()
    cmap = colormap()
    panel_keys = ["rgb_pre_vq", "rgb_post_vq", "depth_pre_vq", "depth_post_vq"]
    panel_letters = ["a", "b", "c", "d"]

    y_all = np.concatenate([h["y_true"] for h in hiddens.values()])
    vmin, vmax = np.percentile(y_all, [2, 98])

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.4))
    sc_last = None
    meta = {"version": "v1", "vmin": float(vmin), "vmax": float(vmax), "runs": {}}
    for ax, key, letter in zip(axes, panel_keys, panel_letters):
        h = hiddens[key]
        H_test = h["H_all"][h["idx_test"]]
        coords, evr = _pca_of(H_test)
        c = h["y_true"]
        order = np.argsort(c)
        sc_last = ax.scatter(coords[order, 0], coords[order, 1],
                             c=c[order], cmap=cmap, vmin=vmin, vmax=vmax,
                             s=8, alpha=0.6, linewidths=0, rasterized=True)
        ax.set_title(f"({letter}) {PANEL_TITLES[key]}", pad=4)
        ax.set_xlabel(f"PC1 ({100*evr[0]:.1f}%)")
        if ax is axes[0]:
            ax.set_ylabel(f"PC2 ({100*evr[1]:.1f}%)")
        else:
            ax.set_ylabel(f"PC2 ({100*evr[1]:.1f}%)")
        ax.text(0.02, -0.22,
                f"$R^2_{{\\mathrm{{MLP}}}}$={float(h['r2_mlp']):.2f}  MAE={float(h['mae_mlp']):.2f} mm  N={len(c):,}",
                transform=ax.transAxes, fontsize=7.5, color="0.25")
        meta["runs"][key] = {
            "rel_path": str(runs[key].path).split("LAPA-Geo-Correlation/")[-1],
            "feature_dim_input": int(runs[key].X.shape[1]),
            "feature_dim_hidden": int(h["H_all"].shape[1]),
            "n_test": int(len(c)),
            "evr_hidden": [float(v) for v in evr],
            "r2_mlp": float(h["r2_mlp"]),
            "mae_mlp": float(h["mae_mlp"]),
        }

    fig.subplots_adjust(left=0.05, right=0.92, top=0.88, bottom=0.20, wspace=0.28)
    cax = fig.add_axes([0.935, 0.22, 0.012, 0.62])
    cbar = fig.colorbar(sc_last, cax=cax)
    cbar.set_label("translation magnitude (mm)")

    fig.suptitle("PCA(2) of MLP-probe penultimate activations colored by translation magnitude — LIBERO-100 test",
                 fontsize=10.5, y=0.99)

    paths = save_figure(fig, "figF_mlp_hidden_pca_libero_v1", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


def _v2_compare(runs, hiddens):
    """Two rows: top=input-feature PCA on test set, bottom=hidden-feature PCA."""
    apply_style()
    cmap = colormap()
    panel_keys = ["rgb_pre_vq", "rgb_post_vq", "depth_pre_vq", "depth_post_vq"]
    panel_letters_top = ["a", "b", "c", "d"]
    panel_letters_bot = ["e", "f", "g", "h"]

    y_all = np.concatenate([h["y_true"] for h in hiddens.values()])
    vmin, vmax = np.percentile(y_all, [2, 98])

    fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.4))
    sc_last = None
    meta = {"version": "v2", "vmin": float(vmin), "vmax": float(vmax), "runs": {}}
    for ci, (key, lt, lb) in enumerate(zip(panel_keys, panel_letters_top, panel_letters_bot)):
        h = hiddens[key]
        run = runs[key]

        # Top row — input PCA on test fold
        pca_in = get_pca2(run, n_components=2)
        valid_in_idx = h["idx_valid"][h["idx_test"]]  # original-X indices for test rows
        coords_in = pca_in["coords"][valid_in_idx]
        c = h["y_true"]
        order = np.argsort(c)
        ax_t = axes[0, ci]
        ax_t.scatter(coords_in[order, 0], coords_in[order, 1],
                     c=c[order], cmap=cmap, vmin=vmin, vmax=vmax,
                     s=8, alpha=0.6, linewidths=0, rasterized=True)
        ax_t.set_title(f"({lt}) {PANEL_TITLES[key]} — input features", pad=3)
        if ci == 0:
            ax_t.set_ylabel("PC2 (input)")
        ax_t.set_xlabel("PC1 (input)")

        # Bottom row — MLP-hidden PCA
        coords_h, evr_h = _pca_of(h["H_all"][h["idx_test"]])
        ax_b = axes[1, ci]
        sc_last = ax_b.scatter(coords_h[order, 0], coords_h[order, 1],
                               c=c[order], cmap=cmap, vmin=vmin, vmax=vmax,
                               s=8, alpha=0.6, linewidths=0, rasterized=True)
        ax_b.set_title(f"({lb}) {PANEL_TITLES[key]} — MLP penultimate", pad=3)
        if ci == 0:
            ax_b.set_ylabel("PC2 (hidden)")
        ax_b.set_xlabel(f"PC1 (hidden, {100*evr_h[0]:.0f}% / {100*evr_h[1]:.0f}%)")
        ax_b.text(0.02, -0.30,
                  f"$R^2_{{\\mathrm{{MLP}}}}$={float(h['r2_mlp']):.2f}  MAE={float(h['mae_mlp']):.2f} mm",
                  transform=ax_b.transAxes, fontsize=7.5, color="0.25")
        meta["runs"][key] = {
            "rel_path": str(run.path).split("LAPA-Geo-Correlation/")[-1],
            "feature_dim_input": int(run.X.shape[1]),
            "feature_dim_hidden": int(h["H_all"].shape[1]),
            "n_test": int(len(c)),
            "evr_hidden": [float(v) for v in evr_h],
            "r2_mlp": float(h["r2_mlp"]),
            "mae_mlp": float(h["mae_mlp"]),
        }

    fig.subplots_adjust(left=0.05, right=0.92, top=0.93, bottom=0.10, wspace=0.28, hspace=0.42)
    cax = fig.add_axes([0.935, 0.16, 0.012, 0.70])
    fig.colorbar(sc_last, cax=cax, label="translation magnitude (mm)")
    fig.suptitle("Input features vs MLP-probe penultimate activations — LIBERO-100 test (PCA-2, test fold)",
                 fontsize=10.5, y=0.99)

    paths = save_figure(fig, "figF_mlp_hidden_vs_input_libero_v2", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


def main():
    runs = {k: load_run_or_none(v) for k, v in CANONICAL_LIBERO_TEST.items()}
    runs = {k: v for k, v in runs.items() if v is not None}
    if not runs:
        print("[figF_mlp_hidden] no runs available — skipping", flush=True)
        return
    print("Training/loading MLP probes and extracting penultimate activations…")
    hiddens = {k: get_mlp_hidden(r, "mag") for k, r in runs.items()}
    _v1(runs, hiddens)
    _v2_compare(runs, hiddens)


if __name__ == "__main__":
    main()
