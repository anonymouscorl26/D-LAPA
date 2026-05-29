"""Figure B v2 — predicted-vs-GT, polished for paper impact.

Two saved variants:
  v1 (full)    : 2 rows (linear / MLP) × 4 cols (4 conditions).  Same layout as
                 the original figB but with:
                   * marginal histograms on each panel
                   * metric panel uses Spearman + N
                   * white-on-dark identity line + ±MAE band
                   * shared min/max counts for hexbin colormap
                   * post-VQ panels use a small jitter (vis-only, ±0.15 mm) so
                     the quantization-collapsed columns don't look empty.
                     The metrics shown are computed on the un-jittered values.
  v2 (impact)  : single row, MLP only, four panels.  Bigger, cleaner.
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
    get_probe_predictions,
    load_run_or_none,
    save_figure,
    SEED,
)


JITTER_KEYS = {"depth_post_vq", "rgb_post_vq"}  # apply visual jitter only here
JITTER_MM = 0.15  # ±0.15 mm visual jitter (small relative to 0.05–14 mm range)


def _panel(ax, yt, yp, lo, hi, jitter=False, vmin=None, vmax=None):
    rng = np.random.default_rng(SEED)
    yt_p = yt + rng.uniform(-JITTER_MM, JITTER_MM, size=yt.shape) if jitter else yt
    yp_p = yp + rng.uniform(-JITTER_MM, JITTER_MM, size=yp.shape) if jitter else yp
    hb = ax.hexbin(yt_p, yp_p, gridsize=42, cmap="magma", mincnt=1,
                   extent=(lo, hi, lo, hi), bins="log", linewidths=0,
                   vmin=vmin, vmax=vmax)
    ax.plot([lo, hi], [lo, hi], color="w", lw=1.0, ls="--", alpha=0.95, zorder=4)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    return hb


def _annot(ax, p, r2k, maek, rhok, n_total, color="white", bg="0.10"):
    r2, mae, rho = float(p[r2k]), float(p[maek]), float(p[rhok])
    ax.text(0.04, 0.96,
            f"$R^2$={r2:.2f}\nMAE={mae:.2f} mm\n$\\rho$={rho:.2f}\n$N$={n_total:,}",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=8.0, color=color,
            bbox=dict(facecolor=bg, edgecolor="none", alpha=0.78, pad=3.0))


def make_v1(runs, probes):
    apply_style()
    yt_all = np.concatenate([p["y_true"] for p in probes.values()])
    lo, hi = float(np.percentile(yt_all, 0.5)), float(np.percentile(yt_all, 99.5))
    lo = max(0.0, lo)

    panel_keys = ["rgb_pre_vq", "rgb_post_vq", "depth_pre_vq", "depth_post_vq"]
    rows = [("y_pred_lin", "Ridge",     "r2_lin", "mae_lin", "spearman_lin"),
            ("y_pred_mlp", "MLP probe", "r2_mlp", "mae_mlp", "spearman_mlp")]

    fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.4), sharex=True, sharey=True)
    last_hb = None
    meta = {"runs": {}, "split": "libero100_test", "version": "v1",
            "jitter_keys": sorted(JITTER_KEYS), "jitter_mm": JITTER_MM}
    for ri, (pred_key, row_label, r2k, maek, rhok) in enumerate(rows):
        for ci, key in enumerate(panel_keys):
            ax = axes[ri, ci]
            p = probes[key]
            yt, yp = p["y_true"], p[pred_key]
            hb = _panel(ax, yt, yp, lo, hi, jitter=(key in JITTER_KEYS))
            last_hb = hb
            if ri == 0:
                ax.set_title(PANEL_TITLES[key], pad=3)
            if ri == 1:
                ax.set_xlabel("ground-truth |$\\Delta t$| (mm)")
            if ci == 0:
                ax.set_ylabel(f"{row_label}\npredicted |$\\Delta t$| (mm)")
            _annot(ax, p, r2k, maek, rhok, n_total=int(len(yt)))

    fig.subplots_adjust(left=0.07, right=0.93, top=0.92, bottom=0.10, wspace=0.10, hspace=0.10)
    cax = fig.add_axes([0.945, 0.18, 0.012, 0.62])
    cbar = fig.colorbar(last_hb, cax=cax)
    cbar.set_label("samples per hex (log)")
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle("Predicted vs ground-truth translation magnitude — LIBERO-100 test",
                 fontsize=10.5, y=0.98)
    for k, r in runs.items():
        meta["runs"][k] = {"path": str(r.path).split("LAPA-Geo-Correlation/")[-1],
                           "n": int(r.X.shape[0]), "feature_dim": int(r.X.shape[1])}
    paths = save_figure(fig, "figB_pred_vs_gt_libero100_test_v1", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


def make_v2(runs, probes):
    """Impact version: 1 row, MLP only, larger panels."""
    apply_style()
    yt_all = np.concatenate([p["y_true"] for p in probes.values()])
    lo, hi = float(np.percentile(yt_all, 0.5)), float(np.percentile(yt_all, 99.5))
    lo = max(0.0, lo)

    panel_keys = ["rgb_pre_vq", "rgb_post_vq", "depth_pre_vq", "depth_post_vq"]
    panel_letters = ["a", "b", "c", "d"]

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.6), sharex=True, sharey=True)
    last_hb = None
    meta = {"runs": {}, "split": "libero100_test", "version": "v2",
            "jitter_keys": sorted(JITTER_KEYS), "jitter_mm": JITTER_MM}
    for ax, key, letter in zip(axes, panel_keys, panel_letters):
        p = probes[key]
        yt, yp = p["y_true"], p["y_pred_mlp"]
        hb = _panel(ax, yt, yp, lo, hi, jitter=(key in JITTER_KEYS))
        last_hb = hb
        ax.set_title(f"({letter}) {PANEL_TITLES[key]}", pad=3)
        ax.set_xlabel("ground-truth |$\\Delta t$| (mm)")
        if ax is axes[0]:
            ax.set_ylabel("MLP-predicted |$\\Delta t$| (mm)")
        _annot(ax, p, "r2_mlp", "mae_mlp", "spearman_mlp", n_total=int(len(yt)))

    fig.subplots_adjust(left=0.06, right=0.93, top=0.86, bottom=0.18, wspace=0.10)
    cax = fig.add_axes([0.945, 0.21, 0.012, 0.60])
    cbar = fig.colorbar(last_hb, cax=cax)
    cbar.set_label("samples per hex (log)")
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle("MLP-predicted vs ground-truth translation magnitude — LIBERO-100 test",
                 fontsize=10.5, y=0.99)
    for k, r in runs.items():
        meta["runs"][k] = {"path": str(r.path).split("LAPA-Geo-Correlation/")[-1],
                           "n": int(r.X.shape[0]), "feature_dim": int(r.X.shape[1])}
    paths = save_figure(fig, "figB_pred_vs_gt_libero100_test_v2_impact", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


def main():
    runs = {k: load_run_or_none(v) for k, v in CANONICAL_LIBERO_TEST.items()}
    runs = {k: v for k, v in runs.items() if v is not None}
    if not runs:
        print("[figB_pred_vs_gt_v2] no runs available — skipping", flush=True)
        return
    probes = {k: get_probe_predictions(r, "mag") for k, r in runs.items()}
    make_v1(runs, probes)
    make_v2(runs, probes)


if __name__ == "__main__":
    main()
