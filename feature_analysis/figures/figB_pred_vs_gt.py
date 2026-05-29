"""Figure B — predicted vs ground-truth scatter (translation magnitude).

2x4 layout: rows = {linear ridge, MLP}; cols = {RGB pre, RGB post, Depth pre, Depth post}.
LIBERO-100 test split, fixed seed 42.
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
)


def main():
    apply_style()
    runs = {k: load_run_or_none(v) for k, v in CANONICAL_LIBERO_TEST.items()}
    runs = {k: v for k, v in runs.items() if v is not None}
    if not runs:
        print("[figB_pred_vs_gt] no runs available — skipping", flush=True)
        return
    probes = {k: get_probe_predictions(r, "mag") for k, r in runs.items()}

    # Shared axis range for fair comparison.
    yt_all = np.concatenate([p["y_true"] for p in probes.values()])
    lo, hi = float(np.percentile(yt_all, 0.5)), float(np.percentile(yt_all, 99.5))
    lo = max(0.0, lo)

    fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.4),
                             sharex=True, sharey=True, constrained_layout=False)
    panel_keys = ["rgb_pre_vq", "rgb_post_vq", "depth_pre_vq", "depth_post_vq"]
    rows = [("y_pred_lin", "Ridge linear", "r2_lin", "mae_lin", "spearman_lin"),
            ("y_pred_mlp", "MLP",          "r2_mlp", "mae_mlp", "spearman_mlp")]

    meta = {"runs": {}, "split": "libero100_test", "n_per_panel": {}}
    for ri, (pred_key, row_label, r2k, maek, rhok) in enumerate(rows):
        for ci, key in enumerate(panel_keys):
            ax = axes[ri, ci]
            p = probes[key]
            yt, yp = p["y_true"], p[pred_key]
            # Hexbin for density at high N
            hb = ax.hexbin(yt, yp, gridsize=40, cmap="magma", mincnt=1,
                           extent=(lo, hi, lo, hi), bins="log", linewidths=0)
            ax.plot([lo, hi], [lo, hi], color="white", lw=0.9, ls="--", alpha=0.85)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(length=2.5)
            if ri == 0:
                ax.set_title(PANEL_TITLES[key])
            if ri == 1:
                ax.set_xlabel("ground-truth |Δt| (mm)")
            if ci == 0:
                ax.set_ylabel(f"{row_label}\npredicted |Δt| (mm)")
            r2, mae, rho = float(p[r2k]), float(p[maek]), float(p[rhok])
            ax.text(0.04, 0.96,
                    f"$R^2$={r2:.2f}\nMAE={mae:.2f}\n$\\rho$={rho:.2f}",
                    transform=ax.transAxes, va="top", ha="left",
                    fontsize=8, color="white",
                    bbox=dict(facecolor="0.15", edgecolor="none", alpha=0.75, pad=2.5))
            meta["n_per_panel"][f"{row_label}::{key}"] = int(len(yt))

    fig.subplots_adjust(left=0.07, right=0.97, top=0.93, bottom=0.08, wspace=0.10, hspace=0.10)
    fig.suptitle("Predicted vs ground-truth translation magnitude — LIBERO-100 test",
                 fontsize=10.5, y=0.985)

    for k, r in runs.items():
        meta["runs"][k] = {
            "path": str(r.path).split("LAPA-Geo-Correlation/")[-1],
            "n": int(r.X.shape[0]),
            "feature_dim": int(r.X.shape[1]),
        }
    paths = save_figure(fig, "figB_pred_vs_gt_libero100_test", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
