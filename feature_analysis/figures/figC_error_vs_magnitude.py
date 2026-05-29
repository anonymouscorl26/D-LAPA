"""Figure C — per-bin MAE vs ground-truth translation magnitude.

For each of the 4 conditions, compute per-bin MAE (using MLP probe predictions)
on the LIBERO-100 test split, with bootstrap 95% CIs.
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


COLORS = {
    "rgb_pre_vq":   "#d95f02",
    "rgb_post_vq":  "#a6611a",
    "depth_pre_vq": "#1b9e77",
    "depth_post_vq":"#7570b3",
}


def bin_stats(y_true, y_pred, edges, n_boot=200, seed=42):
    rng = np.random.default_rng(seed)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mae = np.full(len(centers), np.nan)
    lo = np.full(len(centers), np.nan)
    hi = np.full(len(centers), np.nan)
    counts = np.zeros(len(centers), dtype=int)
    for i in range(len(centers)):
        mask = (y_true >= edges[i]) & (y_true < edges[i + 1])
        n = int(mask.sum())
        counts[i] = n
        if n < 5:
            continue
        err = np.abs(y_pred[mask] - y_true[mask])
        mae[i] = float(err.mean())
        # bootstrap CI on the mean
        boot = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            boot[b] = err[idx].mean()
        lo[i] = float(np.percentile(boot, 2.5))
        hi[i] = float(np.percentile(boot, 97.5))
    return centers, mae, lo, hi, counts


def main():
    apply_style()
    runs = {k: load_run_or_none(v) for k, v in CANONICAL_LIBERO_TEST.items()}
    runs = {k: v for k, v in runs.items() if v is not None}
    if not runs:
        print("[figC_error_vs_magnitude] no runs available — skipping", flush=True)
        return
    probes = {k: get_probe_predictions(r, "mag") for k, r in runs.items()}

    # Use shared bin edges from union of y_true.
    yt_all = np.concatenate([p["y_true"] for p in probes.values()])
    edges = np.quantile(yt_all, np.linspace(0.0, 1.0, 9))
    edges[0] = max(0.0, edges[0])

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    # Left: MLP MAE per bin. Right: linear MAE per bin.
    for ax, pred_key, label in [
        (axes[0], "y_pred_mlp", "MLP probe"),
        (axes[1], "y_pred_lin", "Ridge linear"),
    ]:
        for key in ["rgb_pre_vq", "rgb_post_vq", "depth_pre_vq", "depth_post_vq"]:
            p = probes[key]
            c, mae, lo, hi, _ = bin_stats(p["y_true"], p[pred_key], edges)
            mask = ~np.isnan(mae)
            ax.fill_between(c[mask], lo[mask], hi[mask], color=COLORS[key], alpha=0.18, linewidth=0)
            ax.plot(c[mask], mae[mask], "-o", color=COLORS[key], lw=1.6, ms=4,
                    label=PANEL_TITLES[key])
        # baseline: predict-mean MAE per bin
        baseline_pred = np.full_like(p["y_true"], p["y_true"].mean())
        c, mae, _, _, _ = bin_stats(p["y_true"], baseline_pred, edges)
        ax.plot(c, mae, ":", color="0.5", lw=1.2, label="predict-mean baseline")
        ax.set_xlabel("ground-truth |Δt| (mm)  —  quantile-binned")
        ax.set_ylabel("mean absolute error (mm)")
        ax.set_title(label)
        ax.grid(True, axis="y", alpha=0.25, lw=0.5)
        ax.legend(loc="upper left", frameon=False, fontsize=7.5)

    fig.suptitle("Per-bin probe error vs ground-truth translation magnitude — LIBERO-100 test",
                 fontsize=10.5, y=1.0)
    fig.tight_layout()

    meta = {
        "split": "libero100_test",
        "n_bins": int(len(edges) - 1),
        "edges_mm": [float(e) for e in edges],
        "runs": {k: str(r.path).split("LAPA-Geo-Correlation/")[-1] for k, r in runs.items()},
    }
    paths = save_figure(fig, "figC_error_vs_magnitude_libero100_test", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
