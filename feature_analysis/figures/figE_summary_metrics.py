"""Figure E — summary metric grouped bar chart.

For each of the 4 canonical conditions on LIBERO-100 test, show probe metrics:
linear R^2, MLP R^2, MLP Spearman rho. A second panel shows the quantization
gap (pre-VQ minus post-VQ) per modality.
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
        print("[figE_summary_metrics] no runs available — skipping", flush=True)
        return
    probes = {k: get_probe_predictions(r, "mag") for k, r in runs.items()}

    keys = ["rgb_pre_vq", "rgb_post_vq", "depth_pre_vq", "depth_post_vq"]
    metric_specs = [
        ("r2_lin", r"Linear $R^2$"),
        ("r2_mlp", r"MLP $R^2$"),
        ("spearman_mlp", r"MLP Spearman $\rho$"),
    ]
    bar_colors = {
        "rgb_pre_vq":   "#d95f02",
        "rgb_post_vq":  "#a6611a",
        "depth_pre_vq": "#1b9e77",
        "depth_post_vq":"#7570b3",
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8),
                              gridspec_kw={"width_ratios": [1.6, 1.0]})

    # Left: grouped bars per metric.
    ax = axes[0]
    n_groups = len(metric_specs)
    n_cond = len(keys)
    width = 0.18
    x = np.arange(n_groups)
    for ci, key in enumerate(keys):
        vals = [float(probes[key][m]) for m, _ in metric_specs]
        ax.bar(x + (ci - (n_cond - 1) / 2) * width, vals,
               width=width, color=bar_colors[key], label=PANEL_TITLES[key],
               edgecolor="white", linewidth=0.4)
        for xi, v in zip(x + (ci - (n_cond - 1) / 2) * width, vals):
            ax.text(xi, v + 0.012 if v >= 0 else v - 0.04,
                    f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=7, color="0.2")
    ax.axhline(0.0, color="0.5", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metric_specs])
    ax.set_ylabel("probe metric")
    ax.set_title("Probe metrics — translation magnitude")
    ax.set_ylim(min(0.0, ax.get_ylim()[0]) - 0.05, max(0.85, ax.get_ylim()[1]))
    ax.legend(loc="upper left", frameon=False, fontsize=7.5, ncol=2)
    ax.grid(True, axis="y", alpha=0.25, lw=0.5)

    # Right: quantization gap (pre-VQ minus post-VQ) for MLP R^2.
    ax2 = axes[1]
    gaps = {
        "RGB": float(probes["rgb_pre_vq"]["r2_mlp"]) - float(probes["rgb_post_vq"]["r2_mlp"]),
        "Depth": float(probes["depth_pre_vq"]["r2_mlp"]) - float(probes["depth_post_vq"]["r2_mlp"]),
    }
    cs = ["#d95f02", "#1b9e77"]
    bars = ax2.bar(list(gaps.keys()), list(gaps.values()), color=cs,
                   edgecolor="white", linewidth=0.5, width=0.55)
    for b, v in zip(bars, gaps.values()):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.012,
                 f"{v:+.2f}", ha="center", va="bottom", fontsize=8.5, color="0.2")
    ax2.axhline(0.0, color="0.5", lw=0.6)
    ax2.set_ylabel(r"$\Delta R^2_{\mathrm{MLP}}$  (pre-VQ $-$ post-VQ)")
    ax2.set_title("Quantization gap")
    ax2.grid(True, axis="y", alpha=0.25, lw=0.5)

    fig.tight_layout()

    meta = {
        "split": "libero100_test",
        "metrics": {k: {m: float(probes[k][m]) for m, _ in metric_specs} for k in keys},
        "quantization_gap_mlp_r2": gaps,
    }
    paths = save_figure(fig, "figE_summary_metrics_libero100_test", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
