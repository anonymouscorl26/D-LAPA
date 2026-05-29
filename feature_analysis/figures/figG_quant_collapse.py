"""Figure G — Quantization collapse evidence.

Companion to Fig A. Two panels:
  (a) Bar chart of unique post-step feature vectors per condition (LIBERO + CALVIN).
  (b) Sorted code-occupancy (rank vs sample share) for the 4 *post-VQ* conditions.

Goal: make it visually obvious that the LAQ depth post-VQ codebook collapses
to a tiny number of distinct codes, while RGB post-VQ does not.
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
    apply_style,
    load_run_or_none,
    save_figure,
)


COLORS = {
    "rgb_pre_vq":   "#d95f02",
    "rgb_post_vq":  "#a6611a",
    "depth_pre_vq": "#1b9e77",
    "depth_post_vq":"#7570b3",
}


def _code_counts(X: np.ndarray) -> np.ndarray:
    """Return sorted-descending counts of distinct rows in X."""
    Xv = np.ascontiguousarray(X).view([("", X.dtype)] * X.shape[1])
    _, counts = np.unique(Xv, return_counts=True)
    counts = np.sort(counts)[::-1]
    return counts


def main():
    apply_style()

    libero = {k: load_run_or_none(v) for k, v in CANONICAL_LIBERO_TEST.items()}
    libero = {k: v for k, v in libero.items() if v is not None}
    if not libero:
        print("[figG_quant_collapse] no runs available — skipping", flush=True)
        return
    calvin = {k: load_run_or_none(v) for k, v in CANONICAL_CALVIN_FULL.items()}

    calvin = {k: v for k, v in calvin.items() if v is not None}
    if not calvin:
        print("[figG_quant_collapse] no runs available — skipping", flush=True)
        return
    fig = plt.figure(figsize=(11.0, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.3], wspace=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ---- (a) Distinct rows per condition ----
    keys = ["rgb_pre_vq", "rgb_post_vq", "depth_pre_vq", "depth_post_vq"]
    n_libero = [int(np.unique(libero[k].X, axis=0).shape[0]) for k in keys]
    n_calvin = [int(np.unique(calvin[k].X, axis=0).shape[0]) for k in keys]
    n_libero_total = libero["rgb_pre_vq"].X.shape[0]
    n_calvin_total = calvin["rgb_pre_vq"].X.shape[0]

    x = np.arange(len(keys))
    w = 0.38
    bars_l = ax_a.bar(x - w/2, n_libero, w, label=f"LIBERO-100 test  (N={n_libero_total:,})",
                      color=[COLORS[k] for k in keys], edgecolor="black", linewidth=0.6)
    bars_c = ax_a.bar(x + w/2, n_calvin, w, label=f"CALVIN val  (N={n_calvin_total:,})",
                      color=[COLORS[k] for k in keys], edgecolor="black", linewidth=0.6,
                      hatch="//", alpha=0.85)
    ax_a.set_yscale("log")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([PANEL_TITLES[k] for k in keys], rotation=15, ha="right")
    ax_a.set_ylabel("distinct feature vectors  (log scale)")
    ax_a.set_title("(a) Codebook usage — distinct per-step feature vectors")
    ax_a.axhline(n_libero_total, color="0.6", lw=0.7, ls="--", zorder=0)
    ax_a.text(3.42, n_libero_total*1.05, f"N (LIBERO)={n_libero_total:,}", color="0.4",
              fontsize=7.5, ha="right", va="bottom")
    ax_a.axhline(n_calvin_total, color="0.4", lw=0.7, ls=":", zorder=0)
    ax_a.text(3.42, n_calvin_total*1.05, f"N (CALVIN)={n_calvin_total:,}", color="0.25",
              fontsize=7.5, ha="right", va="bottom")
    # Annotate exact counts on bars
    for rect, n in zip(bars_l, n_libero):
        ax_a.text(rect.get_x() + rect.get_width()/2, n*1.15, f"{n:,}",
                  ha="center", va="bottom", fontsize=7.0)
    for rect, n in zip(bars_c, n_calvin):
        ax_a.text(rect.get_x() + rect.get_width()/2, n*1.15, f"{n:,}",
                  ha="center", va="bottom", fontsize=7.0)
    ax_a.legend(frameon=False, loc="lower left", fontsize=7.5)
    ax_a.grid(True, axis="y", alpha=0.18, lw=0.5)
    ax_a.set_ylim(0.7, max(n_libero_total, n_calvin_total) * 6)

    # ---- (b) Sorted code-occupancy curves (post-VQ only) ----
    for src, runs, ls, lbl_suffix in [
        ("LIBERO", libero, "-",  ""),
        ("CALVIN", calvin, "--", " (CALVIN)"),
    ]:
        for k in ["rgb_post_vq", "depth_post_vq"]:
            counts = _code_counts(runs[k].X)
            share = counts / counts.sum()
            cumshare = np.cumsum(share)
            rank = np.arange(1, len(share) + 1)
            ax_b.plot(rank, cumshare, ls, color=COLORS[k], lw=1.6,
                      label=f"{PANEL_TITLES[k]} — {src}")
    ax_b.set_xscale("log")
    ax_b.set_xlabel("code rank (descending frequency, log scale)")
    ax_b.set_ylabel("cumulative sample share")
    ax_b.set_title("(b) Cumulative occupancy of post-VQ codes")
    ax_b.set_ylim(0, 1.02)
    ax_b.axhline(1.0, color="0.7", lw=0.5, zorder=0)
    ax_b.grid(True, alpha=0.25, lw=0.5)
    ax_b.legend(loc="lower right", frameon=False, fontsize=7.5)

    fig.suptitle("Quantization collapse — the LAQ depth post-VQ codebook is dominated by a tiny set of codes",
                 fontsize=10.5, y=1.01)
    fig.tight_layout()

    meta = {
        "libero": {k: int(n) for k, n in zip(keys, n_libero)},
        "calvin": {k: int(n) for k, n in zip(keys, n_calvin)},
        "n_libero_total": int(n_libero_total),
        "n_calvin_total": int(n_calvin_total),
    }
    paths = save_figure(fig, "figG_quant_collapse", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
