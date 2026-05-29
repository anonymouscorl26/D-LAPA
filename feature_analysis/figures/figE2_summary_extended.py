"""Figure E2 — extended summary across ALL experimental conditions (LIBERO-100 test).

Two panels:
  Left  (wide):  Magnitude-probe R²_lin and R²_MLP grouped bars for all 8 conditions.
  Right (narrow): Direction-probe cosine similarity (MLP) for conditions that have it.

Conditions (LIBERO-100 test split):
  VQ group   — A: RGB pre-VQ, B: RGB post-VQ, C: Depth pre-VQ, D: Depth post-VQ
  LLaMA group — A_orig pre-mlp, A_orig mlp-last, B_ft pre-mlp, B_ft mlp-last

All metrics read directly from pre-existing results.json files (no refitting).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import apply_style, save_figure, OUTPUTS


# ---------------------------------------------------------------------------
# Condition registry
# ---------------------------------------------------------------------------
CONDITIONS = [
    # (x_label,                 rel_path_from_outputs,                                   group)
    ("RGB\npre-VQ",      "priority_20260505_034329/A_rgb_prevq__libero100_test",           "vq"),
    ("RGB\npost-VQ",     "priority_20260505_034329/B_rgb_postvq__libero100_test",          "vq"),
    ("Depth\npre-VQ",    "priority_20260505_034329/C_depth_laq_prevq__libero100_test",     "vq"),
    ("Depth\npost-VQ",   "priority_20260505_034329/D_depth_laq_postvq__libero100_test",    "vq"),
    ("LLaMA\npre-mlp\n(orig)",  "final_20260504_151401/A_orig_premlp__libero100_test",    "llama"),
    ("LLaMA\nmlp-last\n(orig)", "A_orig_mlplast__libero100_test",                         "llama"),
    ("LLaMA\npre-mlp\n(ft)",    "final_20260504_151401/B_ft_premlp__libero100_test",      "llama"),
    ("LLaMA\nmlp-last\n(ft)",   "final_20260504_151401/B_ft_mlplast__libero100_test",     "llama"),
]

# Colors per group, per metric type
COLORS = {
    "vq":    {"lin": "#d95f02", "mlp": "#f5a851", "dir": "#e08540"},
    "llama": {"lin": "#1b9e77", "mlp": "#5dc8a4", "dir": "#2ab58a"},
}


def _load(rel_path: str) -> dict | None:
    p = OUTPUTS / rel_path / "results.json"
    if not p.exists():
        return None
    r = json.load(open(p))
    pb = r["probe_bundles"][0]
    dp = r.get("direction_probe", {})
    out = {
        "r2_lin": float(pb["linear"]["r2"]),
        "r2_mlp": float(pb["mlp"]["r2"]),
        "n_test":  int(pb["linear"]["n_test"]),
    }
    if dp and "mlp" in dp:
        out["dir_cos_mlp"]   = float(dp["mlp"]["cosine_sim_test"])
        out["dir_angle_mlp"] = float(dp["mlp"]["mean_angular_error_deg_test"])
    return out


def main():
    apply_style()

    # Load all available conditions
    data = []  # list of (label, group, metrics_dict)
    for label, path, group in CONDITIONS:
        d = _load(path)
        if d is None:
            print(f"[skip] {label.replace(chr(10),' ')} — results.json not found at {path}")
            continue
        data.append((label, group, d, path))

    if not data:
        raise RuntimeError("No conditions loaded — check output paths.")

    n = len(data)
    x = np.arange(n)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8),
                              gridspec_kw={"width_ratios": [1.65, 1.0]})

    # ── Left panel: magnitude R²_lin + R²_MLP ────────────────────────────
    ax = axes[0]
    w = 0.36

    r2_lin_vals = [d[2]["r2_lin"] for d in data]
    r2_mlp_vals = [d[2]["r2_mlp"] for d in data]
    colors_lin = [COLORS[d[1]]["lin"] for d in data]
    colors_mlp = [COLORS[d[1]]["mlp"] for d in data]

    # Shade background per group
    group_changes = [0] + [i for i in range(1, n) if data[i][1] != data[i-1][1]] + [n]
    for start, end in zip(group_changes[:-1], group_changes[1:]):
        grp = data[start][1]
        shade = "#fff0e8" if grp == "vq" else "#eaf8f3"
        ax.axvspan(start - 0.5, end - 0.5, alpha=0.45, color=shade, lw=0, zorder=0)

    bars_lin = ax.bar(x - w/2, r2_lin_vals, width=w, color=colors_lin,
                      edgecolor="white", linewidth=0.4, zorder=3)
    bars_mlp = ax.bar(x + w/2, r2_mlp_vals, width=w, color=colors_mlp,
                      edgecolor="white", linewidth=0.4, zorder=3)

    # Value annotations
    for b, v in zip(bars_lin, r2_lin_vals):
        if abs(v) > 0.015:
            ypos = max(v, 0) + 0.013
            ax.text(b.get_x() + b.get_width()/2, ypos,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color="0.2")
    for b, v in zip(bars_mlp, r2_mlp_vals):
        ypos = max(v, 0) + 0.013
        ax.text(b.get_x() + b.get_width()/2, ypos,
                f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color="0.2")

    ax.axhline(0.0, color="0.45", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([d[0] for d in data], fontsize=7.5, linespacing=1.1)
    ax.set_ylabel(r"probe $R^2$  (translation magnitude)", fontsize=9)
    ax.set_title("Magnitude probe — all conditions (LIBERO-100 test)", fontsize=10)
    ylo = min(-0.18, min(r2_lin_vals) - 0.05)
    yhi = max(r2_mlp_vals) + 0.14
    ax.set_ylim(ylo, yhi)
    ax.grid(True, axis="y", alpha=0.22, lw=0.5, zorder=1)

    # Group label annotations above plot
    for start, end in zip(group_changes[:-1], group_changes[1:]):
        mid = (start + end - 1) / 2
        grp = data[start][1]
        lbl = "VQ features" if grp == "vq" else "LLaMA hidden states"
        color = "#d95f02" if grp == "vq" else "#1b9e77"
        ax.text(mid, yhi - 0.01, lbl, ha="center", va="top", fontsize=8,
                color=color, fontweight="bold")

    # Legend
    legend_elems = [
        mpatches.Patch(fc=COLORS["vq"]["lin"],    ec="white", label="VQ — Linear $R^2$"),
        mpatches.Patch(fc=COLORS["vq"]["mlp"],    ec="white", label="VQ — MLP $R^2$"),
        mpatches.Patch(fc=COLORS["llama"]["lin"], ec="white", label="LLaMA — Linear $R^2$"),
        mpatches.Patch(fc=COLORS["llama"]["mlp"], ec="white", label="LLaMA — MLP $R^2$"),
    ]
    ax.legend(handles=legend_elems, loc="upper left", fontsize=7, frameon=False, ncol=2)

    # ── Right panel: direction cosine similarity (MLP) ───────────────────
    ax2 = axes[1]
    dir_data = [(d[0], d[1], d[2]) for d in data if "dir_cos_mlp" in d[2]]

    if dir_data:
        xd = np.arange(len(dir_data))
        cos_vals   = [d[2]["dir_cos_mlp"]   for d in dir_data]
        angle_vals = [d[2]["dir_angle_mlp"] for d in dir_data]
        colors_d   = [COLORS[d[1]]["dir"]   for d in dir_data]

        # Shade background per group
        dir_group_changes = [0] + [i for i in range(1, len(dir_data))
                                   if dir_data[i][1] != dir_data[i-1][1]] + [len(dir_data)]
        for start, end in zip(dir_group_changes[:-1], dir_group_changes[1:]):
            grp = dir_data[start][1]
            shade = "#fff0e8" if grp == "vq" else "#eaf8f3"
            ax2.axvspan(start - 0.5, end - 0.5, alpha=0.45, color=shade, lw=0, zorder=0)

        bars_d = ax2.bar(xd, cos_vals, color=colors_d,
                         edgecolor="white", linewidth=0.4, width=0.65, zorder=3)
        for b, v, a in zip(bars_d, cos_vals, angle_vals):
            ax2.text(b.get_x() + b.get_width()/2, v + 0.018,
                     f"{v:.2f}\n({a:.0f}°)", ha="center", va="bottom",
                     fontsize=6.5, color="0.2", linespacing=1.25)

        ax2.axhline(0.0, color="0.45", lw=0.7)
        ax2.set_xticks(xd)
        ax2.set_xticklabels([d[0] for d in dir_data], fontsize=7.5, linespacing=1.1)
        ax2.set_ylabel(r"direction cosine similarity (MLP)", fontsize=9)
        ax2.set_title("Direction probe (MLP)", fontsize=10)
        ax2.set_ylim(-0.05, 1.05)
        ax2.grid(True, axis="y", alpha=0.22, lw=0.5, zorder=1)

        # Baseline annotation (random direction = cos ≈ 0)
        ax2.axhline(0.0, color="0.45", lw=0.7, ls="--", label="chance (cos=0)")
    else:
        ax2.set_visible(False)

    fig.tight_layout(pad=1.5)

    meta = {
        "split": "libero100_test",
        "conditions": [
            {
                "label": lbl.replace("\n", " "),
                "group": grp,
                "rel_path": path,
                "r2_lin": d["r2_lin"],
                "r2_mlp": d["r2_mlp"],
                "n_test": d["n_test"],
                **{k: d[k] for k in ("dir_cos_mlp", "dir_angle_mlp") if k in d},
            }
            for lbl, grp, d, path in data
        ],
    }
    paths = save_figure(fig, "figE2_summary_extended_libero100_test", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
