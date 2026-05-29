"""Figure A2 — CALVIN task_D_D full validation manifold companion.

2D PCA of cached features for the four CALVIN conditions (full 99,022-frame
validation set, 49,510 per-step transitions), colored by per-step translation
magnitude.  Companion / extended figure to Fig A (LIBERO-100 test).

Panel order (matching Fig A layout):
  (I) RGB pre-VQ    (J) RGB post-VQ    (G) Depth pre-VQ    (H) Depth post-VQ
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import (
    CANONICAL_CALVIN_FULL,
    OUTPUTS,
    PANEL_TITLES,
    apply_style,
    colormap,
    get_pca2,
    load_run_or_none,
    save_figure,
    SEED,
)

# Panel order: match LIBERO A,B,C,D → I,J,G,H
PANEL_ORDER   = ["rgb_pre_vq", "rgb_post_vq", "depth_pre_vq", "depth_post_vq"]
PANEL_LETTERS = ["I",          "J",            "G",             "H"]


def _results_metrics(rel_path: str) -> dict:
    """Read canonical probe metrics from pre-existing results.json (fast, no refitting)."""
    p = OUTPUTS / rel_path / "results.json"
    if not p.exists():
        return {}
    r = json.load(open(p))
    pb = r["probe_bundles"][0]
    dp = r.get("direction_probe", {})
    out = {
        "r2_lin":  float(pb["linear"]["r2"]),
        "r2_mlp":  float(pb["mlp"]["r2"]),
        "mae_mlp": float(pb["mlp"]["mae"]),
        "n_test":  int(pb["linear"]["n_test"]),
    }
    if dp and "mlp" in dp:
        out["dir_cos_mlp"]   = float(dp["mlp"]["cosine_sim_test"])
        out["dir_angle_mlp"] = float(dp["mlp"]["mean_angular_error_deg_test"])
    return out


def main():
    apply_style()
    cmap = colormap()

    # Load features + magnitude for all four cells
    runs = {k: load_run_or_none(CANONICAL_CALVIN_FULL[k]) for k in PANEL_ORDER}

    runs = {k: v for k, v in runs.items() if v is not None}
    if not runs:
        print("[figA2_manifold_calvin] no runs available — skipping", flush=True)
        return
    # Consistent random subsample for visual clarity (5 K of ~49 K total)
    N_PLOT = 5000
    rng = np.random.default_rng(SEED)
    n_total = next(iter(runs.values())).X.shape[0]
    plot_idx = rng.choice(n_total, size=min(N_PLOT, n_total), replace=False)

    # Shared color-scale: 2nd–98th percentile of magnitude pooled across all panels
    y_all = np.concatenate([r.y_mag[np.isfinite(r.y_mag)] for r in runs.values()])
    vmin, vmax = np.percentile(y_all, [2, 98])

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.4), constrained_layout=False)

    meta = {
        "runs": {},
        "n_plotted": int(len(plot_idx)),
        "vmin": float(vmin),
        "vmax": float(vmax),
        "seed": SEED,
        "projection": "PCA-2",
        "color_target": "translation_mag_mm",
        "dataset": "CALVIN task_D_D validation (99,022 timesteps, 49,510 transitions)",
    }

    sc_last = None
    for ax, key, letter in zip(axes, PANEL_ORDER, PANEL_LETTERS):
        run = runs[key]
        pca = get_pca2(run, n_components=2)     # cached after first call
        coords = pca["coords"][plot_idx]
        c = run.y_mag[plot_idx]
        finite = np.isfinite(coords).all(axis=1) & np.isfinite(c)
        # Sort so large magnitudes draw on top
        order = np.argsort(c[finite])
        sc_last = ax.scatter(
            coords[finite][order, 0], coords[finite][order, 1],
            c=c[finite][order], cmap=cmap, vmin=vmin, vmax=vmax,
            s=6, alpha=0.55, linewidths=0, rasterized=True,
        )
        # Clip display range to robust percentiles of all visible (not just plotted) points
        # so post-VQ panels (discrete clusters) fill their bounding box properly.
        all_finite_coords = coords[np.isfinite(coords).all(axis=1)]
        if len(all_finite_coords) > 0:
            xl = np.percentile(all_finite_coords[:, 0], [0.5, 99.5])
            yl = np.percentile(all_finite_coords[:, 1], [0.5, 99.5])
            mx = max(0.06 * (xl[1] - xl[0]), 0.02)
            my = max(0.06 * (yl[1] - yl[0]), 0.02)
            ax.set_xlim(xl[0] - mx, xl[1] + mx)
            ax.set_ylim(yl[0] - my, yl[1] + my)
        evr = pca["evr"]

        # Probe metrics footer (read from results.json — no refitting needed)
        pm = _results_metrics(CANONICAL_CALVIN_FULL[key])
        title = f"({letter}) {PANEL_TITLES[key]}"
        ax.set_title(title, pad=4)
        ax.set_xlabel(f"PC1 ({100*evr[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({100*evr[1]:.1f}%)")
        ax.set_aspect("auto")
        ax.tick_params(length=2.5)
        if pm:
            footer = (f"$R^2_{{\\mathrm{{lin}}}}$={pm['r2_lin']:.2f}  "
                      f"$R^2_{{\\mathrm{{MLP}}}}$={pm['r2_mlp']:.2f}")
            if "dir_cos_mlp" in pm:
                footer += (f"  $\\cos_{{\\mathrm{{dir,MLP}}}}$={pm['dir_cos_mlp']:.2f} "
                           f"({pm['dir_angle_mlp']:.0f}°)")
            ax.text(0.02, -0.22, footer, transform=ax.transAxes,
                    fontsize=7.5, ha="left", va="top", color="0.25")
        meta["runs"][key] = {
            "rel_path": CANONICAL_CALVIN_FULL[key],
            "cell":  letter,
            "n_total": int(run.X.shape[0]),
            "feature_dim": int(run.X.shape[1]),
            "model": run.meta.get("model_type"),
            "embed_mode": run.meta.get("embed_mode"),
            "explained_variance_ratio": [float(v) for v in evr],
            "probe": pm,
        }

    fig.subplots_adjust(left=0.05, right=0.91, top=0.88, bottom=0.22, wspace=0.28)
    cax = fig.add_axes([0.925, 0.22, 0.012, 0.62])
    cbar = fig.colorbar(sc_last, cax=cax)
    cbar.set_label("translation magnitude (mm)")
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        "PCA(2) of latent features colored by per-step translation magnitude"
        " — CALVIN task_D_D validation (99 K frames)",
        fontsize=10.0, y=0.99,
    )

    paths = save_figure(fig, "figA2_manifold_pca_calvin_full", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
