"""Ridge-only figures for the libero3 grouped-split probe.

Produces (in outputs/figures/):
    figX1_pred_vs_gt_grouped.{png,pdf}        — hexbin scatter, all 6 reps
    figX2_error_vs_magnitude_grouped.{png,pdf}— per-bin MAE w/ bootstrap 95% CI
    figX3_summary_metrics_grouped.{png,pdf}   — R² and MAE bars
    figX4_manifold_tsne_grouped.{png,pdf}     — t-SNE manifold per representation

All plots use the NeurIPS-style helpers in ``figures/_lib.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "figures"))
from _lib import apply_style, save_figure  # noqa: E402

# ----------------------------------------------------------------------------
# 11 modes — in table order (left col: LAQ-based, right col: model-based)
MODE_ORDER = [
    "laq_openx_features",       # Pre VQ LAPA LAQ (Openx)  1024d
    "laq_openx_post_vq",        # Post VQ LAPA LAQ (Openx)    4d
    "z_depth_feature",          # Pre VQ Depth Model (ssv2)
    "z_depth_indices",          # Post VQ Depth Model (ssv2)
    "lapa_rgb_post_vq_concat",  # Pretrained LAPA Output
    "lapa_rgb_pre_vq",          # Pretrained LAPA Features 64d
    "pretrained_lapa_last_mlp", # Pretrained LAPA Features 4096d
    "feature_model2",           # Model 2 Output Features
    "feature_model4",           # Model 4 Output Features
    "combo_zrgb_model2",        # Model 2 + LAPA Features
    "combo_zrgb_model4",        # Model 4 + LAPA Features
]

# 4 modes shown in figX1 (pred-vs-gt hexbin)
PRED_VS_GT_MODES = [
    "lapa_rgb_post_vq_concat",  # Pretrained LAPA Output  (rgb post-vq)
    "lapa_rgb_pre_vq",          # Pretrained LAPA Features (rgb pre-vq)
    "pretrained_lapa_last_mlp", # Pretrained LAPA Features (4096d)
    "combo_zrgb_model2",        # Model 2 + LAPA Features
]

LABELS = {
    "laq_openx_features":        "Pre VQ LAPA LAQ\n(Openx, 1024d)",
    "laq_openx_post_vq":         "Post VQ LAPA LAQ\n(Openx, 4d)",
    "z_depth_feature":           "Pre VQ Depth Model\n(ssv2)",
    "z_depth_indices":           "Post VQ Depth Model\n(ssv2)",
    "lapa_rgb_post_vq_concat":   "Pretrained LAPA\nOutput",
    "lapa_rgb_pre_vq":           "Pretrained LAPA\nFeatures (64d)",
    "pretrained_lapa_last_mlp":  "Pretrained LAPA\nFeatures (4096d)",
    "feature_model2":            "Model 2 Output\nFeatures",
    "feature_model4":            "Model 4 Output\nFeatures",
    "combo_zrgb_model2":         "Model 2 + LAPA\nFeatures",
    "combo_zrgb_model4":         "Model 4 + LAPA\nFeatures",
}
LABELS_FLAT = {k: v.replace("\n", " ") for k, v in LABELS.items()}

COLORS = {
    "laq_openx_features":        "#d62728",
    "laq_openx_post_vq":         "#f28e8e",
    "z_depth_feature":           "#7570b3",
    "z_depth_indices":           "#386cb0",
    "lapa_rgb_post_vq_concat":   "#1b9e77",
    "lapa_rgb_pre_vq":           "#8da0cb",
    "pretrained_lapa_last_mlp":  "#fc8d62",
    "feature_model2":            "#e78ac3",
    "feature_model4":            "#a6761d",
    "combo_zrgb_model2":         "#2c3e50",
    "combo_zrgb_model4":         "#1a242f",
}


# ----------------------------------------------------------------------------
@dataclass
class Run:
    path: Path
    summary: dict
    preds: dict
    y_test: np.ndarray
    test_indices: np.ndarray


def _latest_run_dir() -> Path:
    cand = sorted((REPO / "outputs").glob("libero3_grouped_probe_*"))
    with_preds = [c for c in cand if (c / "predictions.npz").exists()]
    if not with_preds:
        raise FileNotFoundError("no probe runs with predictions.npz")
    return with_preds[-1]


def _load_run(path: Path) -> Run:
    payload = json.loads((path / "results.json").read_text())
    npz = np.load(path / "predictions.npz", allow_pickle=False)
    preds: dict[str, dict] = {}
    for k in npz.files:
        if "__" in k:
            mode, probe = k.split("__")
            if probe == "ridge":
                preds.setdefault(mode, {})[probe] = npz[k]
    return Run(path=path, summary=payload, preds=preds,
               y_test=npz["y_test"], test_indices=npz["test_indices"])


# ----------------------------------------------------------------------------
def fig_pred_vs_gt(run: Run) -> None:
    apply_style()
    modes = [m for m in PRED_VS_GT_MODES if m in run.preds]
    n = len(modes)
    fig, axes = plt.subplots(1, n, figsize=(2.05 * n, 2.95),
                             sharex=True, sharey=True, constrained_layout=False)
    if n == 1:
        axes = [axes]

    yt = run.y_test
    lo = max(0.0, float(np.percentile(yt, 0.5)))
    hi = float(np.percentile(yt, 99.5))
    summary = run.summary["summary"]

    last_hb = None
    for ax, mode in zip(axes, modes):
        yp = run.preds[mode]["ridge"]
        last_hb = ax.hexbin(yt, yp, gridsize=44, cmap="magma", mincnt=1,
                            extent=(lo, hi, lo, hi), bins="log", linewidths=0)
        ax.plot([lo, hi], [lo, hi], color="white", lw=0.9, ls="--", alpha=0.9)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(length=2.5)
        r2  = summary[mode]["ridge"]["r2_test_mean"]
        mae = summary[mode]["ridge"]["mae_test_mean"]
        ax.text(0.05, 0.95, f"$R^2$={r2:.3f}\nMAE={mae:.3f}",
                transform=ax.transAxes, va="top", ha="left",
                fontsize=8, color="white",
                bbox=dict(facecolor="0.12", edgecolor="none", alpha=0.78, pad=2.5))
        ax.set_title(LABELS[mode], fontsize=7.6)
        ax.set_xlabel("ground-truth $|\\Delta t|$")
    axes[0].set_ylabel("Ridge predicted $|\\Delta t|$")

    fig.subplots_adjust(left=0.045, right=0.945, top=0.83, bottom=0.20, wspace=0.10)
    cax = fig.add_axes([0.955, 0.22, 0.008, 0.56])
    cb = fig.colorbar(last_hb, cax=cax)
    cb.set_label("samples per hex (log)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle(f"Predicted vs ground-truth translation magnitude — Ridge probe (libero3 grouped split, $n_{{\\mathrm{{test}}}}$={len(yt):,})",
                 fontsize=10.5, y=0.99)

    meta = {"run_dir": str(run.path.name), "modes": modes,
            "n_test": int(len(yt)), "probe": "ridge"}
    paths = save_figure(fig, "figX1_pred_vs_gt_grouped", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


# ----------------------------------------------------------------------------
def _bin_mae_with_ci(yt, yp, edges, n_boot=300, seed=42):
    rng = np.random.default_rng(seed)
    centers = 0.5 * (edges[:-1] + edges[1:])
    K = len(centers)
    mae = np.full(K, np.nan); lo = np.full(K, np.nan); hi = np.full(K, np.nan)
    counts = np.zeros(K, dtype=int)
    for i in range(K):
        m = (yt >= edges[i]) & (yt < edges[i + 1])
        n = int(m.sum()); counts[i] = n
        if n < 5:
            continue
        err = np.abs(yp[m] - yt[m])
        mae[i] = float(err.mean())
        boot = err[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
        lo[i] = float(np.percentile(boot, 2.5))
        hi[i] = float(np.percentile(boot, 97.5))
    return centers, mae, lo, hi, counts


def fig_error_vs_magnitude(run: Run, n_bins: int = 10) -> None:
    apply_style()
    yt = run.y_test
    edges = np.quantile(yt, np.linspace(0, 1, n_bins + 1))
    edges[0] = max(0.0, edges[0] - 1e-9)

    modes = [m for m in MODE_ORDER if m in run.preds]

    fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.6))
    for mode in modes:
        yp = run.preds[mode]["ridge"]
        c, mae, lo, hi, _ = _bin_mae_with_ci(yt, yp, edges)
        m = ~np.isnan(mae)
        ax.fill_between(c[m], lo[m], hi[m], color=COLORS[mode], alpha=0.16, linewidth=0)
        ax.plot(c[m], mae[m], "-o", lw=1.5, ms=4.0,
                color=COLORS[mode], label=LABELS_FLAT[mode])

    yp_mean = np.full_like(yt, yt.mean())
    c, mae_b, _, _, _ = _bin_mae_with_ci(yt, yp_mean, edges, n_boot=50)
    ax.plot(c, mae_b, ":", color="0.5", lw=1.3, label="predict-mean baseline")

    ax.set_xlabel("ground-truth $|\\Delta t|$  (decile bin centre)")
    ax.set_ylabel("mean absolute error  (bootstrap 95% CI)")
    ax.set_title("Per-bin Ridge probe error vs ground-truth magnitude — libero3 grouped split")
    ax.grid(alpha=0.25, lw=0.5)
    # Legend OUTSIDE plot to avoid overlap with curves
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5),
              frameon=False, fontsize=7.6, ncol=1, borderaxespad=0.0)
    fig.subplots_adjust(left=0.07, right=0.66, top=0.90, bottom=0.12)

    meta = {"run_dir": str(run.path.name), "n_bins": n_bins,
            "edges": [float(e) for e in edges], "probe": "ridge"}
    paths = save_figure(fig, "figX2_error_vs_magnitude_grouped", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


# ----------------------------------------------------------------------------
def fig_summary_metrics(run: Run) -> None:
    apply_style()
    modes = [m for m in MODE_ORDER if m in run.preds]
    summary = run.summary["summary"]

    r2  = np.array([summary[m]["ridge"]["r2_test_mean"]  for m in modes])
    mae = np.array([summary[m]["ridge"]["mae_test_mean"] for m in modes])
    bl_mae = summary["<baseline_mean>"]["mae_test_mean"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.9))
    x = np.arange(len(modes))
    cols = [COLORS[m] for m in modes]
    xtick_labels = [LABELS[m] for m in modes]

    ax = axes[0]
    ax.bar(x, r2, color=cols, edgecolor="black", lw=0.6, width=0.66)
    ax.axhline(0, color="0.4", lw=0.6)
    for xi, v in zip(x, r2):
        ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels, fontsize=7.0, rotation=22, ha="right")
    ax.set_ylabel("$R^2$ on held-out videos")
    ax.set_title("(a)  Held-out $R^2$ — higher is better")
    ax.set_ylim(min(0, r2.min()) - 0.02, max(0.6, r2.max() + 0.06))
    ax.grid(axis="y", alpha=0.25, lw=0.5)

    ax = axes[1]
    ax.bar(x, mae, color=cols, edgecolor="black", lw=0.6, width=0.66)
    ax.axhline(bl_mae, color="0.3", ls="--", lw=0.9,
               label=f"predict-mean baseline ({bl_mae:.3f})")
    for xi, v in zip(x, mae):
        ax.text(xi, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels, fontsize=7.0, rotation=22, ha="right")
    ax.set_ylabel("test MAE  (normalized $|\\Delta t|$)")
    ax.set_title("(b)  Held-out MAE — lower is better")
    ax.set_ylim(0, max(bl_mae, mae.max()) * 1.10)
    ax.legend(frameon=False, loc="lower left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25, lw=0.5)

    fig.suptitle(
        f"Representation comparison — Ridge probe, libero3 grouped split  "
        f"($n_{{\\mathrm{{train}}}}$=243,005, $n_{{\\mathrm{{test}}}}$={len(run.y_test):,}, "
        f"325 held-out videos, seed=42)",
        fontsize=10.5, y=0.99,
    )
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.32, wspace=0.18)

    meta = {"run_dir": str(run.path.name),
            "r2_ridge":  {m: float(v) for m, v in zip(modes, r2)},
            "mae_ridge": {m: float(v) for m, v in zip(modes, mae)},
            "baseline_mae": float(bl_mae)}
    paths = save_figure(fig, "figX3_summary_metrics_grouped", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


# ----------------------------------------------------------------------------
def fig_manifold(run: Run, subsample: int = 5000, perplexity: float = 30.0,
                 seed: int = 42) -> None:
    apply_style()
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    import torch

    test_idx = run.test_indices
    yt = run.y_test
    rng = np.random.default_rng(seed)
    if subsample < len(test_idx):
        sel = rng.choice(len(test_idx), size=subsample, replace=False)
    else:
        sel = np.arange(len(test_idx))

    sys.path.insert(0, str(REPO / "src"))
    from lapa_geom.utils.paths import load_paths  # noqa: PLC0415
    _paths = load_paths()
    libero3_dir = Path(_paths["datasets"]["libero3_features"])
    _out_root = Path(_paths["outputs"]["root"])
    rgb_cache   = _out_root / "_lapa_rgb_cache__libero3__n304504.npz"
    pre_cache   = _out_root / "_pretrained_lapa_cache__libero3__n304504.npz"
    codebook    = np.load(_out_root / "_vqgan_codebook_embeddings.npy")

    print("[manifold] reloading feature matrices ...", flush=True)
    parts_m4 = []
    for p in sorted(libero3_dir.glob("*.pt")):
        d = torch.load(p, map_location="cpu", weights_only=False)
        parts_m4.append(d["feature_model4"].numpy())
    feat_model4 = np.concatenate(parts_m4)

    rgb = np.load(rgb_cache)
    feat_pre = rgb["pre_vq"]
    codes_4 = rgb["codes_4"].astype(np.int64)
    feat_post = codebook[codes_4].mean(axis=1).astype(np.float32)

    pre = np.load(pre_cache, allow_pickle=True)
    feat_pretrained = pre["last_mlp"].astype(np.float32, copy=False)

    feats = {
        "lapa_rgb_pre_vq":          feat_pre,
        "lapa_rgb_post_vq_emb":     feat_post,
        "feature_model4":           feat_model4,
        "pretrained_lapa_last_mlp": feat_pretrained,
    }
    panel_modes = ["lapa_rgb_pre_vq", "lapa_rgb_post_vq_emb",
                   "feature_model4", "pretrained_lapa_last_mlp"]
    panel_letters = ["a", "b", "c", "d"]

    yt_sel = yt[sel]
    sub_idx = test_idx[sel]
    vmin, vmax = np.percentile(yt_sel, [2, 98])

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.4))
    sc_last = None
    for ax, mode, letter in zip(axes, panel_modes, panel_letters):
        X = feats[mode][sub_idx]
        Xs = StandardScaler().fit_transform(X.astype(np.float32))
        print(f"[manifold] t-SNE on {mode} (n={Xs.shape[0]}, d={Xs.shape[1]}) ...", flush=True)
        coords = TSNE(n_components=2, perplexity=perplexity, init="pca",
                      learning_rate="auto", random_state=seed,
                      max_iter=750).fit_transform(Xs)
        order = np.argsort(yt_sel)
        sc_last = ax.scatter(coords[order, 0], coords[order, 1],
                             c=yt_sel[order], cmap="viridis",
                             vmin=vmin, vmax=vmax,
                             s=5, alpha=0.65, linewidths=0, rasterized=True)
        ax.set_title(f"({letter})  {LABELS[mode]}", fontsize=9.0)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.subplots_adjust(left=0.02, right=0.92, top=0.86, bottom=0.10, wspace=0.10)
    cax = fig.add_axes([0.935, 0.18, 0.010, 0.66])
    cb = fig.colorbar(sc_last, cax=cax)
    cb.set_label("ground-truth $|\\Delta t|$", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)
    fig.suptitle(f"t-SNE manifold of held-out test samples colored by translation magnitude  ($n$={len(yt_sel):,})",
                 fontsize=10.5, y=0.99)

    meta = {"run_dir": str(run.path.name),
            "subsample": int(len(yt_sel)),
            "perplexity": perplexity, "modes": panel_modes}
    paths = save_figure(fig, "figX4_manifold_tsne_grouped", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--skip-manifold", action="store_true")
    ap.add_argument("--manifold-subsample", type=int, default=5000)
    args = ap.parse_args()

    run_dir = args.run_dir or _latest_run_dir()
    print(f"[figures] using run = {run_dir}", flush=True)
    run = _load_run(run_dir)

    fig_pred_vs_gt(run)
    fig_error_vs_magnitude(run)
    fig_summary_metrics(run)
    if not args.skip_manifold:
        fig_manifold(run, subsample=args.manifold_subsample)


if __name__ == "__main__":
    main()
