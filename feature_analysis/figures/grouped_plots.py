"""Comprehensive figure generation for the grouped LIBERO probe analysis.

Reuses the polished visual recipes from existing figure scripts
(figA_manifold, figA_manifold_tsne, figB_pred_vs_gt_v2, figC_error_vs_magnitude,
figE_summary_metrics) but adapted to consume the new grouped-run outputs:

  outputs/<run_id>/summary.csv        (per-mode metrics)
  outputs/<run_id>/predictions.npz    (cached ridge/MLP test predictions + test_indices)
  outputs/<run_id>/results.json       (run config / HPs)

Produces (in outputs/figures/grouped_<run_id>/):

  fig1_summary_metrics.{png,pdf}        — R²/MAE bar + horizontal ranked dotplot
  fig2_pred_vs_gt_ridge.{png,pdf}       — hexbin scatter, ±MAE band, ridge
  fig2_pred_vs_gt_mlp.{png,pdf}         — same, MLP probe
  fig2_pred_vs_gt_combined.{png,pdf}    — 2 rows × N cols (ridge / MLP)
  fig3_error_vs_magnitude.{png,pdf}     — per-bin MAE w/ bootstrap 95% CI, ridge & MLP
  fig4_residuals.{png,pdf}              — residual histograms + signed bias vs |t|
  fig5_manifold_pca.{png,pdf}           — 2-D PCA per representation, coloured by |Δt|
  fig5_manifold_tsne.{png,pdf}          — t-SNE per representation, coloured by |Δt|
  results_table.csv                     — clean metrics table

Usage:
  python figures/grouped_plots.py outputs/libero3_grouped_probe_20260507_093237
  python figures/grouped_plots.py outputs/libero3_grouped_probe_20260507_093237 --no-tsne
  python figures/grouped_plots.py outputs/libero3_grouped_probe_20260507_093237 --no-manifold
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.dpi": 220,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Single source of truth for representation display.  Note feature_model2 =
# finetuned LAPA post-MLP, feature_model4 = finetuned LAPA pre-MLP (see
# probe_libero3_grouped.py header).
REPR_ORDER = [
    ("pretrained_lapa_last_mlp", "Pretrained LAPA  z_rgb (4096)",            "#d62728"),
    ("feature_model2",           "Finetuned LAPA post-MLP  (model2, 1024)", "#1f77b4"),
    ("feature_model4",           "Finetuned LAPA pre-MLP   (model4, 1024)", "#2ca02c"),
    ("lapa_rgb_pre_vq",          "LAPA RGB pre-VQ  (z_e mean, 64)",         "#9467bd"),
    ("lapa_rgb_post_vq_concat",  "LAPA RGB post-VQ  (concat 4×64=256)",     "#ff7f0e"),
    ("lapa_rgb_post_vq_emb",     "LAPA RGB post-VQ  (emb mean, 64)",        "#8c564b"),
]
REPR_LABEL = {k: lbl for k, lbl, _ in REPR_ORDER}
REPR_COLOR = {k: c for k, _, c in REPR_ORDER}
PROBES = ["ridge", "mlp"]


def _save(fig: plt.Figure, out_dir: Path, name: str, meta: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    if meta is not None:
        (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"[saved] {out_dir / name}.png")


def _bootstrap_mae(err: np.ndarray, n_boot: int = 200, rng=None):
    rng = rng if rng is not None else np.random.default_rng(0)
    n = len(err)
    if n < 5:
        return float("nan"), float("nan"), float("nan")
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        boot[b] = err[rng.integers(0, n, n)].mean()
    return float(err.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


# ===========================================================================
# Figure 1 — summary metrics
# ===========================================================================
def fig_summary(df: pd.DataFrame, baseline_r2: float, out_dir: Path) -> None:
    reprs = [k for k, *_ in REPR_ORDER if k in df["feature_mode"].unique()]
    n = len(reprs); width = 0.38; x = np.arange(n)
    r2  = {p: [df[(df.feature_mode == r) & (df.model_type == p)]["r2_test"].iloc[0]  for r in reprs] for p in PROBES}
    mae = {p: [df[(df.feature_mode == r) & (df.model_type == p)]["mae_test"].iloc[0] for r in reprs] for p in PROBES}

    fig = plt.figure(figsize=(14.2, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.55, wspace=0.22)
    ax_r2  = fig.add_subplot(gs[0, 0])
    ax_mae = fig.add_subplot(gs[0, 1])
    ax_rank = fig.add_subplot(gs[1, :])

    ax_r2.bar(x - width/2, r2["ridge"], width, label="Ridge (PyTorch GCV)",
              color="#4c72b0", edgecolor="black", linewidth=0.5)
    ax_r2.bar(x + width/2, r2["mlp"],   width, label="MLP (PyTorch)",
              color="#dd8452", edgecolor="black", linewidth=0.5)
    ax_r2.axhline(0, color="gray", lw=0.7)
    ax_r2.axhline(baseline_r2, color="red", lw=0.9, ls="--",
                  label=f"shuffled control  R²≈{baseline_r2:.3f}")
    for i, p in enumerate(PROBES):
        for xi, yi in zip(x + (i - 0.5) * width, r2[p]):
            ax_r2.text(xi, yi + 0.012 if yi >= 0 else yi - 0.025, f"{yi:.3f}",
                       ha="center", va="bottom" if yi >= 0 else "top", fontsize=7.5)
    ax_r2.set_xticks(x)
    ax_r2.set_xticklabels([REPR_LABEL[r] for r in reprs], rotation=22, ha="right", fontsize=7.5)
    ax_r2.set_ylabel("Test R²")
    ax_r2.set_title("(a)  Geometric correlation — Test R²")
    ax_r2.legend(loc="upper right", fontsize=7.5)
    ax_r2.grid(axis="y", ls=":", alpha=0.4)

    ax_mae.bar(x - width/2, mae["ridge"], width, color="#4c72b0",
               edgecolor="black", linewidth=0.5, label="Ridge")
    ax_mae.bar(x + width/2, mae["mlp"],   width, color="#dd8452",
               edgecolor="black", linewidth=0.5, label="MLP")
    for i, p in enumerate(PROBES):
        for xi, yi in zip(x + (i - 0.5) * width, mae[p]):
            ax_mae.text(xi, yi + 0.003, f"{yi:.3f}",
                        ha="center", va="bottom", fontsize=7.5)
    ax_mae.set_xticks(x)
    ax_mae.set_xticklabels([REPR_LABEL[r] for r in reprs], rotation=22, ha="right", fontsize=7.5)
    ax_mae.set_ylabel("Test MAE  (normalised |Δt|)")
    ax_mae.set_title("(b)  Test MAE — lower is better")
    ax_mae.legend(loc="upper right", fontsize=7.5)
    ax_mae.grid(axis="y", ls=":", alpha=0.4)

    rank_keys = sorted(reprs, key=lambda r: r2["mlp"][reprs.index(r)])
    yp = np.arange(len(rank_keys))
    for yi, k in enumerate(rank_keys):
        i = reprs.index(k)
        ax_rank.plot([r2["ridge"][i], r2["mlp"][i]], [yi, yi],
                     color=REPR_COLOR[k], lw=2.0, alpha=0.85, zorder=1)
        ax_rank.scatter(r2["ridge"][i], yi, s=70, marker="o", color="#4c72b0",
                        edgecolor="black", linewidth=0.6, zorder=3,
                        label="Ridge" if yi == 0 else None)
        ax_rank.scatter(r2["mlp"][i],   yi, s=80, marker="D", color="#dd8452",
                        edgecolor="black", linewidth=0.6, zorder=3,
                        label="MLP" if yi == 0 else None)
        ax_rank.text(max(r2["ridge"][i], r2["mlp"][i]) + 0.012, yi,
                     f"  Δ={r2['mlp'][i] - r2['ridge'][i]:+.3f}",
                     fontsize=7.5, va="center", color="0.25")
    ax_rank.axvline(0, color="gray", lw=0.7)
    ax_rank.axvline(baseline_r2, color="red", lw=0.9, ls="--", alpha=0.7)
    ax_rank.set_yticks(yp)
    ax_rank.set_yticklabels([REPR_LABEL[k] for k in rank_keys], fontsize=8.5)
    ax_rank.set_xlabel("Test R²  (Ridge ●  →  MLP ◆)")
    ax_rank.set_title("(c)  Ranked comparison — gain from non-linear MLP probe over linear Ridge")
    ax_rank.set_xlim(min(0, min(r2["ridge"]) - 0.05), max(r2["mlp"]) + 0.10)
    ax_rank.grid(axis="x", ls=":", alpha=0.4)
    ax_rank.legend(loc="lower right", fontsize=8)

    fig.suptitle("LIBERO grouped probe — geometric correlation across representations\n"
                 f"(grouped-by-video split, 1300 train / 325 test videos, n_test={int(df.iloc[0].n_test):,})",
                 fontsize=11, y=0.995)
    meta = {"reprs": reprs, "baseline_r2": float(baseline_r2),
            "ridge_r2":  {r: float(r2["ridge"][i])  for i, r in enumerate(reprs)},
            "mlp_r2":    {r: float(r2["mlp"][i])    for i, r in enumerate(reprs)},
            "ridge_mae": {r: float(mae["ridge"][i]) for i, r in enumerate(reprs)},
            "mlp_mae":   {r: float(mae["mlp"][i])   for i, r in enumerate(reprs)}}
    _save(fig, out_dir, "fig1_summary_metrics", meta=meta)


# ===========================================================================
# Figure 2 — pred vs gt
# ===========================================================================
def _pred_vs_gt_panel(ax, yt, yp, lo, hi, mae):
    hb = ax.hexbin(yt, yp, gridsize=44, cmap="magma", mincnt=1,
                   extent=(lo, hi, lo, hi), bins="log", linewidths=0)
    xs = np.linspace(lo, hi, 50)
    ax.fill_between(xs, xs - mae, xs + mae, color="white", alpha=0.18, zorder=2)
    ax.plot([lo, hi], [lo, hi], color="white", lw=1.0, ls="--", alpha=0.95, zorder=4)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    return hb


def fig_pred_vs_gt(preds, df, out_dir):
    y = preds["y_test"]
    reprs = [k for k, *_ in REPR_ORDER if f"{k}__mlp" in preds.files]
    lo, hi = 0.0, float(np.percentile(y, 99.5)) * 1.05

    for probe in PROBES:
        ncols = len(reprs)
        fig, axes = plt.subplots(1, ncols, figsize=(2.8 * ncols + 0.8, 3.2),
                                 sharex=True, sharey=True)
        last_hb = None
        for ax, r in zip(axes, reprs):
            yhat = preds[f"{r}__{probe}"]
            mae = float(df[(df.feature_mode == r) & (df.model_type == probe)]["mae_test"].iloc[0])
            r2  = float(df[(df.feature_mode == r) & (df.model_type == probe)]["r2_test"].iloc[0])
            last_hb = _pred_vs_gt_panel(ax, y, yhat, lo, hi, mae)
            ax.set_title(REPR_LABEL[r].split("  ")[0], fontsize=9)
            ax.text(0.04, 0.96,
                    f"$R^2$={r2:.3f}\nMAE={mae:.3f}\n$N$={len(y):,}",
                    transform=ax.transAxes, va="top", ha="left",
                    fontsize=7.5, color="white",
                    bbox=dict(facecolor="0.10", edgecolor="none", alpha=0.78, pad=2.5))
            ax.set_xlabel("true |Δt|")
        axes[0].set_ylabel("predicted |Δt|")
        cb = fig.colorbar(last_hb, ax=axes, fraction=0.025, pad=0.02)
        cb.set_label("count (log)", fontsize=8)
        fig.suptitle(f"Predicted vs ground-truth translation magnitude  —  {probe.upper()} probe",
                     fontsize=10.5, y=1.04)
        _save(fig, out_dir, f"fig2_pred_vs_gt_{probe}")

    # Combined 2 × N
    nrows, ncols = 2, len(reprs)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.8 * ncols + 0.8, 5.8),
                             sharex=True, sharey=True)
    last_hb = None
    for ri, probe in enumerate(PROBES):
        for ci, r in enumerate(reprs):
            ax = axes[ri, ci]
            yhat = preds[f"{r}__{probe}"]
            mae = float(df[(df.feature_mode == r) & (df.model_type == probe)]["mae_test"].iloc[0])
            r2  = float(df[(df.feature_mode == r) & (df.model_type == probe)]["r2_test"].iloc[0])
            last_hb = _pred_vs_gt_panel(ax, y, yhat, lo, hi, mae)
            if ri == 0:
                ax.set_title(REPR_LABEL[r].split("  ")[0], fontsize=9)
            if ri == nrows - 1:
                ax.set_xlabel("true |Δt|")
            if ci == 0:
                ax.set_ylabel(f"{probe.upper()}\npredicted |Δt|")
            ax.text(0.04, 0.96,
                    f"$R^2$={r2:.3f}\nMAE={mae:.3f}",
                    transform=ax.transAxes, va="top", ha="left",
                    fontsize=7.5, color="white",
                    bbox=dict(facecolor="0.10", edgecolor="none", alpha=0.78, pad=2.5))
    cb = fig.colorbar(last_hb, ax=axes, fraction=0.020, pad=0.02)
    cb.set_label("count (log)", fontsize=8)
    fig.suptitle("Predicted vs ground-truth |Δt|  —  Ridge (top) and MLP (bottom)",
                 fontsize=11, y=1.01)
    _save(fig, out_dir, "fig2_pred_vs_gt_combined")


# ===========================================================================
# Figure 3 — per-bin MAE with bootstrap 95% CI
# ===========================================================================
def fig_error_vs_magnitude(preds, out_dir):
    y = preds["y_test"]
    reprs = [k for k, *_ in REPR_ORDER if f"{k}__mlp" in preds.files]
    rng = np.random.default_rng(42)

    edges = np.quantile(y, np.linspace(0, 1, 11))
    edges[0] = 0.0
    centers = 0.5 * (edges[:-1] + edges[1:])
    counts = [int(((y >= edges[i]) & (y < edges[i + 1])).sum()) for i in range(len(centers))]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    ymax_global = 0.0
    for ax, probe in zip(axes, PROBES):
        for r in reprs:
            yhat = preds[f"{r}__{probe}"]
            err = np.abs(yhat - y)
            mae_b, lo_b, hi_b = [], [], []
            for i in range(len(centers)):
                mask = (y >= edges[i]) & (y < edges[i + 1])
                m, lo95, hi95 = _bootstrap_mae(err[mask], n_boot=200, rng=rng)
                mae_b.append(m); lo_b.append(lo95); hi_b.append(hi95)
            mae_b = np.asarray(mae_b); lo_b = np.asarray(lo_b); hi_b = np.asarray(hi_b)
            ymax_global = max(ymax_global, float(np.nanmax(hi_b)))
            ax.fill_between(centers, lo_b, hi_b, color=REPR_COLOR[r], alpha=0.15, linewidth=0)
            ax.plot(centers, mae_b, "-o", lw=1.6, ms=4.5,
                    color=REPR_COLOR[r], label=REPR_LABEL[r])
        c_pred = float(y.mean())
        bin_means = np.array([y[(y >= edges[i]) & (y < edges[i + 1])].mean() for i in range(len(centers))])
        ax.plot(centers, np.abs(bin_means - c_pred), ":k", lw=1.3, alpha=0.7,
                label="constant-predict-mean")
        ax.set_xlabel("true |Δt|  (decile bin centre)")
        if probe == "ridge":
            ax.set_ylabel("MAE within bin  (95% CI shaded)")
            ax.legend(loc="upper left", fontsize=7.5, framealpha=0.95)
        ax.set_title(f"{probe.upper()} probe")
        ax.grid(ls=":", alpha=0.4)
    # Annotate bin counts on the lower axis only.
    for ax in axes:
        for ci, cnt in enumerate(counts):
            ax.text(centers[ci], -ymax_global * 0.04, f"n={cnt}",
                    fontsize=6.5, ha="center", color="0.4", rotation=90, va="top")
        ax.set_ylim(top=ymax_global * 1.05)

    fig.suptitle(f"Per-bin MAE vs true |Δt|  —  bootstrap 95% CI  (n_test={len(y):,}, decile bins)",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    _save(fig, out_dir, "fig3_error_vs_magnitude")


# ===========================================================================
# Figure 4 — residuals
# ===========================================================================
def fig_residuals(preds, out_dir):
    y = preds["y_test"]
    reprs = [k for k, *_ in REPR_ORDER if f"{k}__mlp" in preds.files]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    ax = axes[0]
    rng = (-0.6, 0.6)
    for r in reprs:
        resid = preds[f"{r}__mlp"] - y
        ax.hist(resid, bins=80, range=rng, histtype="step", lw=1.6,
                color=REPR_COLOR[r],
                label=f"{REPR_LABEL[r].split('  ')[0]}  σ={resid.std():.3f}")
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("residual  (ŷ − y)")
    ax.set_ylabel("count")
    ax.set_title("(a)  Residual distribution — MLP probe")
    ax.legend(loc="upper right", fontsize=7.0)

    ax = axes[1]
    edges = np.quantile(y, np.linspace(0, 1, 21))
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_idx = np.clip(np.digitize(y, edges[1:-1]), 0, len(centers) - 1)
    for r in reprs:
        yhat = preds[f"{r}__mlp"]
        resid = yhat - y
        m = np.array([resid[bin_idx == b].mean() for b in range(len(centers))])
        ax.plot(centers, m, "-o", lw=1.4, ms=3.5,
                color=REPR_COLOR[r], label=REPR_LABEL[r].split("  ")[0])
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("true |Δt|  (vigesimile bin centre)")
    ax.set_ylabel("mean signed residual")
    ax.set_title("(b)  Bias vs magnitude — negative = under-prediction")
    ax.grid(ls=":", alpha=0.4)
    ax.legend(loc="lower left", fontsize=7.0)

    fig.suptitle("Residual diagnostics — MLP probe", fontsize=11, y=1.01)
    fig.tight_layout()
    _save(fig, out_dir, "fig4_residuals")


# ===========================================================================
# Manifolds — load test-set features once
# ===========================================================================
def _load_test_features(run_dir, preds):
    sys.path.insert(0, str(run_dir.parent.parent / "figures"))
    import probe_libero3_grouped as P  # type: ignore

    repo_root = Path(P.__file__).resolve().parent.parent
    data_dir = P.DATA_DIR if P.DATA_DIR.exists() and any(P.DATA_DIR.glob("*.pt")) else P._DATA_DIR_FALLBACK
    print(f"[manifold] loading shards from {data_dir} ...")
    shards = P.load_shards(data_dir)

    feats = {
        "feature_model2": P.get_features(shards, "feature_model2"),
        "feature_model4": P.get_features(shards, "feature_model4"),
    }
    cache_path = repo_root / "outputs" / f"_lapa_rgb_cache__{data_dir.name}__n{shards.n}.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        feats["lapa_rgb_pre_vq"] = d["pre_vq"].astype(np.float32, copy=False)
        codes = d["codes_4"].astype(np.int64)
        cb = np.load(repo_root / "outputs" / "_vqgan_codebook_embeddings.npy")
        emb4 = cb[codes]
        feats["lapa_rgb_post_vq_emb"]    = emb4.mean(axis=1).astype(np.float32)
        feats["lapa_rgb_post_vq_concat"] = emb4.reshape(emb4.shape[0], -1).astype(np.float32)
    pre_path = repo_root / "outputs" / P._PRETRAINED_LAPA_CACHE_TEMPLATE.format(N=shards.n)
    if pre_path.exists():
        feats["pretrained_lapa_last_mlp"] = np.load(pre_path, allow_pickle=True)["last_mlp"].astype(np.float32, copy=False)

    test_idx = preds["test_indices"].astype(np.int64)
    return {k: v[test_idx] for k, v in feats.items()}


def _pca2(X, n=4000, seed=42):
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(seed)
    finite = np.isfinite(X).all(axis=1)
    fi = np.where(finite)[0]
    sel = np.sort(rng.choice(fi, size=min(n, len(fi)), replace=False))
    p = PCA(n_components=2, random_state=seed).fit(X[sel])
    return p.transform(X[sel]).astype(np.float32), sel, p.explained_variance_ratio_


def _tsne2(X, n=4000, perplexity=30.0, seed=42):
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(seed)
    finite = np.isfinite(X).all(axis=1)
    fi = np.where(finite)[0]
    sel = np.sort(rng.choice(fi, size=min(n, len(fi)), replace=False))
    Xs = X[sel].astype(np.float32, copy=False)
    if Xs.shape[1] > 50:
        Xs = PCA(n_components=50, random_state=seed).fit_transform(Xs)
    ts = TSNE(n_components=2, perplexity=perplexity, init="pca",
              learning_rate="auto", n_iter=1000, random_state=seed,
              n_jobs=4).fit_transform(Xs)
    return ts.astype(np.float32), sel


def _manifold_fig(coords_per_repr, y_color, out_dir, name, projection_name,
                  axis_xlabel, axis_ylabel_template, evrs=None):
    reprs = list(coords_per_repr.keys())
    n = len(reprs); ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 4.0 * nrows))
    axes = np.atleast_1d(axes).ravel()
    vmin, vmax = float(np.percentile(y_color, 2)), float(np.percentile(y_color, 98))

    sc = None
    for i, r in enumerate(reprs):
        ax = axes[i]
        coords, sel = coords_per_repr[r]
        c = y_color[sel]
        finite = np.isfinite(coords).all(axis=1) & np.isfinite(c)
        order = np.argsort(c[finite])
        sc = ax.scatter(coords[finite][order, 0], coords[finite][order, 1],
                        c=c[finite][order], cmap="viridis",
                        vmin=vmin, vmax=vmax, s=7, alpha=0.7,
                        linewidths=0, rasterized=True)
        ax.set_title(REPR_LABEL[r], fontsize=9)
        ax.set_xlabel(axis_xlabel)
        if i % ncols == 0:
            if evrs is not None:
                ev = evrs[r]
                ax.set_ylabel(axis_ylabel_template.format(evr1=100*ev[0], evr2=100*ev[1]))
            else:
                ax.set_ylabel(axis_ylabel_template)
        ax.tick_params(length=2.5)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    cb = fig.colorbar(sc, ax=axes, fraction=0.018, pad=0.02)
    cb.set_label("|Δt|  (translation magnitude)", fontsize=9)
    fig.suptitle(f"Test-set manifold ({projection_name}) coloured by translation magnitude",
                 fontsize=11, y=1.00)
    _save(fig, out_dir, name)


def fig_manifold_pca(test_feats, y_test, out_dir):
    print("[manifold] computing PCA-2 ...")
    coords, evrs = {}, {}
    for r in [k for k, *_ in REPR_ORDER if k in test_feats]:
        c, sel, ev = _pca2(test_feats[r])
        coords[r] = (c, sel); evrs[r] = ev
        print(f"  [pca]  {r}: evr={[round(float(x),3) for x in ev]}")
    _manifold_fig(coords, y_test, out_dir, "fig5_manifold_pca",
                  projection_name="PCA-2",
                  axis_xlabel="PC1",
                  axis_ylabel_template="PC2  ({evr1:.1f}% / {evr2:.1f}% var.)",
                  evrs=evrs)


def fig_manifold_tsne(test_feats, y_test, out_dir, perplexity=30.0):
    print(f"[manifold] computing t-SNE (perplexity={perplexity}) ...")
    coords = {}
    for r in [k for k, *_ in REPR_ORDER if k in test_feats]:
        t0 = time.time()
        c, sel = _tsne2(test_feats[r], perplexity=perplexity)
        coords[r] = (c, sel)
        print(f"  [tsne] {r}: {time.time()-t0:.1f}s")
    _manifold_fig(coords, y_test, out_dir, "fig5_manifold_tsne",
                  projection_name=f"t-SNE  (perplexity={perplexity:g})",
                  axis_xlabel="t-SNE 1",
                  axis_ylabel_template="t-SNE 2",
                  evrs=None)


# ===========================================================================
def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    args = sys.argv[1:]
    no_tsne     = "--no-tsne"     in args; args = [a for a in args if a != "--no-tsne"]
    no_manifold = "--no-manifold" in args; args = [a for a in args if a != "--no-manifold"]
    run_dir = Path(args[0]).resolve()

    df = pd.read_csv(run_dir / "summary.csv")
    df = df[df.model_type.isin(PROBES)]
    preds = np.load(run_dir / "predictions.npz")
    res = json.loads((run_dir / "results.json").read_text())
    baseline_r2 = float(res.get("shuffle_control_r2_test", 0.0))

    out_dir = run_dir.parent / "figures" / f"grouped_{run_dir.name}"
    print(f"[main] run_dir   = {run_dir}")
    print(f"[main] out_dir   = {out_dir}")
    print(f"[main] features  = {sorted(df.feature_mode.unique())}")

    fig_summary(df, baseline_r2, out_dir)
    fig_pred_vs_gt(preds, df, out_dir)
    fig_error_vs_magnitude(preds, out_dir)
    fig_residuals(preds, out_dir)

    cols = ["feature_mode", "model_type", "feature_dim",
            "r2_test", "mae_test", "ridge_alpha_chosen", "mlp_epochs", "fit_seconds"]
    df[cols].to_csv(out_dir / "results_table.csv", index=False)
    print(f"[saved] {out_dir / 'results_table.csv'}")

    if not no_manifold:
        test_feats = _load_test_features(run_dir, preds)
        for k, v in test_feats.items():
            print(f"  [feat-test] {k}: {v.shape}")
        y_test = preds["y_test"]
        fig_manifold_pca(test_feats, y_test, out_dir)
        if not no_tsne:
            fig_manifold_tsne(test_feats, y_test, out_dir, perplexity=30.0)


if __name__ == "__main__":
    main()
