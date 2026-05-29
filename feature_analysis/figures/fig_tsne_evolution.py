#!/usr/bin/env python3
"""Step-evolution UMAP figure (3 rows x 8 steps) for paper appendix.

Rows: Model 7.1 (DLAPA) | Model 5 (RGB-only control) | Stage-1 GT depth (frozen LAQ)
Steps: 0k, 5k, 15k, 25k, 35k, 45k, 55k, 65k
"""
from __future__ import annotations
from pathlib import Path
import json, sys
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
import umap
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).parent))
from fig_utils import apply_style

PROJ      = Path(__file__).resolve().parents[1]
SSV2_ROOT = Path("/mnt/hdd/Linh/datasets/libero10_ssv2_steps")
GLOB      = "all_models_val_libero10_part*.pt"
RESULTS   = PROJ / "outputs/probe_libero10_steps/results_latest.json"
OUT_DIR   = PROJ / "outputs/figures"

STEPS = ["0k", "5k", "15k", "25k", "35k", "45k", "55k", "65k"]

# (shard_key, multiline_label, is_frozen, r2_override_or_None)
ROWS = [
    ("z_depth_feature_pred_model7_1",
     "Model 7.1\n(DLAPA: RGB+depth\nfeat. distil.)",    False, None),
    ("z_depth_feature_pred_model5",
     "Model 5\n(RGB-only, same\ncapacity, no depth)",   False, None),
    ("z_depth_feature_gt",
     "Stage-1 GT depth\n(frozen LAQ target)",            True,  0.134),
]

N_SAMPLE, UMAP_N, UMAP_D, UMAP_M, SEED = 8_000, 15, 0.10, "cosine", 42


def load_step(step, keys):
    arrays = {k: [] for k in keys}
    mag = []
    for path in sorted((SSV2_ROOT / step).glob(GLOB)):
        shard = torch.load(path, map_location="cpu", weights_only=False)
        for k in keys:
            arrays[k].append(shard[k].float().numpy())
        mag.append(np.asarray(shard["magnitude"], dtype=np.float32).reshape(-1))
    return {k: np.concatenate(arrays[k]) for k in keys} | {"__magnitude__": np.concatenate(mag)}


def stratified_sample(mag, n, seed):
    rng  = np.random.default_rng(seed)
    bins = np.percentile(mag, np.linspace(0, 100, 11))
    bins[-1] += 1e-6
    bidx = np.digitize(mag, bins) - 1
    chosen = [rng.choice(np.where(bidx == b)[0],
                          size=min(n // 10, (bidx == b).sum()), replace=False)
              for b in range(10)]
    idx = np.concatenate(chosen)
    rng.shuffle(idx)
    return idx


def run_umap(X):
    X = StandardScaler().fit_transform(X)
    return umap.UMAP(n_neighbors=UMAP_N, min_dist=UMAP_D, metric=UMAP_M,
                     n_components=2, random_state=SEED, low_memory=False).fit_transform(X)


def main():
    apply_style()
    results = json.loads(RESULTS.read_text())

    dyn_keys  = [mk for mk, _, f, _ in ROWS if not f]
    frz_keys  = [mk for mk, _, f, _ in ROWS if f]

    print("[load] Reference step 15k ...", flush=True)
    ref     = load_step("15k", dyn_keys + frz_keys)
    n_total = len(ref["__magnitude__"])
    idx     = stratified_sample(ref["__magnitude__"], N_SAMPLE, SEED)
    mag_sub = ref["__magnitude__"][idx]
    print(f"  {n_total:,} pairs -> {len(idx):,} sampled", flush=True)
    vmin, vmax = np.percentile(mag_sub, 1), np.percentile(mag_sub, 99)

    frz_embs = {}
    for mk in frz_keys:
        print(f"\n[umap] {mk} (static/frozen) ... ", flush=True, end="")
        frz_embs[mk] = run_umap(ref[mk][idx])
        print("done.", flush=True)

    dyn_embs = {k: {} for k in dyn_keys}
    for step in STEPS:
        print(f"\n[load] step {step} ...", flush=True)
        data = load_step(step, dyn_keys)
        assert len(data["__magnitude__"]) == n_total
        for mk in dyn_keys:
            name = next(r[1].split("\n")[0] for r in ROWS if r[0] == mk)
            print(f"  [umap] {name} @ {step} ... ", flush=True, end="")
            dyn_embs[mk][step] = run_umap(data[mk][idx])
            print("done.", flush=True)

    # ---- Figure ----------------------------------------------------------
    fig = plt.figure(figsize=(18.0, 7.2))
    gs  = gridspec.GridSpec(len(ROWS), len(STEPS) + 1, figure=fig,
                            left=0.095, right=0.948, top=0.91, bottom=0.04,
                            wspace=0.055, hspace=0.10,
                            width_ratios=[1.0] * len(STEPS) + [0.035])

    cmap, norm = "plasma", mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    scat_kw = dict(s=0.9, linewidths=0, rasterized=True, cmap=cmap, norm=norm, alpha=0.55)

    def draw_panel(ax, emb, r2=None, *, peak=False, frozen=False):
        ax.set_facecolor("#edf4fb" if frozen else "#f5f5f5")
        jitter = np.random.default_rng(SEED + 99).normal(
            0, 0.012 * (emb.max(0) - emb.min(0)), size=emb.shape)
        ax.scatter(emb[:, 0] + jitter[:, 0], emb[:, 1] + jitter[:, 1],
                   c=mag_sub, **scat_kw)
        ax.set_xticks([]); ax.set_yticks([])
        lw  = 1.7 if peak  else (0.8 if frozen else 0.45)
        col = "#c84800" if peak else ("#4e88aa" if frozen else "#cccccc")
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(lw); sp.set_color(col)
        if r2 is not None:
            ax.text(0.97, 0.04, f"$R^2={r2:.3f}$", transform=ax.transAxes,
                    fontsize=6.5, ha="right", va="bottom", color="#111111",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
        if frozen:
            ax.text(0.04, 0.96, "static", transform=ax.transAxes,
                    fontsize=5.5, ha="left", va="top",
                    style="italic", color="#3e72a0", alpha=0.85)

    for ri, (mk, row_label, is_frozen, r2_fixed) in enumerate(ROWS):
        for ci, step in enumerate(STEPS):
            emb    = frz_embs[mk] if is_frozen else dyn_embs[mk][step]
            r2     = r2_fixed if r2_fixed is not None else \
                     results.get(step, {}).get(mk, {}).get("ridge", {}).get("r2_test", None)
            is_peak = (step == "15k" and mk == "z_depth_feature_pred_model7_1")
            ax = fig.add_subplot(gs[ri, ci])
            draw_panel(ax, emb, r2=r2, peak=is_peak, frozen=is_frozen)
            if ri == 0:
                ax.set_title(f"Step {step}", fontsize=8.5, pad=4,
                             fontweight="bold" if step == "15k" else "normal",
                             color="#c04800" if step == "15k" else "black")
            if ci == 0:
                ax.set_ylabel(row_label, fontsize=7.8, labelpad=6,
                              va="center", rotation=90, multialignment="center")

    cbar_ax = fig.add_subplot(gs[:, -1])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax)
    cb.set_label(r"$|\Delta t|$ (normalised)", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig_tsne_evolution.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
        print(f"[save] {out}", flush=True)
    plt.close(fig)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
