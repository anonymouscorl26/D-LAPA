"""Figure X6 — 3D PCA + magnitude manifold (libero3, key representations).

For 4 chosen representations, plot:
  x, y = PC1, PC2 of test-set features (5,000 sample)
  z, c = ground-truth |Δt|

Highlights the visual difference between collapsed/discrete representations
(banded/striped) and the smooth-manifold representations that Ridge fits well.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import apply_style, save_figure  # type: ignore
from probe_libero3_grouped import load_shards, get_features  # reuse loaders

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from lapa_geom.utils.paths import load_paths  # noqa: E402

_PATHS = load_paths()
DATA_DIR = Path(_PATHS["datasets"]["libero3_features"])
_OUT = Path(_PATHS["outputs"]["root"])
RGB_CACHE = _OUT / "_lapa_rgb_cache__libero3__n304504.npz"
PRE_CACHE = _OUT / "_pretrained_lapa_cache__libero3__n304504.npz"
N_PLOT = 5000
SEED = 42

# Pick 4 narratively-strong modes for the 3D manifold panel.
PANELS = [
    ("z_depth_indices",          "(a) Post-VQ Depth Model\n(4×8 1-hot, 32d)"),
    ("z_depth_feature",          "(b) Pre-VQ Depth Model\n(continuous, 1024d)"),
    ("pretrained_lapa_last_mlp", "(c) Pretrained LAPA features\n(z_rgb, 4096d)"),
    ("combo_zrgb_model4",        "(d) Pretr.LAPA ⊕ Model 4\n(5120d, best probe)"),
]


def _load_features() -> dict[str, np.ndarray]:
    """Build feature arrays for the 4 panels exactly like the probe does."""
    shards = load_shards(DATA_DIR)
    feats: dict[str, np.ndarray] = {}
    feats["z_depth_indices"] = get_features(shards, "z_depth_indices")
    feats["z_depth_feature"] = get_features(shards, "z_depth_feature")
    fm4 = get_features(shards, "feature_model4")
    d_pre = np.load(PRE_CACHE, allow_pickle=True)
    z_rgb = d_pre["last_mlp"].astype(np.float32, copy=False)
    feats["pretrained_lapa_last_mlp"] = z_rgb
    feats["combo_zrgb_model4"] = np.concatenate([z_rgb, fm4], axis=1).astype(np.float32, copy=False)
    return feats, shards.magnitude.astype(np.float64)


def _pca2(X: np.ndarray, idx: np.ndarray, seed=SEED) -> np.ndarray:
    """Standardize, fit PCA(2) on subsample, return 2-d coords for that subsample."""
    Xs = X[idx]
    sc = StandardScaler(with_mean=True, with_std=True).fit(Xs)
    pca = PCA(n_components=2, random_state=seed).fit(sc.transform(Xs))
    return pca.transform(sc.transform(Xs))


def main():
    apply_style()

    print("[load] loading shards + caches …", flush=True)
    feats, y_all = _load_features()
    n = y_all.shape[0]
    rng = np.random.default_rng(SEED)
    idx = rng.choice(n, size=N_PLOT, replace=False)
    y = y_all[idx]
    print(f"[load] N={n:,}; sampled {N_PLOT}", flush=True)

    vmin, vmax = float(np.percentile(y, 2)), float(np.percentile(y, 98))
    cmap = "viridis"

    fig = plt.figure(figsize=(15.0, 4.6))
    sc_last = None
    for i, (mode, title) in enumerate(PANELS):
        print(f"[pca] {mode} …", flush=True)
        coords = _pca2(feats[mode], idx)
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        order = np.argsort(y)
        sc_last = ax.scatter(coords[order, 0], coords[order, 1], y[order],
                             c=y[order], cmap=cmap, vmin=vmin, vmax=vmax,
                             s=4.5, alpha=0.65, depthshade=False, linewidths=0)
        ax.set_title(title, fontsize=8.8, pad=2, y=0.97)
        ax.set_xlabel("PC1", labelpad=-6, fontsize=7.2)
        ax.set_ylabel("PC2", labelpad=-6, fontsize=7.2)
        ax.set_zlabel("$|\\Delta t|$", labelpad=-6, fontsize=7.2)
        ax.view_init(elev=18, azim=-58)
        ax.tick_params(axis="both", which="major", labelsize=6.5, pad=-2)
        ax.set_box_aspect((1.0, 1.0, 0.9))

    fig.subplots_adjust(left=0.02, right=0.92, top=0.86, bottom=0.06, wspace=0.05)
    cax = fig.add_axes([0.94, 0.20, 0.010, 0.60])
    cb = fig.colorbar(sc_last, cax=cax)
    cb.set_label("translation magnitude $|\\Delta t|$", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle(f"3D PCA + magnitude manifold — libero3 ({N_PLOT:,} sampled).  "
                 "Discrete bands in (a)–(b) reveal quantization collapse; "
                 "(c)–(d) form smooth magnitude sheets.",
                 fontsize=10.2, y=0.99)

    meta = {"n_plotted": int(N_PLOT), "seed": SEED,
            "vmin": vmin, "vmax": vmax,
            "panels": [m for m, _ in PANELS]}
    paths = save_figure(fig, "figX6_3d_manifold_libero3", meta=meta)
    plt.close(fig)
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
