"""Shared utilities for paper figure generation.

Loads cached features + per-sample targets from a run directory, computes/caches
PCA coordinates, and retrains lightweight Ridge + MLP probes to obtain
predicted-vs-GT arrays on a fixed 80/20 split (seed 42).

All artifacts produced by this module are cached under
``outputs/figures/_cache/<run_basename>/`` so subsequent figure scripts are fast.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUTPUTS = REPO / "outputs"
FIG_DIR = OUTPUTS / "figures"
CACHE_DIR = FIG_DIR / "_cache"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TEST_FRAC = 0.2
RIDGE_ALPHA = 10.0
MLP_HIDDEN = 256
MLP_MAX_ITER = 500

# Canonical runs for primary 4-panel manifold figure (LIBERO-100 test).
CANONICAL_LIBERO_TEST = {
    "rgb_pre_vq":  "priority_20260505_034329/A_rgb_prevq__libero100_test",
    "rgb_post_vq": "priority_20260505_034329/B_rgb_postvq__libero100_test",
    "depth_pre_vq":  "priority_20260505_034329/C_depth_laq_prevq__libero100_test",
    "depth_post_vq": "priority_20260505_034329/D_depth_laq_postvq__libero100_test",
}

# CALVIN full validation (large-scale companion). G/H may be in-progress at runtime.
CANONICAL_CALVIN_FULL = {
    "rgb_pre_vq":  "calvin_full_20260505/I_rgb_prevq__calvin_full_validation",
    "rgb_post_vq": "calvin_full_20260505/J_rgb_postvq__calvin_full_validation",
    "depth_pre_vq":  "calvin_full_20260505/G_depth_laq_prevq__calvin_full_validation",
    "depth_post_vq": "calvin_full_20260505/H_depth_laq_postvq__calvin_full_validation",
}

PANEL_TITLES = {
    "rgb_pre_vq":   "RGB pre-VQ",
    "rgb_post_vq":  "RGB post-VQ",
    "depth_pre_vq": "Depth pre-VQ",
    "depth_post_vq":"Depth post-VQ",
}


@dataclass
class RunData:
    name: str
    path: Path
    X: np.ndarray              # (N, D)
    y_mag: np.ndarray          # (N,) translation_mag_mm
    y_dir: Optional[np.ndarray]# (N,3) or None
    sample_ids: np.ndarray
    meta: dict


def load_run(rel_path: str) -> RunData:
    p = OUTPUTS / rel_path if not str(rel_path).startswith("outputs/") else REPO / rel_path
    if not p.exists():
        # try as absolute repo path
        p = REPO / rel_path
    feat = np.load(p / "features" / "features.npz")
    X = feat["X"].astype(np.float32, copy=False)
    meta = json.load(open(p / "features" / "features_meta.json"))
    sample_ids = np.array(meta.get("sample_ids", []))

    y_mag = np.full(len(X), np.nan, dtype=np.float64)
    y_dir = np.full((len(X), 3), np.nan, dtype=np.float64)
    sid_to_idx = {s: i for i, s in enumerate(sample_ids)} if len(sample_ids) else None
    has_dir = False
    with open(p / "metrics" / "metrics.csv") as f:
        rdr = csv.DictReader(f)
        for i, row in enumerate(rdr):
            idx = sid_to_idx[row["sample_id"]] if sid_to_idx is not None else i
            try:
                y_mag[idx] = float(row["translation_mag_mm"])
            except Exception:
                pass
            for j, k in enumerate(("translation_dir_x", "translation_dir_y", "translation_dir_z")):
                v = row.get(k, "")
                if v not in ("", None):
                    try:
                        y_dir[idx, j] = float(v); has_dir = True
                    except Exception:
                        pass
    return RunData(
        name=Path(rel_path).name,
        path=p,
        X=X,
        y_mag=y_mag,
        y_dir=y_dir if has_dir else None,
        sample_ids=sample_ids,
        meta=meta,
    )


def load_run_or_none(rel_path: str) -> Optional[RunData]:
    """Return load_run(rel_path) or None if the run directory / artifacts are missing.

    Used by figure scripts so they can skip gracefully when a particular run
    has not been produced on the current machine (e.g. CALVIN full validation).
    """
    try:
        p = OUTPUTS / rel_path if not str(rel_path).startswith("outputs/") else REPO / rel_path
        if not p.exists():
            p = REPO / rel_path
        if not (p / "features" / "features.npz").exists():
            return None
        if not (p / "metrics" / "metrics.csv").exists():
            return None
        return load_run(rel_path)
    except Exception as e:  # noqa: BLE001
        print(f"[load_run_or_none] {rel_path}: {type(e).__name__}: {e}", flush=True)
        return None


def split_indices(n: int, seed: int = SEED, test_frac: float = TEST_FRAC):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_test = int(round(n * test_frac))
    return idx[n_test:], idx[:n_test]  # train, test


def _cache_path(run: RunData, name: str) -> Path:
    d = CACHE_DIR / run.name
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def get_pca2(run: RunData, n_components: int = 2) -> Dict:
    """Return a dict with keys 'coords', 'explained_variance_ratio'."""
    cache = _cache_path(run, f"pca{n_components}.npz")
    if cache.exists():
        d = np.load(cache)
        return {"coords": d["coords"], "evr": d["evr"]}
    from sklearn.decomposition import PCA
    finite = np.isfinite(run.X).all(axis=1)
    Xf = run.X[finite]
    p = PCA(n_components=n_components, random_state=SEED)
    coords_f = p.fit_transform(Xf).astype(np.float32)
    coords = np.full((len(run.X), n_components), np.nan, dtype=np.float32)
    coords[finite] = coords_f
    np.savez(cache, coords=coords, evr=p.explained_variance_ratio_.astype(np.float32))
    return {"coords": coords, "evr": p.explained_variance_ratio_}


def get_probe_predictions(run: RunData, target: str = "mag") -> Dict:
    """Train Ridge + MLP probes on (X, target) with fixed seed/split.

    Returns dict with 'y_true', 'y_pred_lin', 'y_pred_mlp', 'idx_test',
    'r2_lin', 'r2_mlp', 'mae_lin', 'mae_mlp', 'spearman_lin', 'spearman_mlp'.
    """
    cache = _cache_path(run, f"probe_{target}.npz")
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score, mean_absolute_error
    from scipy.stats import spearmanr

    if target == "mag":
        y = run.y_mag
        valid = np.isfinite(y) & np.isfinite(run.X).all(axis=1)
    else:
        raise ValueError(target)
    X = run.X[valid]
    y = y[valid]
    valid_idx = np.where(valid)[0]
    train, test = split_indices(len(X), seed=SEED)
    Xtr, Xte = X[train], X[test]
    ytr, yte = y[train], y[test]
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    lin = Ridge(alpha=RIDGE_ALPHA, random_state=SEED).fit(Xtr_s, ytr)
    yp_lin = lin.predict(Xte_s)

    mlp = MLPRegressor(
        hidden_layer_sizes=(MLP_HIDDEN, MLP_HIDDEN),
        max_iter=MLP_MAX_ITER, random_state=SEED, early_stopping=False,
    ).fit(Xtr_s, ytr)
    yp_mlp = mlp.predict(Xte_s)

    out = {
        "y_true": yte.astype(np.float32),
        "y_pred_lin": yp_lin.astype(np.float32),
        "y_pred_mlp": yp_mlp.astype(np.float32),
        "idx_test": valid_idx[test].astype(np.int64),
        "r2_lin": np.float32(r2_score(yte, yp_lin)),
        "r2_mlp": np.float32(r2_score(yte, yp_mlp)),
        "mae_lin": np.float32(mean_absolute_error(yte, yp_lin)),
        "mae_mlp": np.float32(mean_absolute_error(yte, yp_mlp)),
        "spearman_lin": np.float32(spearmanr(yte, yp_lin).statistic),
        "spearman_mlp": np.float32(spearmanr(yte, yp_mlp).statistic),
        "baseline_mae": np.float32(mean_absolute_error(yte, np.full_like(yte, ytr.mean()))),
    }
    np.savez(cache, **out)
    return out


# ---------- styling ----------

def apply_style():
    import matplotlib as mpl
    mpl.rcParams.update({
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
        "xtick.direction": "out",
        "ytick.direction": "out",
        "savefig.bbox": "tight",
        "savefig.dpi": 200,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def colormap():
    """Return a perceptually-uniform, colorblind-friendly cmap for magnitude."""
    import matplotlib as mpl
    return mpl.colormaps["viridis"]


def save_figure(fig, name: str, also_pdf: bool = True, meta: Optional[dict] = None):
    out_png = FIG_DIR / f"{name}.png"
    fig.savefig(out_png)
    paths = [out_png]
    if also_pdf:
        out_pdf = FIG_DIR / f"{name}.pdf"
        fig.savefig(out_pdf)
        paths.append(out_pdf)
    if meta is not None:
        out_json = FIG_DIR / f"{name}.meta.json"
        with open(out_json, "w") as f:
            json.dump(meta, f, indent=2, default=str)
        paths.append(out_json)
    return paths


# ----------------------------------------------------------------------------
# Extensions (added for t-SNE / 3D / MLP-hidden / quant-collapse figure family)
# ----------------------------------------------------------------------------

def get_tsne2(
    run: "RunData",
    perplexity: float = 30.0,
    learning_rate: str | float = "auto",
    init: str = "pca",
    n_iter: int = 1000,
    subsample: Optional[int] = 5000,
    seed: int = SEED,
) -> Dict:
    """Return a dict with 'coords' (subsample×2) and 'idx' into the original X.

    t-SNE is expensive, so by default we operate on a deterministic subsample.
    Caches per (perplexity, init, lr, n_iter, subsample, seed).
    """
    tag = f"tsne_p{perplexity:g}_init{init}_lr{learning_rate}_it{n_iter}_n{subsample}_s{seed}"
    cache = _cache_path(run, f"{tag}.npz")
    if cache.exists():
        d = np.load(cache)
        return {"coords": d["coords"], "idx": d["idx"]}
    from sklearn.manifold import TSNE

    finite = np.isfinite(run.X).all(axis=1)
    finite_idx = np.where(finite)[0]
    rng = np.random.default_rng(seed)
    if subsample is not None and subsample < len(finite_idx):
        sel = rng.choice(finite_idx, size=subsample, replace=False)
        sel.sort()
    else:
        sel = finite_idx
    Xs = run.X[sel]
    ts = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate=learning_rate,
        init=init,
        random_state=seed,
        max_iter=n_iter,
        n_jobs=-1,
    )
    coords = ts.fit_transform(Xs).astype(np.float32)
    np.savez(cache, coords=coords, idx=sel.astype(np.int64))
    return {"coords": coords, "idx": sel}


def get_mlp_hidden(run: "RunData", target: str = "mag") -> Dict:
    """Train (or load cached) MLP probe and extract penultimate-layer activations.

    The probe used here mirrors `get_probe_predictions` (two hidden layers of
    MLP_HIDDEN units), and the *second* hidden layer activation is what we
    return as "penultimate".

    Returns dict:
      H_all:    (N_valid, MLP_HIDDEN)  penultimate activations on ALL valid samples
      idx_valid: (N_valid,) indices into the original run.X
      idx_test:  indices (within idx_valid) used as the held-out test set
      y_true:    test-fold ground truth (mm)
      y_pred:    test-fold MLP prediction (mm)
    """
    cache = _cache_path(run, f"mlp_hidden_{target}.npz")
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score, mean_absolute_error

    if target == "mag":
        y = run.y_mag
        valid = np.isfinite(y) & np.isfinite(run.X).all(axis=1)
    else:
        raise ValueError(target)

    valid_idx = np.where(valid)[0]
    Xv = run.X[valid]
    yv = y[valid]
    train, test = split_indices(len(Xv), seed=SEED)
    sc = StandardScaler().fit(Xv[train])
    Xv_s = sc.transform(Xv)

    mlp = MLPRegressor(
        hidden_layer_sizes=(MLP_HIDDEN, MLP_HIDDEN),
        max_iter=MLP_MAX_ITER, random_state=SEED, early_stopping=False,
    ).fit(Xv_s[train], yv[train])

    # Manually forward-propagate through the trained MLP to extract the
    # penultimate (= second hidden layer) activation. sklearn stores
    # weights in `coefs_` and biases in `intercepts_`.
    def _relu(x): return np.maximum(x, 0.0)

    H1 = _relu(Xv_s @ mlp.coefs_[0] + mlp.intercepts_[0])
    H2 = _relu(H1 @ mlp.coefs_[1] + mlp.intercepts_[1])  # penultimate

    yp_full = H2 @ mlp.coefs_[2] + mlp.intercepts_[2]
    yp_full = yp_full.ravel()

    out = {
        "H_all":     H2.astype(np.float32),
        "idx_valid": valid_idx.astype(np.int64),
        "idx_test":  test.astype(np.int64),
        "y_true":    yv[test].astype(np.float32),
        "y_pred":    yp_full[test].astype(np.float32),
        "r2_mlp":    np.float32(r2_score(yv[test], yp_full[test])),
        "mae_mlp":   np.float32(mean_absolute_error(yv[test], yp_full[test])),
    }
    np.savez(cache, **out)
    return out


def unique_row_count(X: np.ndarray, decimals: Optional[int] = None) -> int:
    """Number of distinct rows in X (optionally rounded to `decimals` digits)."""
    if X.size == 0:
        return 0
    A = np.round(X, decimals=decimals) if decimals is not None else X
    return int(np.unique(A, axis=0).shape[0])
