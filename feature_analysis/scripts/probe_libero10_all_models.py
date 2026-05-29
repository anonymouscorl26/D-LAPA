"""Leakage-safe grouped evaluation of all stage-25 model representations on libero10.

Dataset (downloaded from Google Drive):
    <DATA_DIR>/*.pt   (all_models_val_libero10_part*.pt)

Each .pt shard contains:
    Metadata:    id, video_id, image, depth_pair  (lists, len N)
    GT Labels:   magnitude (N,), action_vector (N,7)
    GT Features: z_depth_indices_gt (N,4), z_depth_feature_gt (N,1024)
    Input:       z_rgb_indices_input (N,4), z_rgb_feature_input (N,4096)
    Predictions (stage-25, per model):
        z_depth_feature_pred_model{1..5,6_1,7_1}  (N, 1024)
        z_depth_indices_pred_model{1,2,3,6_1}      (N, 4)       [models 4,5,7_1 omitted]
        confidence_model{1,2,3,6_1}                (N, 4)

Question:
    Under a held-out grouped split by ``video_id`` (no clip leakage), which
    representation best predicts ``magnitude`` (L2 norm of delta-xyz)?

Protocol mirrors probe_libero3_grouped.py:
    standardize=True, RidgeCV (GCV LOO), MLP (512→Dropout→128→1, Adam lr=1e-4)
    GroupShuffleSplit by video_id, test_frac=0.2, seed=42

Usage:
    conda run -n lapa python3 scripts/probe_libero10_all_models.py [--data-dir DIR]
    conda run -n lapa python3 scripts/probe_libero10_all_models.py --concat-rgb

Results are saved to:
    outputs/probe_libero10_all_models_<timestamp>/results.json
    outputs/probe_libero10_all_models_<timestamp>/summary.txt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

_DEFAULT_DATA_DIR = Path("/mnt/hdd/Linh/datasets/libero10_features")
_DEFAULT_OUT_ROOT = _REPO_ROOT / "outputs"

# ---------------------------------------------------------------------------
# Constants — match probe_libero3_grouped.py defaults
# ---------------------------------------------------------------------------
VOCAB_SIZE = 8          # codebook size for VQ depth indices (values 0..7)
N_SLOTS = 4             # per-row token count
TEST_FRAC = 0.2
SEED = 42

RIDGE_ALPHAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
TORCH_MLP_HIDDEN   = (512, 128)
TORCH_MLP_DROPOUT  = 0.2
TORCH_MLP_LR       = 1e-4
TORCH_MLP_BATCH    = 4096
TORCH_MLP_MAX_EPOCHS  = 1000
TORCH_MLP_CONV_THRESH = 5e-5
TORCH_MLP_CONV_STEPS  = 10
STANDARDIZE = True

# All representations to probe.  (key_in_pt, display_name, is_indices)
REPRESENTATIONS: list[tuple[str, str, bool]] = [
    # --- Ground-truth baselines ---
    ("z_depth_feature_gt",          "GT depth feature        (1024d, pre-VQ)",              False),
    ("z_depth_indices_gt",          "GT depth indices        (4×8 one-hot, 32d)",            True),
    # --- RGB input (what was fed to the model) ---
    ("z_rgb_feature_input",         "RGB input feature       (4096d, LLaMA-2 hidden)",       False),
    ("z_rgb_indices_input",         "RGB input indices       (4×8 one-hot, 32d)",            True),
    # --- Stage-25 model predictions (continuous feature) ---
    ("z_depth_feature_pred_model1", "Model 1 pred feature   (1024d, pre-VQ)",               False),
    ("z_depth_feature_pred_model2", "Model 2 pred feature   (1024d, pre-VQ)",               False),
    ("z_depth_feature_pred_model3", "Model 3 pred feature   (1024d, pre-VQ)",               False),
    ("z_depth_feature_pred_model4", "Model 4 pred feature   (1024d, pre-VQ)",               False),
    ("z_depth_feature_pred_model5", "Model 5 pred feature   (1024d, pre-VQ)",               False),
    ("z_depth_feature_pred_model6_1","Model 6.1 pred feature (1024d, pre-VQ)",              False),
    ("z_depth_feature_pred_model7_1","Model 7.1 pred feature (1024d, pre-VQ)",              False),
    # --- Stage-25 model predictions (discrete indices, where available) ---
    ("z_depth_indices_pred_model1", "Model 1 pred indices   (4×8 one-hot, 32d)",            True),
    ("z_depth_indices_pred_model2", "Model 2 pred indices   (4×8 one-hot, 32d)",            True),
    ("z_depth_indices_pred_model3", "Model 3 pred indices   (4×8 one-hot, 32d)",            True),
    ("z_depth_indices_pred_model6_1","Model 6.1 pred indices (4×8 one-hot, 32d)",           True),
]

MODEL_FEATURE_REPRESENTATIONS: list[tuple[str, str]] = [
    ("z_depth_feature_pred_model1",  "Model 1 pred feature"),
    ("z_depth_feature_pred_model2",  "Model 2 pred feature"),
    ("z_depth_feature_pred_model3",  "Model 3 pred feature"),
    ("z_depth_feature_pred_model4",  "Model 4 pred feature"),
    ("z_depth_feature_pred_model5",  "Model 5 pred feature"),
    ("z_depth_feature_pred_model6_1", "Model 6.1 pred feature"),
    ("z_depth_feature_pred_model7_1", "Model 7.1 pred feature"),
]

RGB_FEATURE_KEY = "z_rgb_feature_input"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@dataclass
class Shards:
    ids: list[str]
    video_ids: list[str]
    magnitude: np.ndarray               # (N,) float32
    arrays: dict[str, np.ndarray]       # key -> (N, D) or (N, 4) arrays

    @property
    def n(self) -> int:
        return len(self.ids)


def load_shards(directory: Path) -> Shards:
    """Concatenate all all_models_val_libero10_part*.pt shards (sorted)."""
    files = sorted(directory.glob("all_models_val_libero10_part*.pt"))
    if not files:
        raise FileNotFoundError(
            f"No all_models_val_libero10_part*.pt shards found under {directory}"
        )
    print(f"[loader] found {len(files)} shards in {directory}", flush=True)

    # Determine which tensor keys exist (may vary if partial download)
    first = torch.load(files[0], map_location="cpu", weights_only=False)
    available_tensor_keys = [
        k for k, v in first.items()
        if torch.is_tensor(v)
        and k not in {"action_vector"}  # not needed for probing
        and k != "magnitude"
    ]
    del first

    all_ids: list[str] = []
    all_vids: list[str] = []
    all_mag: list[np.ndarray] = []
    all_arrays: dict[str, list[np.ndarray]] = {k: [] for k in available_tensor_keys}

    for i, f in enumerate(files):
        d = torch.load(f, map_location="cpu", weights_only=False)
        all_ids.extend(d["id"])
        all_vids.extend(d["video_id"])
        all_mag.append(d["magnitude"].numpy().astype(np.float32))
        for k in available_tensor_keys:
            if k in d:
                arr = d[k]
                all_arrays[k].append(arr.numpy().astype(np.float32))
            else:
                # Pad with NaN for missing keys (shouldn't happen but defensive)
                n = len(d["id"])
                shape = (n,) + tuple(all_arrays[k][-1].shape[1:]) if all_arrays[k] else (n, 1)
                all_arrays[k].append(np.full(shape, np.nan, dtype=np.float32))
        if (i + 1) % 5 == 0 or i == len(files) - 1:
            print(f"  loaded {i + 1}/{len(files)} shards, N={len(all_ids)}", flush=True)

    arrays = {k: np.concatenate(v, axis=0) for k, v in all_arrays.items()}
    mag = np.concatenate(all_mag, axis=0)
    print(f"[loader] total N={len(all_ids)}, arrays: {list(arrays.keys())}", flush=True)
    return Shards(ids=all_ids, video_ids=all_vids, magnitude=mag, arrays=arrays)


# ---------------------------------------------------------------------------
# Feature representation helpers
# ---------------------------------------------------------------------------

def _one_hot_slots(idx: np.ndarray, vocab_size: int = VOCAB_SIZE) -> np.ndarray:
    """(N, n_slots) int -> (N, n_slots * vocab_size) float32 one-hot."""
    N, n_slots = idx.shape
    codes = idx.astype(np.int32).clip(0, vocab_size - 1)
    out = np.zeros((N, n_slots * vocab_size), dtype=np.float32)
    for s in range(n_slots):
        out[np.arange(N), s * vocab_size + codes[:, s]] = 1.0
    return out


def get_features(shards: Shards, key: str, is_indices: bool) -> np.ndarray | None:
    """Return the feature matrix for a given representation key.

    Returns None if the key is not available in the shards.
    """
    if key not in shards.arrays:
        return None
    arr = shards.arrays[key]
    if np.any(np.isnan(arr)):
        return None
    if is_indices:
        # int64 stored as float32 after load — convert back for one-hot
        idx = arr.astype(np.int64)
        return _one_hot_slots(idx)
    return arr.astype(np.float32, copy=False)


def get_concat_rgb_features(shards: Shards, model_key: str) -> np.ndarray | None:
    """Concatenate the RGB input feature with a model prediction feature."""
    rgb = get_features(shards, RGB_FEATURE_KEY, False)
    model = get_features(shards, model_key, False)
    if rgb is None or model is None:
        return None
    return np.concatenate([rgb, model], axis=1)


# ---------------------------------------------------------------------------
# Ridge (GPU GCV-LOO) — mirrors probe_libero3_grouped.py
# ---------------------------------------------------------------------------

def _fit_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    standardize: bool = STANDARDIZE,
    alphas: tuple = RIDGE_ALPHAS,
) -> dict:
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import pearsonr, spearmanr

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if standardize:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
        X_te_s = scaler.transform(X_te).astype(np.float32)
    else:
        X_tr_s = X_tr.astype(np.float32)
        X_te_s = X_te.astype(np.float32)

    y_mean = float(y_tr.mean())
    y_tr_c = (y_tr - y_mean).astype(np.float32)

    Xt = torch.from_numpy(X_tr_s).to(device)
    yt = torch.from_numpy(y_tr_c).to(device).view(-1, 1)
    Xe = torch.from_numpy(X_te_s).to(device)

    U, S, Vh = torch.linalg.svd(Xt, full_matrices=False)
    Uty = U.T @ yt
    n   = Xt.shape[0]
    s2  = S * S
    best_alpha, best_gcv = None, float("inf")
    for a in alphas:
        d_inv = 1.0 / (s2 + float(a))
        yp = U @ ((s2 * d_inv).view(-1, 1) * Uty)
        resid = (yt - yp).view(-1)
        rss = float((resid * resid).mean().item())
        tr_over_n = float((s2 * d_inv).sum().item()) / float(n)
        gcv = rss / ((1.0 - tr_over_n) ** 2 + 1e-30)
        if gcv < best_gcv:
            best_gcv = gcv
            best_alpha = float(a)

    d_inv = 1.0 / (s2 + best_alpha)
    coef  = Vh.T @ ((S * d_inv).view(-1, 1) * Uty)
    yp_tr = ((Xt @ coef).view(-1) + y_mean).cpu().numpy()
    yp_te = ((Xe @ coef).view(-1) + y_mean).cpu().numpy()

    rho_tr = float(spearmanr(y_tr, yp_tr)[0])
    rho_te = float(spearmanr(y_te, yp_te)[0])
    pear_tr = float(pearsonr(y_tr, yp_tr)[0])
    pear_te = float(pearsonr(y_te, yp_te)[0])

    return {
        "r2_train":      float(r2_score(y_tr, yp_tr)),
        "r2_test":       float(r2_score(y_te, yp_te)),
        "mae_train":     float(mean_absolute_error(y_tr, yp_tr)),
        "mae_test":      float(mean_absolute_error(y_te, yp_te)),
        "spearman_train": float(rho_tr),
        "spearman_test":  float(rho_te),
        "pearson_train": float(pear_tr),
        "pearson_test":  float(pear_te),
        "alpha":         best_alpha,
    }


# ---------------------------------------------------------------------------
# MLP probe — mirrors probe_libero3_grouped.py (512→Dropout→128→1)
# ---------------------------------------------------------------------------

def _fit_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    standardize: bool = STANDARDIZE,
    seed: int = SEED,
) -> dict:
    import torch.nn as nn
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import pearsonr, spearmanr

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if standardize:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
        X_te_s = scaler.transform(X_te).astype(np.float32)
    else:
        X_tr_s = X_tr.astype(np.float32)
        X_te_s = X_te.astype(np.float32)

    torch.manual_seed(seed)
    layers: list[nn.Module] = []
    prev = X_tr_s.shape[1]
    for i, h in enumerate(TORCH_MLP_HIDDEN):
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        if i < len(TORCH_MLP_HIDDEN) - 1:
            layers.append(nn.Dropout(TORCH_MLP_DROPOUT))
        prev = h
    layers.append(nn.Linear(prev, 1))

    model_nn = nn.Sequential(*layers).to(device)
    opt = torch.optim.Adam(model_nn.parameters(), lr=TORCH_MLP_LR)
    loss_fn = nn.MSELoss()

    Xt = torch.from_numpy(X_tr_s).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device).view(-1, 1)
    Xe = torch.from_numpy(X_te_s).to(device)

    n_tr  = Xt.shape[0]
    prev_loss = float("inf")
    conv_count = 0
    epoch = -1

    for epoch in range(TORCH_MLP_MAX_EPOCHS):
        model_nn.train()
        perm = torch.randperm(n_tr, device=device)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_tr, TORCH_MLP_BATCH):
            idx = perm[start: start + TORCH_MLP_BATCH]
            opt.zero_grad()
            loss = loss_fn(model_nn(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        epoch_loss /= max(n_batches, 1)
        delta = abs(epoch_loss - prev_loss)
        if delta < TORCH_MLP_CONV_THRESH:
            conv_count += 1
            if conv_count >= TORCH_MLP_CONV_STEPS:
                break
        else:
            conv_count = 0
        prev_loss = epoch_loss

    model_nn.eval()
    with torch.no_grad():
        yp_tr = model_nn(Xt).view(-1).cpu().numpy()
        yp_te = model_nn(Xe).view(-1).cpu().numpy()

    rho_tr = float(spearmanr(y_tr, yp_tr)[0])
    rho_te = float(spearmanr(y_te, yp_te)[0])
    pear_tr = float(pearsonr(y_tr, yp_tr)[0])
    pear_te = float(pearsonr(y_te, yp_te)[0])

    return {
        "r2_train":       float(r2_score(y_tr, yp_tr)),
        "r2_test":        float(r2_score(y_te, yp_te)),
        "mae_train":      float(mean_absolute_error(y_tr, yp_tr)),
        "mae_test":       float(mean_absolute_error(y_te, yp_te)),
        "spearman_train": float(rho_tr),
        "spearman_test":  float(rho_te),
        "pearson_train":  float(pear_tr),
        "pearson_test":   float(pear_te),
        "epochs":         epoch + 1,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=_DEFAULT_DATA_DIR,
                        help="Directory containing the all_models_val_libero10_part*.pt shards.")
    parser.add_argument("--out-root", type=Path, default=_DEFAULT_OUT_ROOT,
                        help="Output root directory.")
    parser.add_argument("--no-mlp", action="store_true",
                        help="Skip the MLP probe (faster; ridge only).")
    parser.add_argument("--concat-rgb", action="store_true",
                        help="Probe RGB input alone and each model feature concatenated with RGB input.")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_root / f"probe_libero10_all_models_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[main] output directory: {out_dir}", flush=True)
    print(f"[main] data directory:   {args.data_dir}", flush=True)

    # --- Load shards ---
    t0 = time.time()
    shards = load_shards(args.data_dir)
    print(f"[main] loaded {shards.n} samples in {time.time()-t0:.1f}s", flush=True)

    # --- Grouped train/test split ---
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_FRAC, random_state=args.seed)
    groups = np.array(shards.video_ids)
    tr_idx, te_idx = next(gss.split(np.arange(shards.n), groups=groups))
    y_tr = shards.magnitude[tr_idx]
    y_te = shards.magnitude[te_idx]
    print(f"[main] split: train={len(tr_idx)} test={len(te_idx)}", flush=True)
    print(f"[main] magnitude stats — train mean={y_tr.mean():.4f} std={y_tr.std():.4f}", flush=True)

    if args.concat_rgb:
        representations: list[tuple[str, str, bool, bool]] = [
            (RGB_FEATURE_KEY, "RGB input feature       (4096d, LLaMA-2 hidden)", False, False),
        ]
        for key, base_display in MODEL_FEATURE_REPRESENTATIONS:
            representations.append(
                (
                    key,
                    f"{base_display} + RGB   (5120d, concat)",
                    False,
                    True,
                )
            )
    else:
        representations = [(key, display, is_idx, False) for key, display, is_idx in REPRESENTATIONS]

    results: dict[str, dict] = {}

    for key, display, is_idx, concat_rgb in representations:
        X = get_concat_rgb_features(shards, key) if concat_rgb else get_features(shards, key, is_idx)
        if X is None:
            print(f"[skip] {display!r} — key '{key}' not in shards or contains NaN", flush=True)
            continue

        X_tr, X_te = X[tr_idx], X[te_idx]
        dim = X.shape[1]
        print(f"\n[probe] {display} (dim={dim})", flush=True)

        t1 = time.time()
        ridge = _fit_ridge(X_tr, y_tr, X_te, y_te)
        print(f"  Ridge  → R²_test={ridge['r2_test']:.4f}  "
              f"MAE_test={ridge['mae_test']:.4f}  "
              f"ρ_test={ridge['spearman_test']:.4f}  "
              f"α={ridge['alpha']:.1e}  ({time.time()-t1:.1f}s)", flush=True)

        entry: dict = {"display": display, "dim": dim, "key": key, "is_indices": is_idx,
                       "ridge": ridge}

        if not args.no_mlp:
            t1 = time.time()
            mlp = _fit_mlp(X_tr, y_tr, X_te, y_te, seed=args.seed)
            print(f"  MLP    → R²_test={mlp['r2_test']:.4f}  "
                  f"MAE_test={mlp['mae_test']:.4f}  "
                  f"ρ_test={mlp['spearman_test']:.4f}  "
                  f"epochs={mlp['epochs']}  ({time.time()-t1:.1f}s)", flush=True)
            entry["mlp"] = mlp

        results[key] = entry

    # --- Save JSON ---
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump({
            "dataset": "libero10_val",
            "data_dir": str(args.data_dir),
            "n_samples": shards.n,
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "test_frac": TEST_FRAC,
            "seed": args.seed,
            "results": results,
        }, f, indent=2)
    print(f"\n[main] results saved → {results_path}", flush=True)

    # --- Print summary table ---
    _print_summary(results, out_dir)


def _print_summary(results: dict, out_dir: Path) -> None:
    lines: list[str] = []
    lines.append("")
    lines.append("=" * 105)
    lines.append("LIBERO-10 FEATURE ANALYSIS — all stage-25 models  (grouped split, val set)")
    lines.append("=" * 105)

    # Check if MLP results are present
    has_mlp = any("mlp" in v for v in results.values())

    if has_mlp:
        hdr = f"{'Representation':<48}  {'dim':>5}  {'Ridge R²':>9}  {'Ridge ρ':>8}  {'Ridge MAE':>10}  {'MLP R²':>7}  {'MLP ρ':>7}  {'MLP MAE':>9}"
    else:
        hdr = f"{'Representation':<48}  {'dim':>5}  {'Ridge R²':>9}  {'Ridge ρ':>8}  {'Ridge MAE':>10}"
    lines.append(hdr)
    lines.append("-" * len(hdr))

    # Sort by Ridge R² test (descending)
    sorted_items = sorted(results.items(), key=lambda kv: kv[1]["ridge"]["r2_test"], reverse=True)
    for key, entry in sorted_items:
        r = entry["ridge"]
        if has_mlp:
            m = entry.get("mlp", {})
            line = (
                f"{entry['display']:<48}  "
                f"{entry['dim']:>5}  "
                f"{r['r2_test']:>9.4f}  "
                f"{r['spearman_test']:>8.4f}  "
                f"{r['mae_test']:>10.4f}  "
                f"{m.get('r2_test', float('nan')):>7.4f}  "
                f"{m.get('spearman_test', float('nan')):>7.4f}  "
                f"{m.get('mae_test', float('nan')):>9.4f}"
            )
        else:
            line = (
                f"{entry['display']:<48}  "
                f"{entry['dim']:>5}  "
                f"{r['r2_test']:>9.4f}  "
                f"{r['spearman_test']:>8.4f}  "
                f"{r['mae_test']:>10.4f}"
            )
        lines.append(line)

    lines.append("=" * len(hdr))
    lines.append("")
    lines.append(f"Results saved to: {out_dir}")
    lines.append("")

    summary = "\n".join(lines)
    print(summary)

    summary_path = out_dir / "summary.txt"
    with open(summary_path, "w") as f:
        f.write(summary)
    print(f"[main] summary saved → {summary_path}", flush=True)


if __name__ == "__main__":
    main()
