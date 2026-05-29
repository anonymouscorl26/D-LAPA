"""Shared utilities for LIBERO-10 feature probing.

All probe scripts (probe_libero10_steps.py, probe_libero10_steps_concat.py)
import from here to avoid code duplication.
"""
from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED              = 42
TEST_FRAC         = 0.2
N_SHARDS_EXPECTED = 17
RIDGE_ALPHAS      = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5)

TORCH_MLP_HIDDEN      = (512, 128)
TORCH_MLP_DROPOUT     = 0.2
TORCH_MLP_LR          = 1e-4
TORCH_MLP_BATCH       = 4096
TORCH_MLP_MAX_EPOCHS  = 1000
TORCH_MLP_CONV_THRESH = 5e-5
TORCH_MLP_CONV_STEPS  = 10

RCLONE = Path.home() / "bin/rclone"

# Model feature keys → display labels
MODEL_KEYS: list[tuple[str, str]] = [
    ("z_depth_feature_pred_model1",   "Model 1"),
    ("z_depth_feature_pred_model2",   "Model 2"),
    ("z_depth_feature_pred_model3",   "Model 3"),
    ("z_depth_feature_pred_model4",   "Model 4"),
    ("z_depth_feature_pred_model5",   "Model 5"),
    ("z_depth_feature_pred_model6_1", "Model 6.1"),
    ("z_depth_feature_pred_model7_1", "Model 7.1"),
]
RGB_KEY = "z_rgb_feature_input"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_shards(directory: Path, glob: str = "all_models_val_libero10_part*.pt") -> dict[str, np.ndarray] | None:
    """Load all merged shards in *directory*; returns None if incomplete."""
    files = sorted(directory.glob(glob))
    if len(files) < N_SHARDS_EXPECTED:
        print(f"  [skip] {directory.name}: only {len(files)}/{N_SHARDS_EXPECTED} shards", flush=True)
        return None

    print(f"  [load] {directory.name}: {len(files)} shards …", flush=True)
    first = torch.load(files[0], map_location="cpu", weights_only=False)
    tensor_keys = [
        k for k, v in first.items()
        if torch.is_tensor(v) and k not in {"action_vector"}
    ]
    del first

    all_vids: list[str] = []
    all_mag:  list[np.ndarray] = []
    arrays:   dict[str, list[np.ndarray]] = {k: [] for k in tensor_keys}

    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        all_vids.extend(d["video_id"])
        all_mag.append(d["magnitude"].numpy().astype(np.float32))
        for k in tensor_keys:
            if k in d:
                arrays[k].append(d[k].numpy().astype(np.float32))
        del d

    return {
        "__video_ids": np.array(all_vids),
        "__magnitude": np.concatenate(all_mag),
        **{k: np.concatenate(v) for k, v in arrays.items() if v},
    }


def discover_step_dirs(steps_base: Path) -> list[Path]:
    """Return step directories sorted numerically (0k, 5k, 15k, …)."""
    return sorted(
        [d for d in steps_base.iterdir() if d.is_dir() or d.is_symlink()],
        key=lambda d: int(d.name.replace("k", "")) * 1000,
    )


def train_test_split(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group-shuffle split by video_id; returns (tr_idx, te_idx, y_tr, y_te)."""
    from sklearn.model_selection import GroupShuffleSplit

    video_ids = data["__video_ids"]
    magnitude = data["__magnitude"]
    n = len(magnitude)

    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_FRAC, random_state=SEED)
    tr_idx, te_idx = next(gss.split(np.arange(n), groups=video_ids))
    return tr_idx, te_idx, magnitude[tr_idx], magnitude[te_idx]


# ---------------------------------------------------------------------------
# Ridge probe (CPU, sklearn GCV-LOO)
# ---------------------------------------------------------------------------

def fit_ridge(X_tr: np.ndarray, y_tr: np.ndarray,
              X_te: np.ndarray, y_te: np.ndarray) -> dict:
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import spearmanr, pearsonr

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)

    model = RidgeCV(alphas=RIDGE_ALPHAS, fit_intercept=True, gcv_mode="auto")
    model.fit(X_tr_s, y_tr)
    yp_tr = model.predict(X_tr_s)
    yp_te = model.predict(X_te_s)

    return {
        "r2_train":       float(r2_score(y_tr, yp_tr)),
        "r2_test":        float(r2_score(y_te, yp_te)),
        "mae_train":      float(mean_absolute_error(y_tr, yp_tr)),
        "mae_test":       float(mean_absolute_error(y_te, yp_te)),
        "spearman_train": float(spearmanr(y_tr, yp_tr)[0]),
        "spearman_test":  float(spearmanr(y_te, yp_te)[0]),
        "pearson_test":   float(pearsonr(y_te, yp_te)[0]),
        "alpha":          float(model.alpha_),
    }


# ---------------------------------------------------------------------------
# MLP probe (PyTorch, GPU if available)
# ---------------------------------------------------------------------------

def fit_mlp(X_tr: np.ndarray, y_tr: np.ndarray,
            X_te: np.ndarray, y_te: np.ndarray,
            seed: int = SEED) -> dict:
    import torch.nn as nn
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import spearmanr, pearsonr

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr).astype(np.float32)
    X_te_s = sc.transform(X_te).astype(np.float32)

    # Pick GPU with most free memory; fall back to CPU
    device = torch.device("cpu")
    try:
        import subprocess as _sp
        smi = _sp.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if smi.returncode == 0:
            best_gpu, best_free = -1, 0
            for line in smi.stdout.strip().splitlines():
                idx, free = line.split(",")
                free_mb = int(free.strip())
                if free_mb > best_free:
                    best_free, best_gpu = free_mb, int(idx.strip())
            if best_gpu >= 0 and best_free > 1000:
                device = torch.device(f"cuda:{best_gpu}")
    except Exception:
        pass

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

    n_tr = Xt.shape[0]
    prev_loss = float("inf")
    conv_count = 0
    epoch = -1
    for epoch in range(TORCH_MLP_MAX_EPOCHS):
        model_nn.train()
        perm = torch.randperm(n_tr, device=device)
        el = 0.0; nb = 0
        for start in range(0, n_tr, TORCH_MLP_BATCH):
            idx = perm[start: start + TORCH_MLP_BATCH]
            opt.zero_grad()
            loss = loss_fn(model_nn(Xt[idx]), yt[idx])
            loss.backward(); opt.step()
            el += float(loss.item()); nb += 1
        el /= max(nb, 1)
        if abs(el - prev_loss) < TORCH_MLP_CONV_THRESH:
            conv_count += 1
            if conv_count >= TORCH_MLP_CONV_STEPS:
                break
        else:
            conv_count = 0
        prev_loss = el

    model_nn.eval()
    with torch.no_grad():
        yp_tr = model_nn(Xt).view(-1).cpu().numpy()
        yp_te = model_nn(Xe).view(-1).cpu().numpy()

    return {
        "r2_train":       float(r2_score(y_tr, yp_tr)),
        "r2_test":        float(r2_score(y_te, yp_te)),
        "mae_train":      float(mean_absolute_error(y_tr, yp_tr)),
        "mae_test":       float(mean_absolute_error(y_te, yp_te)),
        "spearman_train": float(spearmanr(y_tr, yp_tr)[0]),
        "spearman_test":  float(spearmanr(y_te, yp_te)[0]),
        "pearson_test":   float(pearsonr(y_te, yp_te)[0]),
        "epochs":         epoch + 1,
    }


# ---------------------------------------------------------------------------
# Results I/O
# ---------------------------------------------------------------------------

def save_results(all_results: dict, out_dir: Path, final: bool = False) -> None:
    latest = out_dir / "results_latest.json"
    with open(latest, "w") as f:
        json.dump(all_results, f, indent=2)
    if final:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        arch = out_dir / f"results_{ts}.json"
        with open(arch, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"[save] archived → {arch}", flush=True)
    print(f"[save] latest  → {latest}", flush=True)


def load_results_resume(out_dir: Path) -> dict:
    latest = out_dir / "results_latest.json"
    if latest.exists():
        with open(latest) as f:
            data = json.load(f)
        print(f"[resume] loaded {len(data)} steps: {list(data.keys())}", flush=True)
        return data
    return {}


# ---------------------------------------------------------------------------
# Drive download & probing
# ---------------------------------------------------------------------------

def download_from_drive(
    step: str,
    remote_folder: str,
    local_root: Path,
    drive_folder_id: str,
    rclone: Path = RCLONE,
) -> None:
    """rclone copy one step from a Drive folder into local_root/step/."""
    dest = local_root / step
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(rclone), "copy",
         f"gdrive:{remote_folder}",
         str(dest),
         f"--drive-root-folder-id={drive_folder_id}",
         "--include=*.pt", "--ignore-existing", "--transfers=2"],
        check=True,
    )


def probe_new_models(
    data: dict,
    patch_keys: list[tuple[str, str]],
) -> tuple[dict, dict]:
    """Probe each key in *patch_keys* on *data*; return (steps_patch, concat_patch)."""
    tr, te, y_tr, y_te = train_test_split(data)
    rgb = data.get(RGB_KEY)
    steps_patch, concat_patch = {}, {}

    for feat_key, label in patch_keys:
        feat = data.get(feat_key)
        if feat is None:
            print(f"    [skip] {label}: key missing", flush=True)
            continue

        t0 = time.time()
        ridge = fit_ridge(feat[tr], y_tr, feat[te], y_te)
        steps_patch[feat_key] = {"label": label, "dim": int(feat.shape[1]), "ridge": ridge}
        print(f"    {label:12s}        R\u00b2={ridge['r2_test']:.4f}  \u03c1={ridge['spearman_test']:.4f}  ({time.time()-t0:.1f}s)", flush=True)

        if rgb is not None:
            X = np.concatenate([feat, rgb], axis=1)
            t0 = time.time()
            r2 = fit_ridge(X[tr], y_tr, X[te], y_te)
            concat_patch[f"{feat_key}__rgb"] = {"label": f"{label} + RGB", "dim": int(X.shape[1]), "ridge": r2}
            print(f"    {label+' + RGB':17s} R\u00b2={r2['r2_test']:.4f}  \u03c1={r2['spearman_test']:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    return steps_patch, concat_patch
