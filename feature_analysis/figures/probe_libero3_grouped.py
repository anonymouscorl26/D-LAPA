"""Leakage-safe grouped evaluation of representations on the libero3 dataset.

Dataset (already on disk):
    <datasets.libero3_features>/*.pt   (configured via conf/paths.yaml)
    legacy fallback (2-shard libero2 subset):
        <legacy_libero2>/z_depth_train_shard0/*.pt

Each .pt contains the keys:
    id, video_id, image, depth_pair                  (lists, len N)
    z_depth_indices  (N, 4) int64
    z_depth_feature  (N, 1024) float32
    feature_model2   (N, 1024) float32
    feature_model4   (N, 1024) float32
    action_vector    (N, 7)   float32
    magnitude        (N,)     float32

Question:
    Under a held-out grouped split by ``video_id`` (no clip leakage), which
    representation best predicts ``magnitude``?

Protocol mirrors the framework defaults used in
``src/lapa_geom/analysis/{linear,mlp}_probe.py``:
    standardize=True, ridge_alpha=10, mlp_hidden_dim=256, mlp_max_iter=500
The split is replaced by ``sklearn.model_selection.GroupShuffleSplit`` with
``groups = video_id`` so no clip appears in both train and test.

Run:
    python3 figures/probe_libero3_grouped.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

# -----------------------------------------------------------------------------
# Constants — match framework defaults
# -----------------------------------------------------------------------------

# Machine-specific paths come from conf/paths.yaml (see conf/paths.yaml.example).
# We load them lazily so the module remains importable on a fresh clone.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))
from lapa_geom.utils.paths import load_paths  # noqa: E402

_PATHS = load_paths()

DATA_DIR = Path(_PATHS["datasets"]["libero3_features"])
# Legacy 2-shard libero2 subset (kept as a fallback only).
_DATA_DIR_FALLBACK = Path(_PATHS["datasets"]["libero2_features"])

TARGET_KEY = "magnitude"
GROUP_KEY = "video_id"
ID_KEY = "id"

# Representations probed in the comprehensive analysis.
#   feature_model2 — finetuned LAPA, trained on post-VQ codebook indices
#   feature_model4 — finetuned LAPA, trained on continuous pre-VQ z_e
# When --lapa is set we also build:
#   lapa_rgb_pre_vq            — VQGAN z_e mean-pooled  (N, 64)
#   lapa_rgb_post_vq_emb       — VQGAN z_q codebook embedding mean-pooled (N, 64)
#   lapa_rgb_post_vq_concat    — VQGAN z_q codebook embeddings concat over 4 quadrants (N, 256)
#   pretrained_lapa_last_mlp   — pretrained LAPA-7B-openx LLaMA-2 last hidden state (N, 4096)
FEATURE_MODES = ("feature_model2", "feature_model4", "z_depth_feature", "z_depth_indices")

DISPLAY_NAMES: dict[str, str] = {
    "z_depth_indices":             "Post-VQ Depth Model        (4@8 1-hot, 32d)",
    "z_depth_feature":             "Pre-VQ Depth Model         (continuous, 1024d)",
    "feature_model2":              "Model 2 Output Features    (1024d)",
    "feature_model4":              "Model 4 Output Features    (1024d)",
    "lapa_rgb_pre_vq":             "LAPA(libero)  RGB pre-VQ   (z_e mean, 64d)",
    "lapa_rgb_post_vq_emb":        "LAPA(libero)  RGB post-VQ  (z_q mean, 64d)",
    "lapa_rgb_post_vq_concat":     "LAPA(libero)  RGB post-VQ  (z_q ×4, 256d)",
    "pretrained_lapa_last_mlp":    "Pretrained LAPA features   (z_rgb, 4096d)",
    "pretrained_lapa_post_vq":     "Pretrained LAPA output     (z_rgb codes ×4, 256d)",
    "laq_openx_features":          "LAQ-OpenX features         (z_rgb, 1024d)",
    "laq_openx_post_vq":           "LAQ-OpenX output           (z_rgb codes ×4, one-hot 32d)",
    "combo_zrgb_model2":           "Pretr.LAPA ⊕ Model2         (5120d)",
    "combo_zrgb_model4":           "Pretr.LAPA ⊕ Model4         (5120d)",
}

# LAPA VQGAN extraction paths (used only when --lapa flag is set)
_LAPA_CKPT    = Path(_PATHS["checkpoints"]["lapa"])
_LIBERO_ROOT  = Path(_PATHS["datasets"]["libero_raw"])
_LAPA_SRC     = Path(_PATHS["checkpoints"]["lapa_src"])
_KNOWN_COLLECTIONS = ("libero_10", "libero_90", "libero_spatial", "libero_object", "libero_goal")
_LAPA_VQGAN_VOCAB     = 8192
_LAPA_VQGAN_GRID_SIDE = 16
_LAPA_POST_VQ_TOKENS  = 4    # compact analysis-level token count (matches z_depth_indices)

VOCAB_SIZE = 8                # codebook size for z_depth_indices (values 0..7)
N_SLOTS = 4                   # per-row token count

TEST_FRAC = 0.2
SEEDS = (42,)                 # Single grouped split — user requested speed.

# Ridge: RIDGE_ALPHA is used only for the shuffle-control sanity check.
# The actual probes use RidgeCV over RIDGE_ALPHAS (GCV-based LOO, very fast).
RIDGE_ALPHA  = 10.0
RIDGE_ALPHAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5)

# PyTorch MLP — mirrors supervisor's architecture (512→Dropout→128→1, Adam).
TORCH_MLP_HIDDEN       = (512, 128)
TORCH_MLP_DROPOUT      = 0.2
TORCH_MLP_LR           = 1e-4
TORCH_MLP_BATCH        = 4096
TORCH_MLP_MAX_EPOCHS   = 1000  # hard cap (≈12 min/probe at 4096-d)
TORCH_MLP_CONV_THRESH  = 5e-5   # |Δloss| < threshold for N consecutive epochs → stop
TORCH_MLP_CONV_STEPS   = 10

STANDARDIZE = True

# VQGAN codebook (8192, 64) — saved by `scripts/extract_vqgan_codebook.py`.
_VQGAN_CODEBOOK_NPY = Path(_PATHS["outputs"]["root"]) / "_vqgan_codebook_embeddings.npy"
# Pretrained LAPA aligned cache built by `scripts/build_pretrained_lapa_cache.py`.
_PRETRAINED_LAPA_CACHE_TEMPLATE = "_pretrained_lapa_cache__libero3__n{N}.npz"


# -----------------------------------------------------------------------------
# Loader
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Shards:
    ids: list[str]
    video_ids: list[str]
    z_depth_indices: np.ndarray   # (N, 4) int64
    z_depth_feature: np.ndarray   # (N, 1024) float32
    feature_model2: np.ndarray    # (N, 1024) float32
    feature_model4: np.ndarray    # (N, 1024) float32
    magnitude: np.ndarray         # (N,) float32

    @property
    def n(self) -> int:
        return len(self.ids)


def load_shards(directory: Path) -> Shards:
    """Concatenate every ``*.pt`` shard in *directory* (sorted by filename)."""
    files = sorted(directory.glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"No .pt shards under {directory}")

    parts: list[dict] = [torch.load(p, map_location="cpu") for p in files]

    required = {
        ID_KEY, GROUP_KEY, "z_depth_indices", "z_depth_feature",
        "feature_model2", "feature_model4", TARGET_KEY,
    }
    for i, obj in enumerate(parts):
        missing = required - set(obj.keys())
        if missing:
            raise KeyError(f"shard {files[i].name} missing keys: {sorted(missing)}")

    # Per-shard length consistency
    for i, obj in enumerate(parts):
        n = len(obj[ID_KEY])
        for k in required:
            v = obj[k]
            length = v.shape[0] if torch.is_tensor(v) else len(v)
            if length != n:
                raise ValueError(
                    f"shard {files[i].name} field {k!r} length {length} != id length {n}"
                )

    def _cat_list(key: str) -> list:
        out: list = []
        for obj in parts:
            out.extend(obj[key])
        return out

    def _cat_tensor(key: str) -> np.ndarray:
        return torch.cat([obj[key] for obj in parts], dim=0).numpy()

    shards = Shards(
        ids=_cat_list(ID_KEY),
        video_ids=_cat_list(GROUP_KEY),
        z_depth_indices=_cat_tensor("z_depth_indices"),
        z_depth_feature=_cat_tensor("z_depth_feature"),
        feature_model2=_cat_tensor("feature_model2"),
        feature_model4=_cat_tensor("feature_model4"),
        magnitude=_cat_tensor(TARGET_KEY),
    )
    print(f"[loader] {len(files)} shards, {shards.n} rows", flush=True)
    return shards


# -----------------------------------------------------------------------------
# Representation handling
# -----------------------------------------------------------------------------

def _one_hot_slots(idx: np.ndarray, vocab_size: int = VOCAB_SIZE) -> np.ndarray:
    """``(N, n_slots) int`` -> ``(N, n_slots * vocab_size) float32`` one-hot.

    Mirrors ``src/lapa_geom/analysis/runner.py::_one_hot_slots`` so that the
    representation here is byte-identical to the framework's post_vq_codes
    handling.
    """
    N, n_slots = idx.shape
    codes = idx.astype(np.int32).clip(0, vocab_size - 1)
    out = np.zeros((N, n_slots * vocab_size), dtype=np.float32)
    for s in range(n_slots):
        out[np.arange(N), s * vocab_size + codes[:, s]] = 1.0
    return out


def get_features(shards: Shards, mode: str) -> np.ndarray:
    if mode == "z_depth_indices":
        if shards.z_depth_indices.shape[1] != N_SLOTS:
            raise ValueError(f"expected {N_SLOTS} slots, got {shards.z_depth_indices.shape[1]}")
        lo, hi = int(shards.z_depth_indices.min()), int(shards.z_depth_indices.max())
        if lo < 0 or hi >= VOCAB_SIZE:
            raise ValueError(f"z_depth_indices out of range [0, {VOCAB_SIZE - 1}]: [{lo}, {hi}]")
        return _one_hot_slots(shards.z_depth_indices)
    if mode == "z_depth_feature":
        return shards.z_depth_feature.astype(np.float32, copy=False)
    if mode == "feature_model2":
        return shards.feature_model2.astype(np.float32, copy=False)
    if mode == "feature_model4":
        return shards.feature_model4.astype(np.float32, copy=False)
    raise KeyError(f"unknown feature mode: {mode}")


# -----------------------------------------------------------------------------
# Probes
# -----------------------------------------------------------------------------

def _fit_eval(
    model,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    standardize: bool,
) -> dict:
    if standardize:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)
    model.fit(X_tr, y_tr)
    yp_tr = model.predict(X_tr)
    yp_te = model.predict(X_te)
    return {
        "r2_train": float(r2_score(y_tr, yp_tr)),
        "r2_test": float(r2_score(y_te, yp_te)),
        "mae_train": float(mean_absolute_error(y_tr, yp_tr)),
        "mae_test": float(mean_absolute_error(y_te, yp_te)),
    }


def _fit_eval_torch_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    standardize: bool,
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
) -> tuple[dict, float, np.ndarray, np.ndarray]:
    """GPU closed-form Ridge with leave-one-out CV alpha selection.

    Solves ``w = (XᵀX + αI)⁻¹ Xᵀy`` on GPU once via SVD; alpha selection is
    done by efficient leave-one-out (Generalized-CV) using the SVD spectrum
    \u2014 mathematically equivalent to ``sklearn.linear_model.RidgeCV(gcv)``
    but executed in PyTorch (no sklearn).

    Returns
    -------
    metrics      : {r2_train, r2_test, mae_train, mae_test}
    alpha_chosen : best alpha (float)
    yp_tr        : (n_train,) predictions on the train set
    yp_te        : (n_test,)  predictions on the test set
    """
    import torch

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

    # Thin SVD: X = U S Vᵀ.   For each alpha,
    #   ŷ_train = U diag(s²/(s²+α)) Uᵀ y    \u2192 GCV residual via leverage trace.
    U, S, Vh = torch.linalg.svd(Xt, full_matrices=False)
    Uty = U.T @ yt
    n   = Xt.shape[0]
    s2  = S * S
    best_alpha = None
    best_score = float("inf")
    for a in alphas:
        d_inv = 1.0 / (s2 + float(a))                        # (k,)
        # Predictions on train: ŷ = U diag(s²/(s²+a)) Uᵀy
        yp = U @ ((s2 * d_inv).view(-1, 1) * Uty)
        resid = (yt - yp).view(-1)
        rss = float((resid * resid).mean().item())
        # GCV trace: tr(H)/n = (1/n) Σ s²/(s²+a)
        tr_over_n = float((s2 * d_inv).sum().item()) / float(n)
        denom = (1.0 - tr_over_n) ** 2 + 1e-30
        gcv = rss / denom
        if gcv < best_score:
            best_score = gcv
            best_alpha = float(a)

    # Refit at chosen alpha and produce predictions.
    a = best_alpha
    d_inv = 1.0 / (s2 + a)
    coef = Vh.T @ ((S * d_inv).view(-1, 1) * Uty)  # (d, 1) in standardized space
    yp_tr_t = (Xt @ coef).view(-1) + y_mean
    yp_te_t = (Xe @ coef).view(-1) + y_mean
    yp_tr = yp_tr_t.cpu().numpy()
    yp_te = yp_te_t.cpu().numpy()

    return (
        {
            "r2_train":  float(r2_score(y_tr, yp_tr)),
            "r2_test":   float(r2_score(y_te, yp_te)),
            "mae_train": float(mean_absolute_error(y_tr, yp_tr)),
            "mae_test":  float(mean_absolute_error(y_te, yp_te)),
        },
        best_alpha,
        yp_tr,
        yp_te,
    )


def _baseline_metrics(y_tr: np.ndarray, y_te: np.ndarray) -> dict:
    yhat_tr = np.full_like(y_tr, y_tr.mean())
    yhat_te = np.full_like(y_te, y_tr.mean())
    return {
        "r2_train": float(r2_score(y_tr, yhat_tr)),
        "r2_test": float(r2_score(y_te, yhat_te)),
        "mae_train": float(mean_absolute_error(y_tr, yhat_tr)),
        "mae_test": float(mean_absolute_error(y_te, yhat_te)),
    }


def _fit_eval_torch_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    standardize: bool,
    seed: int = 42,
) -> dict:
    """PyTorch MLP probe matching the supervisor's architecture.

    Architecture: input \u2192 512 \u2192 ReLU \u2192 Dropout(0.2) \u2192 128 \u2192 ReLU \u2192 1
    Optimizer: Adam(lr=TORCH_MLP_LR); batch size TORCH_MLP_BATCH.
    Convergence: stops when |Δtrain_loss| < TORCH_MLP_CONV_THRESH for
    TORCH_MLP_CONV_STEPS consecutive epochs, or TORCH_MLP_MAX_EPOCHS reached.
    """
    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if standardize:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
        X_te_s = scaler.transform(X_te).astype(np.float32)
    else:
        X_tr_s = X_tr.astype(np.float32)
        X_te_s = X_te.astype(np.float32)

    torch.manual_seed(seed)
    input_dim = X_tr_s.shape[1]

    # Build network dynamically from TORCH_MLP_HIDDEN:
    # Dropout is inserted after every hidden layer except the last.
    layers: list[nn.Module] = []
    prev = input_dim
    for i, h in enumerate(TORCH_MLP_HIDDEN):
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        if i < len(TORCH_MLP_HIDDEN) - 1:
            layers.append(nn.Dropout(TORCH_MLP_DROPOUT))
        prev = h
    layers.append(nn.Linear(prev, 1))

    model = nn.Sequential(*layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=TORCH_MLP_LR)
    criterion = nn.MSELoss()

    X_tr_t = torch.from_numpy(X_tr_s).to(device)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).view(-1, 1).to(device)
    dataset = torch.utils.data.TensorDataset(X_tr_t, y_tr_t)
    loader  = torch.utils.data.DataLoader(
        dataset, batch_size=TORCH_MLP_BATCH, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    prev_loss = float("inf")
    stable    = 0
    epoch     = 0
    for epoch in range(1, TORCH_MLP_MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            opt.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(loader)
        diff   = abs(prev_loss - avg_loss)
        stable = stable + 1 if diff < TORCH_MLP_CONV_THRESH else 0
        prev_loss = avg_loss
        if epoch % 50 == 0:
            print(f"    [mlp epoch {epoch}] loss={avg_loss:.6f}  stable={stable}/{TORCH_MLP_CONV_STEPS}",
                  flush=True)
        if stable >= TORCH_MLP_CONV_STEPS:
            print(f"    [mlp] converged at epoch {epoch} (loss={avg_loss:.6f})", flush=True)
            break

    model.eval()
    X_te_t = torch.from_numpy(X_te_s).to(device)
    with torch.no_grad():
        yp_tr = model(X_tr_t).cpu().numpy().flatten()
        yp_te = model(X_te_t).cpu().numpy().flatten()

    return {
        "r2_train":  float(r2_score(y_tr, yp_tr)),
        "r2_test":   float(r2_score(y_te, yp_te)),
        "mae_train": float(mean_absolute_error(y_tr, yp_tr)),
        "mae_test":  float(mean_absolute_error(y_te, yp_te)),
        "epochs":    epoch,
        "_yp_tr":    yp_tr,
        "_yp_te":    yp_te,
    }


# -----------------------------------------------------------------------------
# Sanity checks
# -----------------------------------------------------------------------------

def sanity_checks(shards: Shards) -> dict:
    out: dict = {}

    # 1. Loader sanity
    out["n_rows"] = shards.n

    # 2. Alignment sanity
    assert len(shards.ids) == shards.n
    assert len(shards.video_ids) == shards.n
    for arr_name in ("z_depth_indices", "z_depth_feature", "feature_model2",
                     "feature_model4", "magnitude"):
        arr = getattr(shards, arr_name)
        assert arr.shape[0] == shards.n, f"{arr_name} length mismatch"
    out["alignment_ok"] = True

    # 3. Token range
    lo, hi = int(shards.z_depth_indices.min()), int(shards.z_depth_indices.max())
    assert 0 <= lo and hi <= VOCAB_SIZE - 1, f"token range [{lo}, {hi}] outside [0, 7]"
    out["token_range"] = [lo, hi]

    # 4. one-hot expansion correct shape & sum=N_SLOTS per row
    oh = _one_hot_slots(shards.z_depth_indices[:64])
    assert oh.shape == (64, N_SLOTS * VOCAB_SIZE)
    assert (oh.sum(axis=1) == N_SLOTS).all(), "one-hot row sum incorrect"
    out["one_hot_shape"] = list(oh.shape)

    # 5. Group cardinality
    n_videos = len(set(shards.video_ids))
    out["n_unique_videos"] = n_videos
    out["mean_rows_per_video"] = shards.n / max(n_videos, 1)

    print(f"[sanity] {out}", flush=True)
    return out


# -----------------------------------------------------------------------------
# LAPA VQGAN RGB feature extraction
# -----------------------------------------------------------------------------

def _parse_shard_id(video_id: str, row_id: str, libero_root: Path) -> tuple[Path, str, int]:
    """Map a shard (video_id, row_id) pair to (hdf5_path, demo_key, frame_idx).

    video_id format: ``{collection}_{task_stem}_demo_demo_{demo_idx}``
    row_id   format: ``{video_id}_{frame_idx:06d}``
    HDF5 path:       ``{libero_root}/{collection}/{task_stem}_demo.hdf5``
    """
    frame_idx = int(row_id.rsplit("_", 1)[-1])
    marker = "_demo_demo_"
    pos = video_id.rfind(marker)
    if pos < 0:
        raise ValueError(f"Cannot find {marker!r} in video_id: {video_id!r}")
    prefix        = video_id[:pos]               # e.g. 'libero_10_KITCHEN_..._it'
    demo_idx_str  = video_id[pos + len(marker):]  # e.g. '0'
    for coll in _KNOWN_COLLECTIONS:
        if prefix.startswith(coll + "_"):
            task_stem = prefix[len(coll) + 1:]
            hdf5_path = libero_root / coll / f"{task_stem}_demo.hdf5"
            return hdf5_path, f"demo_{demo_idx_str}", frame_idx
    raise ValueError(f"Unknown collection in video_id: {video_id!r}")


def _bag_of_codes(indices: np.ndarray, vocab_size: int = _LAPA_VQGAN_VOCAB) -> np.ndarray:
    """(N, H, W) int → (N, vocab_size) normalized frequency histogram.

    NOTE: superseded by the compact 4-token representation produced by
    ``_lapa_runner._reduce_codes_to_4tokens``; kept only for diagnostics.
    """
    N, H, W = indices.shape
    flat = indices.reshape(N, -1).astype(np.int32)
    out = np.vstack(
        [np.bincount(flat[i], minlength=vocab_size) for i in range(N)]
    ).astype(np.float32)
    return out / (H * W)


def _extract_lapa_rgb_features(
    shards: Shards,
    lapa_ckpt: Path = _LAPA_CKPT,
    libero_root: Path = _LIBERO_ROOT,
    batch_size: int = 32,
    cache_path: Path | None = None,
    shard_k: int = 0,
    shard_n: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract LAPA VQGAN pre-VQ continuous latent and post-VQ compact codes.

    When ``shard_n > 1``, only the ``shard_k``-th of ``shard_n`` equal-size
    slices of ``records`` (sorted for sequential HDF5 I/O) is extracted; the
    other rows remain zero in the returned arrays.  This lets us run
    ``shard_n`` independent processes (one per GPU) and merge the partial
    results afterwards — see ``_extract_lapa_rgb_features_multi_gpu``.

    Returns
    -------
    pre_vq   : (N, 64) float32   — mean-pooled z_e (continuous, before codebook)
    codes_4  : (N, 4)  int32     — 4 codebook indices in [0, 8192) per sample.
    """
    import h5py  # noqa: PLC0415

    if cache_path is not None and cache_path.exists():
        print(f"[lapa_rgb] loading cached features from {cache_path}", flush=True)
        cached = np.load(cache_path)
        # Backward-compat: older caches stored raw 16×16 indices under 'indices'.
        if "codes_4" in cached.files:
            return cached["pre_vq"], cached["codes_4"]
        # Reduce on the fly from old cache.
        from lapa_geom.features._lapa_runner import _reduce_codes_to_4tokens  # noqa: PLC0415
        idx16 = cached["indices"]
        codes_4 = np.stack(
            [_reduce_codes_to_4tokens(idx16[i].astype(np.int64)) for i in range(idx16.shape[0])]
        ).astype(np.int32)
        return cached["pre_vq"], codes_4

    import sys  # noqa: PLC0415
    import jax  # noqa: PLC0415
    from PIL import Image as PILImage  # noqa: PLC0415
    if str(_LAPA_SRC) not in sys.path:
        sys.path.insert(0, str(_LAPA_SRC))
    from lapa_geom.features._lapa_runner import (  # noqa: PLC0415
        _reduce_codes_to_4tokens,
        build_vqgan_only_inference,
    )

    print("[lapa_rgb] loading VQGAN ...", flush=True)
    model   = build_vqgan_only_inference(lapa_ckpt)
    sampler = model.model

    N = shards.n
    pre_vq_out  = np.zeros((N, 64), dtype=np.float32)
    codes_4_out = np.zeros((N, _LAPA_POST_VQ_TOKENS), dtype=np.int32)

    # Parse all row IDs → (hdf5_path, demo_key, frame_idx, original_row_idx)
    records: list[tuple[Path, str, int, int]] = [
        (*_parse_shard_id(vid, rid, libero_root), i)
        for i, (vid, rid) in enumerate(zip(shards.video_ids, shards.ids))
    ]
    # Sort by file then demo then frame for sequential HDF5 reads
    records.sort(key=lambda r: (str(r[0]), r[1], r[2]))

    # Restrict to this shard's slice for multi-GPU parallel extraction.
    if shard_n > 1:
        records = records[shard_k::shard_n]
        print(f"[lapa_rgb shard {shard_k}/{shard_n}] handling {len(records)} of {N} records", flush=True)

    current_file: tuple[Path, object] | None = None
    batch_pil:  list   = []
    batch_orig: list[int] = []

    def _flush() -> None:
        if not batch_pil:
            return
        vision = sampler._process_frame(batch_pil)
        z_e    = jax.device_get(sampler._encode_continuous_vision(batch_pil))  # (B,16,16,64)
        _z_q, codes = sampler.vqgan.encode(vision)
        codes  = jax.device_get(codes).astype(np.int64)                         # (B,16,16)
        for j, orig_i in enumerate(batch_orig):
            pre_vq_out[orig_i]  = z_e[j].mean(axis=(0, 1))
            codes_4_out[orig_i] = _reduce_codes_to_4tokens(codes[j])
        batch_pil.clear()
        batch_orig.clear()

    for n_done, (hdf5_path, demo_key, frame_idx, orig_i) in enumerate(records):
        if current_file is None or current_file[0] != hdf5_path:
            if current_file is not None:
                current_file[1].close()
            current_file = (hdf5_path, h5py.File(hdf5_path, "r"))
        rgb = current_file[1]["data"][demo_key]["obs"]["agentview_rgb"][frame_idx]
        batch_pil.append(PILImage.fromarray(rgb))
        batch_orig.append(orig_i)
        if len(batch_pil) >= batch_size:
            _flush()
        if (n_done + 1) % 2000 == 0:
            tag = f"shard {shard_k}/{shard_n} " if shard_n > 1 else ""
            print(f"[lapa_rgb {tag}] {n_done + 1}/{len(records)} frames extracted", flush=True)

    _flush()
    if current_file is not None:
        current_file[1].close()

    # Mark which rows this shard is responsible for so the orchestrator
    # can merge partial results without ambiguity.
    handled_mask = np.zeros(N, dtype=bool)
    for _hpath, _demo, _frame, orig_i in records:
        handled_mask[orig_i] = True

    if cache_path is not None:
        np.savez(
            cache_path,
            pre_vq=pre_vq_out,
            codes_4=codes_4_out,
            handled_mask=handled_mask,
        )
        print(f"[lapa_rgb] cached → {cache_path}", flush=True)

    return pre_vq_out, codes_4_out


def _extract_lapa_rgb_features_multi_gpu(
    shards: Shards,
    cache_path: Path,
    gpus: list[int],
    repo_root: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel multi-GPU LAPA VQGAN extraction.

    Spawns one subprocess per entry in ``gpus``, each pinned to a different
    ``CUDA_VISIBLE_DEVICES`` and handling 1/N of the (sorted) records.  Each
    subprocess writes a partial ``.npz`` to ``cache_path.with_suffix('.partK.npz')``.
    On completion we merge the partials by combining ``handled_mask`` slices
    into the final cache file.

    Verbose progress: each subprocess emits its own ``[lapa_rgb shard k/N]``
    progress lines into a per-shard log under ``/tmp``; the master tails them
    while waiting.
    """
    import subprocess  # noqa: PLC0415

    n = len(gpus)
    print(f"[lapa_rgb ×{n}] launching parallel extraction on GPUs {gpus}", flush=True)
    partial_paths = [cache_path.with_suffix(f".part{k}of{n}.npz") for k in range(n)]
    log_paths     = [Path(f"/tmp/lapa_extract_shard_{k}of{n}.log") for k in range(n)]

    # Skip subprocesses whose partial cache already exists (idempotent restart).
    procs: list[tuple[int, subprocess.Popen, Path]] = []
    for k, gpu in enumerate(gpus):
        if partial_paths[k].exists():
            print(f"[lapa_rgb ×{n}] shard {k} cache already exists → skipping launch", flush=True)
            continue
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONPATH"] = f"{repo_root}/src:{_LAPA_SRC}:" + env.get("PYTHONPATH", "")
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--lapa-extract-shard", f"{k}/{n}",
            "--lapa-extract-out", str(partial_paths[k]),
        ]
        log_f = log_paths[k].open("w")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((k, proc, log_paths[k]))
        print(f"[lapa_rgb ×{n}] shard {k}: GPU={gpu} pid={proc.pid} log={log_paths[k]}", flush=True)

    # Poll — print last progress line of each shard every 30s.
    if procs:
        t_start = time.time()
        while any(p.poll() is None for _k, p, _l in procs):
            time.sleep(30)
            elapsed = int(time.time() - t_start)
            print(f"[lapa_rgb ×{n}] elapsed={elapsed}s — progress:", flush=True)
            for k, proc, log in procs:
                state = "running" if proc.poll() is None else f"exit={proc.returncode}"
                try:
                    last = [ln for ln in log.read_text().splitlines() if "frames extracted" in ln]
                    last_line = last[-1] if last else "(no progress yet)"
                except Exception:
                    last_line = "(log unreadable)"
                print(f"  shard {k} [{state}]: {last_line}", flush=True)
        for k, proc, log in procs:
            if proc.returncode != 0:
                print(f"[lapa_rgb ×{n}] shard {k} FAILED — last 30 lines of {log}:", flush=True)
                print("\n".join(log.read_text().splitlines()[-30:]), flush=True)
                raise RuntimeError(f"LAPA extraction shard {k} failed (exit={proc.returncode})")

    # Merge partials.
    print(f"[lapa_rgb ×{n}] merging {n} partials → {cache_path}", flush=True)
    N = shards.n
    pre_vq_full  = np.zeros((N, 64), dtype=np.float32)
    codes_4_full = np.zeros((N, _LAPA_POST_VQ_TOKENS), dtype=np.int32)
    seen = np.zeros(N, dtype=bool)
    for k, p in enumerate(partial_paths):
        d = np.load(p)
        mask = d["handled_mask"]
        pre_vq_full[mask]  = d["pre_vq"][mask]
        codes_4_full[mask] = d["codes_4"][mask]
        overlap = (seen & mask).sum()
        if overlap:
            raise RuntimeError(f"partial {k} overlaps {overlap} rows already covered")
        seen |= mask
        print(f"  merged shard {k}: handled={int(mask.sum())} rows", flush=True)
    if not seen.all():
        missing = int((~seen).sum())
        raise RuntimeError(f"merge incomplete: {missing} rows not covered by any shard")

    np.savez(cache_path, pre_vq=pre_vq_full, codes_4=codes_4_full)
    print(f"[lapa_rgb ×{n}] merged cache → {cache_path}", flush=True)
    return pre_vq_full, codes_4_full


def _shuffle_control(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int
) -> dict:
    """Shuffle y globally and run a Ridge probe under the same grouped split.

    A correct, leakage-free pipeline should give r2_test ≈ 0.
    """
    rng = np.random.default_rng(seed)
    y_shuf = rng.permutation(y)
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_FRAC, random_state=seed)
    tr, te = next(splitter.split(X, y_shuf, groups))
    metrics = _fit_eval(
        Ridge(alpha=RIDGE_ALPHA),
        X[tr], y_shuf[tr], X[te], y_shuf[te], STANDARDIZE,
    )
    return metrics


# -----------------------------------------------------------------------------
# Main experiment
# -----------------------------------------------------------------------------

def run_grouped_evaluation(shards: Shards, extra_feats: dict | None = None,
                            run_mlp: bool = True) -> dict:
    y = shards.magnitude.astype(np.float64)
    groups = np.asarray(shards.video_ids)

    # Pre-build feature matrices once (memory: 4 * 16384 * up to 1024 * 4B ≈ 256 MB).
    feats = {mode: get_features(shards, mode) for mode in FEATURE_MODES}
    if extra_feats:
        feats.update(extra_feats)  # inject lapa_rgb_* without touching core loop
    all_modes = list(feats.keys())
    for mode, X in feats.items():
        print(f"[feat] {mode}: shape={X.shape}, dtype={X.dtype}", flush=True)

    rows: list[dict] = []
    preds_store: dict[str, dict] = {}  # mode → {ridge: yp_te, mlp: yp_te, ridge_alpha: α}
    test_indices_store: dict[int, np.ndarray] = {}
    test_y_store: dict[int, np.ndarray] = {}

    for seed in SEEDS:
        splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_FRAC, random_state=seed)
        tr_idx, te_idx = next(splitter.split(np.zeros(shards.n), y, groups))
        tr_groups = set(groups[tr_idx])
        te_groups = set(groups[te_idx])
        overlap = tr_groups & te_groups
        assert not overlap, f"video leakage: {len(overlap)} videos in both splits"

        split_meta = {
            "split_seed": seed,
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "n_train_videos": len(tr_groups),
            "n_test_videos": len(te_groups),
            "n_video_overlap": 0,
        }
        print(f"[split seed={seed}] {split_meta}", flush=True)

        y_tr, y_te = y[tr_idx], y[te_idx]
        test_indices_store[seed] = te_idx
        test_y_store[seed] = y_te

        # Baseline (target-only; same for every feature mode)
        bl = _baseline_metrics(y_tr, y_te)
        rows.append({
            "feature_mode": "<baseline_mean>",
            "model_type": "baseline_mean",
            **split_meta,
            "feature_dim": 0,
            **bl,
        })

        for mode, X in feats.items():
            X_tr, X_te = X[tr_idx], X[te_idx]

            # ------ Torch closed-form Ridge with GCV alpha selection ------
            t0 = time.time()
            ridge_metrics, alpha_chosen, ridge_yp_tr, ridge_yp_te = _fit_eval_torch_ridge(
                X_tr, y_tr, X_te, y_te, STANDARDIZE, alphas=RIDGE_ALPHAS,
            )
            t_ridge = time.time() - t0
            rows.append({
                "feature_mode": mode,
                "model_type": "ridge",
                **split_meta,
                "feature_dim": int(X.shape[1]),
                **ridge_metrics,
                "ridge_alpha_chosen": float(alpha_chosen),
                "fit_seconds": round(t_ridge, 3),
            })

            # ------ PyTorch MLP (512→Dropout→128→1, Adam, convergence stop) ------
            if run_mlp:
                t0 = time.time()
                mlp_metrics = _fit_eval_torch_mlp(X_tr, y_tr, X_te, y_te, STANDARDIZE, seed=seed)
                t_mlp = time.time() - t0
                mlp_yp_tr = mlp_metrics.pop("_yp_tr")
                mlp_yp_te = mlp_metrics.pop("_yp_te")
                rows.append({
                    "feature_mode": mode,
                    "model_type": "mlp",
                    **split_meta,
                    "feature_dim": int(X.shape[1]),
                    **{k: v for k, v in mlp_metrics.items() if k != "epochs"},
                    "mlp_epochs": mlp_metrics["epochs"],
                    "fit_seconds": round(t_mlp, 3),
                })
            else:
                mlp_metrics = None
                mlp_yp_te = None
                t_mlp = 0.0

            # Stash predictions for figure scripts (per-mode .npz on test set).
            preds_store.setdefault(mode, {})
            preds_store[mode]["ridge"] = ridge_yp_te
            if mlp_yp_te is not None:
                preds_store[mode]["mlp"] = mlp_yp_te
            preds_store[mode]["ridge_alpha"] = float(alpha_chosen)

            label = DISPLAY_NAMES.get(mode, mode)
            mlp_str = (f"   mlp(ep={mlp_metrics['epochs']}) r2_te={mlp_metrics['r2_test']:+.4f} "
                       f"mae_te={mlp_metrics['mae_test']:.4f}") if mlp_metrics else "   [mlp skipped]"
            print(
                f"  {label:48s}  ridge(α={alpha_chosen:.3g}) r2_te={ridge_metrics['r2_test']:+.4f} "
                f"mae_te={ridge_metrics['mae_test']:.4f}{mlp_str}",
                flush=True,
            )

    # Per-mode aggregation across seeds
    summary: dict = {}
    for mode in all_modes:
        summary[mode] = {}
        for mt in ("ridge", "mlp"):
            sel = [r for r in rows if r["feature_mode"] == mode and r["model_type"] == mt]
            r2 = np.array([r["r2_test"] for r in sel], dtype=np.float64)
            mae = np.array([r["mae_test"] for r in sel], dtype=np.float64)
            summary[mode][mt] = {
                "r2_test_mean": float(r2.mean()),
                "r2_test_std": float(r2.std(ddof=0)),
                "mae_test_mean": float(mae.mean()),
                "mae_test_std": float(mae.std(ddof=0)),
                "n_seeds": int(len(sel)),
            }
    bl_rows = [r for r in rows if r["model_type"] == "baseline_mean"]
    summary["<baseline_mean>"] = {
        "r2_test_mean": float(np.mean([r["r2_test"] for r in bl_rows])),
        "mae_test_mean": float(np.mean([r["mae_test"] for r in bl_rows])),
        "n_seeds": len(bl_rows),
    }
    return {
        "rows": rows,
        "summary": summary,
        "feats_meta": {m: list(X.shape) for m, X in feats.items()},
        "all_modes": all_modes,
        "preds_store": preds_store,
        "test_indices": test_indices_store,
        "test_y": test_y_store,
    }


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

def _write_csv(rows: list[dict], path: Path) -> None:
    import csv
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _parse_cli_arg(flag: str, default: str | None = None) -> str | None:
    """Tiny CLI helper — returns the value following ``flag`` in ``sys.argv``."""
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def main():
    repo_root = Path(__file__).resolve().parent.parent

    # ------------------------------------------------------------------
    # Sub-mode: extract a single shard for the multi-GPU orchestrator.
    # Triggered by ``--lapa-extract-shard K/N --lapa-extract-out PATH``.
    # ------------------------------------------------------------------
    if "--lapa-extract-shard" in sys.argv:
        spec = _parse_cli_arg("--lapa-extract-shard")
        out  = _parse_cli_arg("--lapa-extract-out")
        if spec is None or out is None:
            raise SystemExit("--lapa-extract-shard K/N and --lapa-extract-out PATH are required together")
        k_str, n_str = spec.split("/")
        shard_k, shard_n = int(k_str), int(n_str)
        data_dir = DATA_DIR if DATA_DIR.exists() and any(DATA_DIR.glob("*.pt")) else _DATA_DIR_FALLBACK
        print(f"[extract-shard] data_dir={data_dir} shard={shard_k}/{shard_n} out={out}", flush=True)
        shards = load_shards(data_dir)
        _extract_lapa_rgb_features(
            shards, cache_path=Path(out), shard_k=shard_k, shard_n=shard_n,
        )
        print(f"[extract-shard] done: shard {shard_k}/{shard_n}", flush=True)
        return

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = repo_root / "outputs" / f"libero3_grouped_probe_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --data-dir overrides the configured libero3 directory (used by the CLI).
    _override = _parse_cli_arg("--data-dir")
    data_dir_primary = Path(_override) if _override else DATA_DIR
    # Allow falling back to the smaller libero2 subset if the primary isn't there yet.
    data_dir = data_dir_primary if data_dir_primary.exists() and any(data_dir_primary.glob("*.pt")) else _DATA_DIR_FALLBACK
    print(f"[main] data_dir = {data_dir}  ({'libero3 primary' if data_dir == data_dir_primary else 'libero2 fallback (legacy subset)'})", flush=True)

    shards = load_shards(data_dir)
    sanity = sanity_checks(shards)

    # Shuffle control on a small representative feature mode (feature_model4).
    print("[control] running shuffle control with feature_model4 ...", flush=True)
    sc = _shuffle_control(
        get_features(shards, "feature_model4"),
        shards.magnitude.astype(np.float64),
        np.asarray(shards.video_ids),
        seed=42,
    )
    print(f"[control] shuffled-y ridge r2_test = {sc['r2_test']:+.4f} (expect ≈ 0)", flush=True)
    if sc["r2_test"] > 0.05:
        print("[control] WARNING: shuffle control r2_test > 0.05 — investigate leakage.", flush=True)

    # LAPA RGB VQGAN features (pre-VQ z_e and post-VQ compact 4-token codes).
    # Cache key is derived from the data dir so libero2 and libero3 don't collide.
    extra_feats: dict | None = None
    lapa_post_vq_codes: np.ndarray | None = None
    if _LAPA_CKPT.exists() and _LIBERO_ROOT.exists() and "--lapa" in sys.argv:
        cache_tag  = data_dir.name
        cache_path = repo_root / "outputs" / f"_lapa_rgb_cache__{cache_tag}__n{shards.n}.npz"
        print(f"[lapa_rgb] cache_path = {cache_path}", flush=True)

        gpus_arg = _parse_cli_arg("--lapa-gpus")  # e.g. "0,2,3"
        if cache_path.exists():
            print(f"[lapa_rgb] reusing cached features from {cache_path}", flush=True)
            d = np.load(cache_path)
            lapa_pre_vq, lapa_post_vq_codes = d["pre_vq"], d["codes_4"]
        elif gpus_arg:
            gpus = [int(g) for g in gpus_arg.split(",") if g.strip()]
            lapa_pre_vq, lapa_post_vq_codes = _extract_lapa_rgb_features_multi_gpu(
                shards, cache_path=cache_path, gpus=gpus, repo_root=repo_root,
            )
        else:
            lapa_pre_vq, lapa_post_vq_codes = _extract_lapa_rgb_features(
                shards, cache_path=cache_path,
            )

        # ------------------------------------------------------------------
        # Improved post-VQ representation: instead of treating the 4 codebook
        # indices as ordinal numbers (a poor lower bound), look up each code
        # in the (8192, 64) VQGAN codebook and use the resulting embeddings.
        #     mean   : (N, 64)   z_q codebook embedding mean-pooled (4 quadrants)
        #     concat : (N, 256)  z_q codebook embeddings concatenated (preserves spatial layout)
        # The codebook is the same 'embeddings' parameter used by VQGAN's straight-
        # through quantizer, so this is the *true* post-quantization representation.
        # ------------------------------------------------------------------
        if not _VQGAN_CODEBOOK_NPY.exists():
            raise SystemExit(
                f"[lapa_rgb] expected VQGAN codebook at {_VQGAN_CODEBOOK_NPY}; "
                f"run scripts/extract_vqgan_codebook.py to create it"
            )
        codebook = np.load(_VQGAN_CODEBOOK_NPY)  # (8192, 64) float32
        assert codebook.shape == (_LAPA_VQGAN_VOCAB, 64), f"codebook shape {codebook.shape}"
        emb4 = codebook[lapa_post_vq_codes.astype(np.int64)]              # (N, 4, 64)
        lapa_post_vq_emb_mean   = emb4.mean(axis=1).astype(np.float32)     # (N, 64)
        lapa_post_vq_emb_concat = emb4.reshape(emb4.shape[0], -1).astype(np.float32)  # (N, 256)
        print(f"[lapa_rgb] codebook lookup: post_vq_emb_mean={lapa_post_vq_emb_mean.shape}, "
              f"post_vq_emb_concat={lapa_post_vq_emb_concat.shape}", flush=True)

        extra_feats = {
            "lapa_rgb_pre_vq":          lapa_pre_vq,
            "lapa_rgb_post_vq_emb":     lapa_post_vq_emb_mean,
            "lapa_rgb_post_vq_concat":  lapa_post_vq_emb_concat,
        }
        np.save(out_dir / "lapa_rgb_post_vq_codes.npy", lapa_post_vq_codes)

        # ------------------------------------------------------------------
        # Pretrained LAPA features (304504 rows, 4096-d): the LLaMA-2 hidden
        # state immediately preceding the action delta_head — the pretrained
        # equivalent of `extract_mlp_last`.  Aligned to libero3 row order by
        # `scripts/build_pretrained_lapa_cache.py`.
        # ------------------------------------------------------------------
        pretrained_cache = repo_root / "outputs" / _PRETRAINED_LAPA_CACHE_TEMPLATE.format(N=shards.n)
        if pretrained_cache.exists():
            d_pre = np.load(pretrained_cache, allow_pickle=True)
            assert d_pre["last_mlp"].shape[0] == shards.n, "pretrained cache row mismatch"
            zrgb_features = d_pre["last_mlp"].astype(np.float32, copy=False)
            extra_feats["pretrained_lapa_last_mlp"] = zrgb_features
            # post-VQ codes → codebook embed concat (vocab 8192, 4 slots → 256d)
            post_vq_idx = d_pre["post_vq_idx"].astype(np.int64, copy=False)  # (N, 4)
            assert post_vq_idx.shape[1] == 4, f"unexpected post_vq_idx shape {post_vq_idx.shape}"
            emb4_pre = codebook[post_vq_idx]                        # (N, 4, 64)
            extra_feats["pretrained_lapa_post_vq"] = emb4_pre.reshape(emb4_pre.shape[0], -1).astype(np.float32)
            print(f"[pretrained_lapa] loaded features={zrgb_features.shape} "
                  f"post_vq_concat={extra_feats['pretrained_lapa_post_vq'].shape} "
                  f"from {pretrained_cache.name}", flush=True)
        else:
            print(f"[pretrained_lapa] WARN: cache {pretrained_cache} not found; "
                  f"run scripts/build_pretrained_lapa_cache.py", flush=True)

        # ------------------------------------------------------------------
        # LAQ-OpenX features (alternate pretrained checkpoint).  Built by
        # scripts/build_laq_openx_cache.py from Drive folder
        # 1gJS3o_3XrxRFWNDzxPuvgoOrVtN0t4Rw (z_rgb_train_shard0_stage1).
        # ------------------------------------------------------------------
        laq_openx_cache = repo_root / "outputs" / f"_laq_openx_cache__libero3__n{shards.n}.npz"
        if laq_openx_cache.exists():
            d_lo = np.load(laq_openx_cache, allow_pickle=True)
            assert d_lo["features"].shape[0] == shards.n, "LAQ-OpenX cache row mismatch"
            extra_feats["laq_openx_features"] = d_lo["features"].astype(np.float32, copy=False)
            lo_idx = d_lo["indices"].astype(np.int64, copy=False)  # (N, 4) values in [0,7]
            # LAQ-OpenX uses a small 4x8 codebook; we don't have its embedding
            # weights, so represent post-VQ as a 4x8=32d one-hot concat.
            n_lo, K_lo = lo_idx.shape
            CB_lo = int(lo_idx.max()) + 1  # 8
            onehot = np.zeros((n_lo, K_lo, CB_lo), dtype=np.float32)
            for k in range(K_lo):
                onehot[np.arange(n_lo), k, lo_idx[:, k]] = 1.0
            extra_feats["laq_openx_post_vq"] = onehot.reshape(n_lo, K_lo * CB_lo)
            print(f"[laq_openx] loaded features={d_lo['features'].shape} "
                  f"post_vq_onehot={extra_feats['laq_openx_post_vq'].shape}", flush=True)
        else:
            print(f"[laq_openx] WARN: cache {laq_openx_cache} not found; build it to enable LAQ-OpenX modes", flush=True)

        # ------------------------------------------------------------------
        # Combined modes: pretrained LAPA features ⊕ finetuned model output.
        # Built lazily here so we don't carry copies around outside the dict.
        # ------------------------------------------------------------------
        if "pretrained_lapa_last_mlp" in extra_feats:
            shards_fm2 = get_features(shards, "feature_model2")  # cached after first call
            shards_fm4 = get_features(shards, "feature_model4")
            extra_feats["combo_zrgb_model2"] = np.concatenate(
                [extra_feats["pretrained_lapa_last_mlp"], shards_fm2], axis=1).astype(np.float32, copy=False)
            extra_feats["combo_zrgb_model4"] = np.concatenate(
                [extra_feats["pretrained_lapa_last_mlp"], shards_fm4], axis=1).astype(np.float32, copy=False)
            print(f"[combo] combo_zrgb_model2={extra_feats['combo_zrgb_model2'].shape}  "
                  f"combo_zrgb_model4={extra_feats['combo_zrgb_model4'].shape}", flush=True)

    # Main experiment
    print(f"[main] running grouped evaluation — seeds={list(SEEDS)}, ridge_αs={list(RIDGE_ALPHAS)}, "
          f"torch_mlp={TORCH_MLP_HIDDEN} dropout={TORCH_MLP_DROPOUT} lr={TORCH_MLP_LR} "
          f"max_epochs={TORCH_MLP_MAX_EPOCHS}", flush=True)
    run_mlp = ("--no-mlp" not in sys.argv) and ("--ridge-only" not in sys.argv)
    print(f"[main] run_mlp={run_mlp}", flush=True)
    out = run_grouped_evaluation(shards, extra_feats=extra_feats, run_mlp=run_mlp)

    # Optional HP-tuned, leakage-safe evaluation focused on the two LAPA reps.
    tuned_results = None  # HP search disabled per user request — fixed HPs only.

    payload = {
        "run_id": f"libero3_grouped_probe_{ts}",
        "data_dir": str(DATA_DIR),
        "n_rows": shards.n,
        "n_unique_videos": sanity["n_unique_videos"],
        "target": TARGET_KEY,
        "group_key": GROUP_KEY,
        "test_frac": TEST_FRAC,
        "seeds": list(SEEDS),
        "ridge_alphas": list(RIDGE_ALPHAS),
        "torch_mlp_hidden": list(TORCH_MLP_HIDDEN),
        "torch_mlp_dropout": TORCH_MLP_DROPOUT,
        "torch_mlp_lr": TORCH_MLP_LR,
        "torch_mlp_max_epochs": TORCH_MLP_MAX_EPOCHS,
        "standardize": STANDARDIZE,
        "shuffle_control_r2_test": sc["r2_test"],
        "summary": out["summary"],
        "feats_meta": out["feats_meta"],
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    _write_csv(out["rows"], out_dir / "summary.csv")

    # Save test-set predictions for the figure scripts.
    preds_path = out_dir / "predictions.npz"
    _seed_first = list(SEEDS)[0]
    _save: dict = {
        "test_indices": out["test_indices"][_seed_first],
        "y_test": out["test_y"][_seed_first],
        "split_seed": np.array(_seed_first),
    }
    for _mode, _blob in out["preds_store"].items():
        _save[f"{_mode}__ridge"] = _blob["ridge"]
        if "mlp" in _blob:
            _save[f"{_mode}__mlp"] = _blob["mlp"]
    np.savez(preds_path, **_save)
    print(f"[done] predictions saved → {preds_path}", flush=True)

    # Pretty-print the headline table.
    print()
    print("=" * 100)
    print("Held-out grouped evaluation — mean ± std over seeds")
    print(f"  test_frac={TEST_FRAC}  seeds={list(SEEDS)}  n_rows={shards.n}  "
          f"n_videos={sanity['n_unique_videos']}")
    print("=" * 100)
    print(f"{'feature_mode':42s} {'model':6s} {'dim':>6s} "
          f"{'r2_test (mean±std)':>22s} {'mae_test (mean±std)':>22s}")
    print("-" * 100)
    bl = out["summary"]["<baseline_mean>"]
    print(f"{'<baseline_mean>':42s} {'mean':6s} {'-':>6s} "
          f"{bl['r2_test_mean']:+10.4f}             "
          f"{bl['mae_test_mean']:10.4f}")
    for mode in out["all_modes"]:
        for mt in ("ridge", "mlp"):
            s = out["summary"][mode][mt]
            dim = out["feats_meta"][mode][1]
            label = DISPLAY_NAMES.get(mode, mode)
            print(
                f"{label:42s} {mt:6s} {dim:>6d} "
                f"{s['r2_test_mean']:+8.4f} ± {s['r2_test_std']:.4f}    "
                f"{s['mae_test_mean']:8.4f} ± {s['mae_test_std']:.4f}"
            )
    print("=" * 100)
    print(f"[done] outputs at {out_dir}")

    if tuned_results is not None:  # currently disabled — left as a no-op hook
        for r in tuned_results:
            print(r)


if __name__ == "__main__":
    main()
