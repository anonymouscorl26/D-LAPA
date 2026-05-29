"""Diagnostic — does Depth post-VQ have fewer rows, or are points overlapping?

Reports per-condition:
  - n_total rows in features.npz
  - n_finite_X rows (no NaN/Inf in any feature dim)
  - n_finite_y rows (translation_mag_mm finite)
  - n_unique_X rows (number of distinct feature vectors)
  - n_unique_pca2 rows (number of distinct PCA-2 coordinates, rounded)
  - n_unique_quantization_codes (for post-VQ: how many distinct quantized vectors)
  - top-K most frequent post-VQ codes (with sample counts)

Run from repo root:  python3 figures/diag_postvq_collapse.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import (
    CANONICAL_LIBERO_TEST,
    CANONICAL_CALVIN_FULL,
    PANEL_TITLES,
    get_pca2,
    load_run,
)


def _row_unique_count(X: np.ndarray) -> int:
    if X.size == 0:
        return 0
    # np.unique on 2D rows
    return int(np.unique(X, axis=0).shape[0])


def _row_unique_count_rounded(X: np.ndarray, decimals: int = 4) -> int:
    if X.size == 0:
        return 0
    return int(np.unique(np.round(X, decimals=decimals), axis=0).shape[0])


def _diag_one(rel_path: str) -> dict:
    run = load_run(rel_path)
    n_total = int(run.X.shape[0])
    finite_X = np.isfinite(run.X).all(axis=1)
    finite_y = np.isfinite(run.y_mag)
    n_unique_X = _row_unique_count(run.X[finite_X])
    n_unique_X_round = _row_unique_count_rounded(run.X[finite_X], decimals=4)

    # PCA coords uniqueness (rounded for display purposes)
    pca = get_pca2(run, n_components=2)
    coords = pca["coords"]
    coords_finite = coords[np.isfinite(coords).all(axis=1)]
    n_unique_pca2 = _row_unique_count_rounded(coords_finite, decimals=3)

    # For post-VQ specifically, count by exact integer code if features look quantized.
    out = {
        "rel_path": rel_path,
        "feature_dim": int(run.X.shape[1]),
        "n_total": n_total,
        "n_finite_X": int(finite_X.sum()),
        "n_finite_y": int(finite_y.sum()),
        "n_unique_X_exact": n_unique_X,
        "n_unique_X_rounded4": n_unique_X_round,
        "n_unique_pca2_rounded3": n_unique_pca2,
    }

    # Top-5 most frequent feature vectors (when quantized, some codes dominate).
    Xf = run.X[finite_X]
    if Xf.shape[0] > 0:
        # Hash each row deterministically
        Xb = np.ascontiguousarray(Xf).view([("", Xf.dtype)] * Xf.shape[1])
        _, inverse, counts = np.unique(Xb, return_inverse=True, return_counts=True)
        order = np.argsort(counts)[::-1]
        top = [(int(counts[order[i]]),) for i in range(min(5, len(order)))]
        out["top5_code_counts"] = [t[0] for t in top]
        out["max_code_count_share"] = float(counts.max() / Xf.shape[0])
    return out


def main():
    print("=" * 84)
    print("LIBERO-100 test")
    print("=" * 84)
    libero_diag = {}
    for key, rel in CANONICAL_LIBERO_TEST.items():
        d = _diag_one(rel)
        libero_diag[key] = d
        print(f"\n[{key}]  ({PANEL_TITLES[key]})")
        for k, v in d.items():
            print(f"  {k:30s} = {v}")

    print()
    print("=" * 84)
    print("CALVIN full validation")
    print("=" * 84)
    calvin_diag = {}
    for key, rel in CANONICAL_CALVIN_FULL.items():
        d = _diag_one(rel)
        calvin_diag[key] = d
        print(f"\n[{key}]  ({PANEL_TITLES[key]})")
        for k, v in d.items():
            print(f"  {k:30s} = {v}")

    out_path = Path(__file__).resolve().parent.parent / "outputs" / "figures" / "diag_postvq_collapse.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"libero100_test": libero_diag, "calvin_validation": calvin_diag}, indent=2))
    print("\nWrote diagnostic JSON:", out_path)


if __name__ == "__main__":
    main()
