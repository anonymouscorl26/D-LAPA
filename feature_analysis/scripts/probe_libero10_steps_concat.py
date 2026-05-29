"""Per-step concat-feature probe for LIBERO-10.

For each available training-step folder, runs a Ridge probe on concatenated
features: each model's depth feature (1024-d) + RGB input feature (4096-d)
→ 5120-d. Also runs the standalone RGB baseline.

Results are saved to:
    outputs/probe_libero10_steps_concat/results_latest.json

Usage:
    conda run -n lapa python3 scripts/probe_libero10_steps_concat.py [--steps-dir DIR]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
sys.path.insert(0, str(_REPO_ROOT / "src"))

from probe_utils import (
    MODEL_KEYS, RGB_KEY,
    load_shards, discover_step_dirs, train_test_split,
    fit_ridge,
    save_results, load_results_resume,
)

_DEFAULT_STEPS_BASE = Path("/mnt/hdd/Linh/datasets/libero10_features_steps")
_DEFAULT_OUT_ROOT   = _REPO_ROOT / "outputs" / "probe_libero10_steps_concat"


# ---------------------------------------------------------------------------
# Main probe logic
# ---------------------------------------------------------------------------

def probe_one_step(step_name: str, data: dict) -> dict:
    tr_idx, te_idx, y_tr, y_te = train_test_split(data)
    rgb_feat = data.get(RGB_KEY)
    results: dict[str, dict] = {}

    # ----- Standalone RGB baseline -----
    if rgb_feat is not None and not np.any(np.isnan(rgb_feat)):
        X_tr, X_te = rgb_feat[tr_idx], rgb_feat[te_idx]
        t0 = time.time()
        ridge = fit_ridge(X_tr, y_tr, X_te, y_te)
        results["rgb_only"] = {"label": "RGB only", "dim": int(rgb_feat.shape[1]), "ridge": ridge}
        print(
            f"    {'RGB only':20s} Ridge R²={ridge['r2_test']:.4f}  "
            f"ρ={ridge['spearman_test']:.4f}  ({time.time()-t0:.1f}s)",
            flush=True,
        )

    # ----- Model + RGB concat -----
    for feat_key, label in MODEL_KEYS:
        if feat_key not in data or rgb_feat is None:
            print(f"    [skip] {label}+RGB: missing data", flush=True)
            continue
        depth_feat = data[feat_key]
        if np.any(np.isnan(depth_feat)) or np.any(np.isnan(rgb_feat)):
            print(f"    [skip] {label}+RGB: NaN", flush=True)
            continue

        X_concat = np.concatenate([depth_feat, rgb_feat], axis=1)
        X_tr, X_te = X_concat[tr_idx], X_concat[te_idx]

        t0 = time.time()
        ridge = fit_ridge(X_tr, y_tr, X_te, y_te)
        results[f"{feat_key}__rgb"] = {
            "label": f"{label} + RGB",
            "dim": int(X_concat.shape[1]),
            "ridge": ridge,
        }
        print(
            f"    {label+' + RGB':20s} Ridge R²={ridge['r2_test']:.4f}  "
            f"ρ={ridge['spearman_test']:.4f}  ({time.time()-t0:.1f}s)",
            flush=True,
        )

    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps-dir", type=Path, default=_DEFAULT_STEPS_BASE)
    parser.add_argument("--out-dir",   type=Path, default=_DEFAULT_OUT_ROOT)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_results = load_results_resume(args.out_dir)
    step_dirs   = discover_step_dirs(args.steps_dir)
    print(f"[main] found {len(step_dirs)} step dirs: {[d.name for d in step_dirs]}", flush=True)

    for step_dir in step_dirs:
        step_name = step_dir.name

        if step_name in all_results:
            print(f"\n[step] {step_name} — SKIP (already in results)", flush=True)
            continue

        print(f"\n{'='*60}", flush=True)
        print(f"[step] {step_name}", flush=True)

        t_load = time.time()
        data = load_shards(step_dir)
        if data is None:
            continue
        print(f"  loaded {len(data['__magnitude'])} samples in {time.time()-t_load:.1f}s", flush=True)

        step_results = probe_one_step(step_name, data)
        all_results[step_name] = step_results

        save_results(all_results, args.out_dir)
        del data

    print(f"\n[main] all done — {len(all_results)} steps probed", flush=True)
    save_results(all_results, args.out_dir, final=True)


if __name__ == "__main__":
    main()
