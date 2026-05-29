"""Per-step feature probe for LIBERO-10 — all stage-25 models.

For each available training-step folder, runs Ridge + optional MLP probes on
the model predicted depth features and the RGB input feature, predicting
end-effector movement magnitude (sqrt(dx²+dy²+dz²)).

Results are saved to:
    outputs/probe_libero10_steps/results_latest.json

Usage:
    conda run -n lapa python3 scripts/probe_libero10_steps.py [--steps-dir DIR]
    conda run -n lapa python3 scripts/probe_libero10_steps.py --no-mlp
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
    fit_ridge, fit_mlp,
    save_results, load_results_resume,
)

_DEFAULT_STEPS_BASE = Path("/mnt/hdd/Linh/datasets/libero10_features_steps")
_DEFAULT_OUT_ROOT   = _REPO_ROOT / "outputs" / "probe_libero10_steps"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def probe_one_step(step_name: str, data: dict, no_mlp: bool) -> dict:
    """Return {repr_key: {ridge: {...}, mlp?: {...}}} for one training step."""
    tr_idx, te_idx, y_tr, y_te = train_test_split(data)

    reps = [(RGB_KEY, "RGB input")] + MODEL_KEYS
    results: dict[str, dict] = {}

    for feat_key, label in reps:
        if feat_key not in data:
            print(f"    [skip] {label}: key not found", flush=True)
            continue
        X = data[feat_key]
        if np.any(np.isnan(X)):
            print(f"    [skip] {label}: NaN", flush=True)
            continue
        X_tr, X_te = X[tr_idx], X[te_idx]

        t0 = time.time()
        ridge = fit_ridge(X_tr, y_tr, X_te, y_te)
        entry: dict = {"label": label, "dim": int(X.shape[1]), "ridge": ridge}
        print(
            f"    {label:16s} Ridge R²={ridge['r2_test']:.4f}  "
            f"ρ={ridge['spearman_test']:.4f}  ({time.time()-t0:.1f}s)",
            flush=True,
        )

        if not no_mlp:
            t0 = time.time()
            mlp = fit_mlp(X_tr, y_tr, X_te, y_te)
            entry["mlp"] = mlp
            print(
                f"    {'':16s} MLP  R²={mlp['r2_test']:.4f}  "
                f"ρ={mlp['spearman_test']:.4f}  epochs={mlp['epochs']}  ({time.time()-t0:.1f}s)",
                flush=True,
            )

        results[feat_key] = entry
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps-dir", type=Path, default=_DEFAULT_STEPS_BASE)
    parser.add_argument("--out-dir",   type=Path, default=_DEFAULT_OUT_ROOT)
    parser.add_argument("--no-mlp",    action="store_true")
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

        step_results = probe_one_step(step_name, data, no_mlp=args.no_mlp)
        all_results[step_name] = step_results
        save_results(all_results, args.out_dir)
        del data

    print(f"\n[main] all done — {len(all_results)} steps probed", flush=True)
    save_results(all_results, args.out_dir, final=True)


if __name__ == "__main__":
    main()
