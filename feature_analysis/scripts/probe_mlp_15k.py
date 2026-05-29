#!/usr/bin/env python3
"""Run Ridge + MLP probes at step 15k for all 9 Stage-2.5 models + RGB baseline.

Prints a side-by-side comparison table to verify that MLP and Ridge agree.
Results are also saved to outputs/probe_mlp_15k_comparison.json.

Usage:
    conda run -n lapa python3 scripts/probe_mlp_15k.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from probe_utils import load_shards, train_test_split, fit_ridge, fit_mlp

# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------
SSV2_15K  = Path("/mnt/hdd/Linh/datasets/libero10_ssv2_steps/15k")
M81_15K   = Path("/mnt/hdd/Linh/datasets/libero10_model81_82_steps/15k")

# Keys present in each shard set
SSV2_KEYS = [
    "z_depth_feature_pred_model1",
    "z_depth_feature_pred_model2",
    "z_depth_feature_pred_model3",
    "z_depth_feature_pred_model4",
    "z_depth_feature_pred_model5",
    "z_depth_feature_pred_model6_1",
    "z_depth_feature_pred_model7_1",
    "z_rgb_feature_input",
]
M81_KEYS = [
    "z_depth_feature_pred_model8_1",
    "z_depth_feature_pred_model8_2",
]

LABELS = {
    "z_depth_feature_pred_model1":   "Model 1",
    "z_depth_feature_pred_model2":   "Model 2",
    "z_depth_feature_pred_model3":   "Model 3",
    "z_depth_feature_pred_model4":   "Model 4",
    "z_depth_feature_pred_model5":   "Model 5",
    "z_depth_feature_pred_model6_1": "Model 6.1",
    "z_depth_feature_pred_model7_1": "Model 7.1",
    "z_depth_feature_pred_model8_1": "Model 8.1",
    "z_depth_feature_pred_model8_2": "Model 8.2",
    "z_rgb_feature_input":           "RGB",
}
# Display order
ORDER = [
    "z_depth_feature_pred_model1",
    "z_depth_feature_pred_model2",
    "z_depth_feature_pred_model3",
    "z_depth_feature_pred_model4",
    "z_depth_feature_pred_model5",
    "z_depth_feature_pred_model6_1",
    "z_depth_feature_pred_model7_1",
    "z_depth_feature_pred_model8_1",
    "z_depth_feature_pred_model8_2",
    "z_rgb_feature_input",
]


def main() -> None:
    # -----------------------------------------------------------------------
    # Load shards
    # -----------------------------------------------------------------------
    print("[load] SSv2 shards (Models 1–7.1 + RGB) …", flush=True)
    ssv2_data = load_shards(SSV2_15K, glob="all_models_val_libero10_part*.pt")
    assert ssv2_data is not None, "SSv2 15k shards incomplete!"

    print("[load] M8.1/M8.2 shards …", flush=True)
    m81_data = load_shards(M81_15K, glob="models_8_1_8_2_val_libero10_part*.pt")
    assert m81_data is not None, "M8.1/M8.2 15k shards incomplete!"

    # Split using SSv2 data (both shard sets share the same video_ids / magnitude)
    tr_idx, te_idx, y_tr, y_te = train_test_split(ssv2_data)
    print(f"[split] n_train={len(tr_idx):,}  n_test={len(te_idx):,}", flush=True)

    # -----------------------------------------------------------------------
    # Probe all models
    # -----------------------------------------------------------------------
    results: dict[str, dict] = {}

    all_keys = SSV2_KEYS + M81_KEYS
    for fk in all_keys:
        label = LABELS[fk]
        src   = ssv2_data if fk in SSV2_KEYS else m81_data
        X     = src[fk]
        X_tr, X_te = X[tr_idx], X[te_idx]

        print(f"\n[{label}] dim={X.shape[1]}  running Ridge …", flush=True)
        ridge = fit_ridge(X_tr, y_tr, X_te, y_te)
        print(f"  Ridge  R²={ridge['r2_test']:.4f}  ρ={ridge['spearman_test']:.4f}  α={ridge['alpha']:.2e}")

        print(f"[{label}] running MLP …", flush=True)
        mlp = fit_mlp(X_tr, y_tr, X_te, y_te)
        print(f"  MLP    R²={mlp['r2_test']:.4f}  ρ={mlp['spearman_test']:.4f}  epochs={mlp['epochs']}")

        results[fk] = {"label": label, "dim": int(X.shape[1]),
                       "ridge": ridge, "mlp": mlp}

    # -----------------------------------------------------------------------
    # Pretty-print comparison table
    # -----------------------------------------------------------------------
    print("\n")
    hdr = f"{'Model':<12} {'Dim':>5}  {'Ridge R²':>9} {'Ridge ρ':>8}  {'MLP R²':>8} {'MLP ρ':>8}  {'ΔR²':>7}"
    print(hdr)
    print("-" * len(hdr))
    for fk in ORDER:
        if fk not in results:
            continue
        r = results[fk]
        rr2 = r["ridge"]["r2_test"]
        mr2 = r["mlp"]["r2_test"]
        rho_r = r["ridge"]["spearman_test"]
        rho_m = r["mlp"]["spearman_test"]
        delta = mr2 - rr2
        sign  = "+" if delta >= 0 else ""
        print(f"{r['label']:<12} {r['dim']:>5}  {rr2:>9.4f} {rho_r:>8.4f}  {mr2:>8.4f} {rho_m:>8.4f}  {sign}{delta:>6.4f}")

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------
    out = PROJ / "outputs" / "probe_mlp_15k_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[save] → {out}", flush=True)


if __name__ == "__main__":
    main()
