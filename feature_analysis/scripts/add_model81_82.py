#!/usr/bin/env python3
"""Download model 8.1 & 8.2 features from Drive, probe them, and replot.

Drive folder:  1A4KlyBtiaFhSGDY0eqd1Oike_KpvsFi7
Remote dirs:   stage25_models_8_1_8_2_val_libero10_{step}_latest
Shard glob:    models_8_1_8_2_val_libero10_part*.pt
Local root:    /mnt/hdd/Linh/datasets/libero10_model81_82_steps/{step}/

Keys in shards:
  z_depth_feature_pred_model8_1  (1024-d) → "Model 8.1"
  z_depth_feature_pred_model8_2  (1024-d) → "Model 8.2"
  z_rgb_feature_input            (4096-d)
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from probe_utils import load_shards, save_results, download_from_drive, probe_new_models

# ---------------------------------------------------------------------------
M81_ROOT     = Path("/mnt/hdd/Linh/datasets/libero10_model81_82_steps")
DRIVE_FOLDER = "1A4KlyBtiaFhSGDY0eqd1Oike_KpvsFi7"
SHARD_GLOB   = "models_8_1_8_2_val_libero10_part*.pt"

PROJ       = Path(__file__).resolve().parents[1]
STEPS_OUT  = PROJ / "outputs/probe_libero10_steps"
CONCAT_OUT = PROJ / "outputs/probe_libero10_steps_concat"

PATCH_KEYS = [
    ("z_depth_feature_pred_model8_1", "Model 8.1"),
    ("z_depth_feature_pred_model8_2", "Model 8.2"),
]


def main() -> None:
    steps_res  = json.loads((STEPS_OUT  / "results_latest.json").read_text())
    concat_res = json.loads((CONCAT_OUT / "results_latest.json").read_text())

    # Determine which steps to process: all in M81_ROOT after downloading
    # We run all 8 steps (0k–65k) from Drive
    drive_steps = ["0k", "5k", "15k", "25k", "35k", "45k", "55k", "65k"]
    print(f"[main] steps to process: {drive_steps}", flush=True)

    for step in drive_steps:
        print(f"\n{'='*60}\n[step] {step}", flush=True)

        download_from_drive(step, f"stage25_models_8_1_8_2_val_libero10_{step}_latest", M81_ROOT, DRIVE_FOLDER)

        step_dir = M81_ROOT / step
        data = load_shards(step_dir, glob=SHARD_GLOB)
        if data is None:
            print(f"  [skip] {step}: incomplete shards after download", flush=True)
            continue

        sp, cp = probe_new_models(data, PATCH_KEYS)
        steps_res.setdefault(step, {}).update(sp)
        concat_res.setdefault(step, {}).update(cp)
        del data

        save_results(steps_res,  STEPS_OUT)
        save_results(concat_res, CONCAT_OUT)

    save_results(steps_res,  STEPS_OUT,  final=True)
    save_results(concat_res, CONCAT_OUT, final=True)

    print("\n[main] re-running figure scripts …", flush=True)
    for fig in ["figures/fig_steps_line.py", "figures/fig_steps_line_concat.py"]:
        subprocess.run(["conda", "run", "-n", "lapa", "python3", fig], cwd=PROJ, check=True)
    print("[main] done.", flush=True)


if __name__ == "__main__":
    main()
