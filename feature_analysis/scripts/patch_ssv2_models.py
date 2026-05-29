#!/usr/bin/env python3
"""Replace Model 2 & 4 entries with SSv2-pretrained features, then replot.

SSv2 shards are expected at:
  /mnt/hdd/Linh/datasets/libero10_ssv2_steps/<step>/all_models_val_libero10_part*.pt

Steps present in SSv2: 0k 5k 15k 35k 45k 55k 65k  (25k intentionally absent)
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from probe_utils import load_shards, save_results, download_from_drive, probe_new_models

# ---------------------------------------------------------------------------
SSV2_ROOT    = Path("/mnt/hdd/Linh/datasets/libero10_ssv2_steps")
DRIVE_FOLDER = "1BsOYJTpHhKYqTTa3Pqm2oaGC3MNMnCL-"

PROJ       = Path(__file__).resolve().parents[1]
STEPS_OUT  = PROJ / "outputs/probe_libero10_steps"
CONCAT_OUT = PROJ / "outputs/probe_libero10_steps_concat"

PATCH_KEYS = [
    ("z_depth_feature_pred_model2", "Model 2"),
    ("z_depth_feature_pred_model4", "Model 4"),
]


def main() -> None:
    steps_res  = json.loads((STEPS_OUT  / "results_latest.json").read_text())
    concat_res = json.loads((CONCAT_OUT / "results_latest.json").read_text())

    # Drop old model2/model4 from every step (SSv2 or not)
    for step in list(steps_res):
        for fk, _ in PATCH_KEYS:
            steps_res[step].pop(fk, None)
            concat_res.get(step, {}).pop(f"{fk}__rgb", None)

    ssv2_steps = sorted(SSV2_ROOT.iterdir(), key=lambda d: int(d.name.replace("k", "")))
    print(f"[main] SSv2 steps: {[d.name for d in ssv2_steps]}", flush=True)

    for step_dir in ssv2_steps:
        step = step_dir.name
        print(f"\n{'='*60}\n[step] {step}", flush=True)

        download_from_drive(step, f"stage25_all_models_val_libero10_{step}_latest", SSV2_ROOT, DRIVE_FOLDER)
        data = load_shards(step_dir)
        if data is None:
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
