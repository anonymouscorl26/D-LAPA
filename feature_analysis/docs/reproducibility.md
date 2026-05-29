# Reproducibility

> How to reliably reproduce, compare, and archive runs using manifests, cache keys, and environment snapshots.

---

## The run manifest

Every `lapa-geom run` writes `run_manifest.json` to its output directory. This file is the **single source of truth** for what happened in a run.

It is plain JSON — no `lapa_geom` import is needed to read it.

### Full manifest schema

```json
{
  "run_id":   "run__calvin__lapa_rgb__2026-04-26__12-00-00",
  "timestamp": "2026-04-26__12-00-00",
  "out_dir":  "/path/to/outputs/run__…",

  "dataset_name":  "calvin",
  "data_root":     "/data/calvin",
  "split":         "training",

  "model_type":        "lapa_rgb",
  "embed_mode":        "post_vq",
  "seq_mode":          "per_step",
  "checkpoint_path":   null,
  "checkpoint_url":    null,

  "ablation_mode":   "rgb_only",
  "depth_encoding":  null,

  "enabled_analyses":  ["spearman", "linear_probe"],
  "selected_targets":  ["translation_mag_mm", "gripper_disp_mm"],

  "status":              "partial",
  "n_samples":           5400,
  "n_metrics_computed":  5400,
  "n_features_extracted": 0,

  "metrics_cache_hit":  false,
  "features_cache_hit": false,
  "metrics_cache_key":  "a3b1c2d3…",
  "features_cache_key": "7f2c8e1a…",

  "depth_preprocessing_valid":  false,
  "rgb_extraction_succeeded":   false,
  "depth_extraction_succeeded": false,
  "features_concatenated":      false,

  "warnings": [],
  "errors":   ["LapaRgbExtractor.load(): NotImplementedError: LAPA package not installed"],

  "software_versions": {
    "python":    "3.11.9",
    "numpy":     "2.2.3",
    "pydantic":  "2.11.3",
    "sklearn":   "1.8.0"
  },
  "git_commit": "abc1234"
}
```

### Loading the manifest

```python
# Plain JSON
import json
from pathlib import Path

manifest = json.loads(Path("outputs/my_run/run_manifest.json").read_text())
print(manifest["status"])          # 'success' | 'partial' | 'failed'
print(manifest["n_samples"])
print(manifest["errors"])
```

```python
# Via the provided helper
from lapa_geom.pipeline.manifest import load_manifest

manifest = load_manifest("outputs/my_run/")
print(manifest.status)
print(manifest.n_samples)
```

---

## `environment.txt`

Written alongside `run_manifest.json`. Contains the full `pip freeze` output plus Python version and git commit:

```
git_commit: abc1234
python: 3.11.9

numpy==2.2.3
pydantic==2.11.3
typer==0.14.0
scikit-learn==1.8.0
opencv-python-headless==4.8.0
umap-learn==0.5.6
```

---

## Cache keys and content addressing

Cache entries are keyed by a **SHA-256 hash** of the serialised configuration. The same config always maps to the same cache key.

### Metrics cache key

| Included field | Source |
|---|---|
| `dataset_name`, `dataset_root`, `split` | `DatasetConfig` |
| `stride`, `max_samples` | `DatasetConfig` |
| `compute_translation`, `compute_gripper`, `compute_depth_change`, `compute_optical_flow` | `MetricConfig` |
| `depth_region`, `depth_center_crop_size` | `MetricConfig` |
| `ignore_nan_inf_depth`, `ignore_zero_depth` | `MetricConfig` |
| `flow_method` | `MetricConfig` |

### Features cache key

Everything in the metrics key, plus:

| Included field | Source |
|---|---|
| `model_type`, `embed_mode`, `seq_mode` | `FeatureConfig` |
| `fusion_mode`, `depth_encoding` | `FeatureConfig` |
| `checkpoint_path` or `checkpoint_url` | `FeatureConfig` |

Two runs with **identical configs** share cache entries — metrics and features are computed once and reused. Two runs that differ in **any** of these fields produce separate cache entries and never interfere.

### Inspecting cache entries

Cache key hashes are written to `run_manifest.json` as `metrics_cache_key` and `features_cache_key`. Locate the corresponding directories:

```
.cache/lapa-geom/metrics/{metrics_cache_key[:32]}/
.cache/lapa-geom/features/{features_cache_key[:32]}/
```

---

## Reproducing a run exactly

Given a prior `run_manifest.json`:

1. **Match the environment** — check `software_versions` and `git_commit`.
2. **Extract config fields** — use `dataset_name`, `data_root`, `split`, `model_type`, `embed_mode`, `seq_mode`, `ablation_mode`, `depth_encoding`, `enabled_analyses`, `selected_targets`.
3. **Re-run:**

```bash
lapa-geom run {data_root} \
  --dataset {dataset_name} \
  --split {split} \
  --model-type {model_type} \
  --embed-mode {embed_mode} \
  --seq-mode {seq_mode} \
  --ablation-mode {ablation_mode} \
  --analyses {enabled_analyses} \
  --targets {selected_targets} \
  --run-name reproduced__{run_id}
```

If the cache is populated from the prior run, metrics and features are loaded from cache — zero recomputation, identical results.

---

## Comparing two runs

```python
import json
from pathlib import Path

def load_manifest(run_dir: str) -> dict:
    return json.loads((Path(run_dir) / "run_manifest.json").read_text())

a = load_manifest("outputs/run_a/")
b = load_manifest("outputs/run_b/")

# Identify what differed between runs
diff_fields = ("ablation_mode", "depth_encoding", "model_type", "embed_mode", "seq_mode")
for k in diff_fields:
    if a.get(k) != b.get(k):
        print(f"{k}: {a.get(k)!r} → {b.get(k)!r}")
```

For analysis result comparison, load `analysis/analysis_results.json` from each run:

```python
import json

def get_rho(run_dir, target):
    path = Path(run_dir) / "analysis" / "analysis_results.json"
    results = json.loads(path.read_text())
    return results["spearman"][target]["mean_trajectory_rho"]

print(get_rho("outputs/run_a/", "translation_mag_mm"))
print(get_rho("outputs/run_b/", "translation_mag_mm"))
```
