# Output Artifacts

> Every file written by `lapa-geom run` and standalone analysis commands, with schemas and loading examples.

---

## Run output directory layout

```
{output_root}/run__{dataset}__{model_type}__{timestamp}/
├── run_manifest.json             # Full provenance record
├── environment.txt               # Package versions + git commit
├── metrics/
│   ├── metrics.csv               # Per-sample GT metrics (one row per sample)
│   └── metrics_meta.json         # Schema metadata
├── features/                     # Only if feature extraction succeeded
│   ├── features.npz              # Feature matrix (N × D), float32
│   └── features_meta.json        # model_type, embed_mode, feature_dim, …
└── analysis/                     # Only if analysis ran
    ├── analysis_results.json     # Combined all-results container
    ├── summary.csv               # One row per (target, analysis)
    ├── spearman_{target}.json    # One per enabled target
    ├── probe_{target}.json
    ├── mi_{target}.json
    ├── rsa_{target}.json
    └── umap_{target}/
        ├── umap_result.json
        └── umap_coords.csv
```

---

## `run_manifest.json`

Full provenance record. See [reproducibility.md](reproducibility.md) for the complete field listing.

Written **unconditionally** at the end of every run, even on failure.

```json
{
  "run_id": "run__calvin__lapa_rgb__2026-04-26__12-00-00",
  "timestamp": "2026-04-26__12-00-00",
  "status": "partial",
  "dataset_name": "calvin",
  "model_type": "lapa_rgb",
  "embed_mode": "post_vq",
  "ablation_mode": "rgb_only",
  "n_samples": 5400,
  "n_metrics_computed": 5400,
  "n_features_extracted": 0,
  "errors": ["LapaRgbExtractor.load(): NotImplementedError: …"],
  "git_commit": "abc1234"
}
```

---

## `environment.txt`

Human-readable snapshot written alongside `run_manifest.json`:

```
git_commit: abc1234
python: 3.11.9

numpy==2.2.3
pydantic==2.11.3
typer==0.14.0
scikit-learn==1.8.0
opencv-python-headless==4.8.0
```

---

## `metrics/metrics.csv`

One row per sample.

| Column | Type | Notes |
|---|---|---|
| `sample_id` | string | Globally unique within the run |
| `dataset_name` | string | |
| `trajectory_id` | string | |
| `timestep` | int | |
| `translation_mag_m` | float or empty | Metres |
| `translation_mag_mm` | float or empty | Millimetres |
| `gripper_disp_m` | float or empty | |
| `gripper_disp_mm` | float or empty | |
| `depth_change_mag` | float or empty | Native depth units |
| `optical_flow_mag` | float or empty | Pixels |

Columns are empty (not NaN) for metrics that were disabled or for samples where the required modality was absent.

## `metrics/metrics_meta.json`

```json
{
  "n_samples": 5400,
  "dataset_name": "calvin",
  "split": "training",
  "columns": ["sample_id", "dataset_name", "trajectory_id", "timestep", "…"],
  "metrics_enabled": {
    "translation": true,
    "gripper": true,
    "depth_change": false,
    "optical_flow": false
  }
}
```

---

## `features/features.npz`

NumPy `.npz` archive:

| Key | Shape | Dtype | Description |
|---|---|---|---|
| `features` | `(n_samples, feature_dim)` | float32 | Feature matrix |
| `sample_ids` | `(n_samples,)` | unicode | Sample identifiers |
| `trajectory_ids` | `(n_samples,)` | unicode | Trajectory identifiers |
| `dataset_names` | `(n_samples,)` | unicode | Dataset names |

**Load example:**

```python
import numpy as np

data = np.load("features/features.npz", allow_pickle=True)
X            = data["features"]          # (n_samples, feature_dim)
sample_ids   = data["sample_ids"].tolist()
trajectory_ids = data["trajectory_ids"].tolist()
```

## `features/features_meta.json`

```json
{
  "n_samples": 5400,
  "feature_dim": 4,
  "model_type": "lapa_rgb",
  "embed_mode": "post_vq",
  "seq_mode": "per_step",
  "fusion_mode": "rgb_only",
  "depth_encoding": null
}
```

`feature_dim` is 256 for `pre_vq` and 4 for `post_vq`.

---

## `analysis/analysis_results.json`

Combined results for all analyses and all targets in a single run:

```json
{
  "run_id": "run__calvin__lapa_rgb__2026-04-26__12-00-00",
  "targets": ["translation_mag_mm", "gripper_disp_mm"],
  "spearman": {
    "translation_mag_mm": {
      "global_rho": 0.612,
      "mean_trajectory_rho": 0.483,
      "n_trajectories": 45
    }
  },
  "linear_probe": {
    "translation_mag_mm": { "r2": 0.41, "mae": 3.2, "baseline_mae": 5.5 }
  },
  "mlp_probe": { "translation_mag_mm": { "r2": 0.58, "mae": 2.7 } },
  "mi":        { "translation_mag_mm": { "mi_bits": 0.38 } },
  "rsa":       { "translation_mag_mm": { "rsa_score": 0.24, "supplementary": true } },
  "umap":      { "translation_mag_mm": { "n_samples": 2000, "n_neighbors": 15 } }
}
```

Fields absent if the analysis was not enabled for that run.

## `analysis/summary.csv`

One row per `(target, analysis)`. Useful for quick comparison across runs.

| Column | Description |
|---|---|
| `target` | GT metric name |
| `analysis` | Analysis method key |
| `primary_metric` | Key metric value (`mean_trajectory_rho`, `r2`, `mi_bits`, etc.) |
| `supplementary` | `true` for RSA and UMAP |

**Load example:**

```python
import pandas as pd
df = pd.read_csv("analysis/summary.csv")
print(df.pivot(index="analysis", columns="target", values="primary_metric"))
```

---

## `analysis/umap_{target}/umap_coords.csv`

2D UMAP projection coordinates, one row per sample.

| Column | Description |
|---|---|
| `sample_id` | |
| `umap_x` | First UMAP dimension |
| `umap_y` | Second UMAP dimension |
| `target` | Target value (used for colouring plots) |

---

## Cache directory layout

```
.cache/lapa-geom/
├── metrics/
│   └── {key_hash[:32]}/
│       ├── _cache_ready.json     # Presence = valid entry; written last
│       ├── metrics.csv
│       └── metrics_meta.json
└── features/
    └── {key_hash[:32]}/
        ├── _cache_ready.json
        ├── features.npz
        └── features_meta.json
```

`_cache_ready.json` contents:

```json
{
  "written_at": "2026-04-26__12-00-00",
  "key_hash": "a3b1…"
}
```

An interrupted run that wrote partial data will **not** have this marker file and will not produce a false cache hit.

---

## Loading artifacts — quick reference

```python
# Metrics
import pandas as pd
df = pd.read_csv("outputs/my_run/metrics/metrics.csv")
df["translation_mag_mm"].dropna().describe()

# Feature matrix
import numpy as np
data = np.load("outputs/my_run/features/features.npz", allow_pickle=True)
X = data["features"]               # (N, D)

# Analysis results
import json
results = json.load(open("outputs/my_run/analysis/analysis_results.json"))
rho = results["spearman"]["translation_mag_mm"]["mean_trajectory_rho"]
r2  = results["linear_probe"]["translation_mag_mm"]["r2"]

# Manifest
from lapa_geom.pipeline.manifest import load_manifest
manifest = load_manifest("outputs/my_run/")
print(manifest.status)             # 'success' | 'partial' | 'failed'
```
