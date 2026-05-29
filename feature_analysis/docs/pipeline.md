# Pipeline

> Execution flow, caching strategy, manifest structure, and partial-failure handling for `lapa-geom run`.

---

## Run stages

`PipelineRunner.run(cfg)` executes eight stages in order:

```
┌─────────────────────────────────────────────────────────────────────┐
│                      PipelineRunner.run(cfg)                        │
│                                                                     │
│  Stage 1 ──── Validate dataset root                                 │
│  Stage 2 ──── Build + validate adapter  →  sample count             │
│  Stage 3 ──── GT metrics    (cache check → compute → cache write)   │
│  Stage 4 ──── Features      (cache check → extract → cache write)   │
│  Stage 5 ──── Status determination  →  run analysis if possible     │
│  Stage 6 ──── Write artifacts  (metrics/, features/)                │
│  Stage 7 ──── Write run_manifest.json + environment.txt             │
│  Stage 8 ──── Return PipelineResult                                 │
└─────────────────────────────────────────────────────────────────────┘
```

Stages 6 and 7 execute **even when stage 4 fails** — GT metrics and the manifest are always written.

---

## Stage-by-stage details

### Stage 1 — Dataset root validation

Checks that `cfg.dataset.root` exists on disk. Raises `PipelineError` immediately on failure — not caught internally, propagates to the CLI as exit code 1.

### Stage 2 — Adapter construction and validation

Calls the adapter factory with `DatasetConfig`. Then:
- Calls `adapter.validate()` — raises `PipelineError` if it returns `False`.
- Calls `len(adapter)` — raises `PipelineError` if it returns 0.

### Stage 3 — Ground-truth metrics

**Cache check** — key is derived from `DatasetConfig` + `MetricConfig` fields:

```python
CacheKey(
    dataset_name, dataset_root, split,
    stride, max_samples,
    compute_translation, compute_gripper,
    compute_depth_change, compute_optical_flow,
    depth_region, depth_center_crop_size,
    ignore_nan_inf_depth, ignore_zero_depth,
    flow_method,
)
```

On a cache hit, metrics are loaded from disk. The manifest records `metrics_cache_hit=True`.

**Computation** — `GroundTruthComputer` is called for each sample. Per-sample `ValueError` exceptions (missing `robot_obs`) are caught, appended to `warnings[]`, and the sample is skipped.

**Cache write** — on success, written to `{cache_root}/metrics/{key_hash[:32]}/`.

### Stage 4 — Feature extraction

**Cache check** — key extends the metrics key with `FeatureConfig` fields:

```python
+  model_type, embed_mode, seq_mode,
+  fusion_mode, depth_encoding,
+  checkpoint_path, checkpoint_url,
```

On a cache hit, features are loaded from disk. The manifest records `features_cache_hit=True`.

**Extraction via `ModalityAblationRunner`** — if no cache hit:

```
ModalityAblationRunner.load_all()
  ├── LapaRgbExtractor.load()    ← captures NotImplementedError / FileNotFoundError
  └── LapaDepthExtractor.load()  ← captures NotImplementedError / FileNotFoundError

ModalityAblationRunner.extract_batch(samples)
  └── routes through FusionMode (rgb_only / depth_only / rgb_depth)
```

Load errors are appended to `errors[]` and recorded in the manifest. They do not raise.

**Cache write** — on success, written to `{cache_root}/features/{key_hash[:32]}/`.

### Stage 5 — Status determination

| Condition | Status | Analysis |
|---|---|---|
| Features available | `SUCCESS` (if analysis succeeds) | Runs |
| Features empty + `strict_pipeline=True` | `FAILED` | Skipped |
| Features empty + `strict_pipeline=False` | `PARTIAL` | Skipped |
| Features available but analysis raises | `PARTIAL` | Partial |

`strict_pipeline` maps to `--strict` / `--permissive` on the CLI.

---

## Caching

### Cache directory layout

```
.cache/lapa-geom/
├── metrics/
│   └── {key_hash[:32]}/
│       ├── _cache_ready.json     ← presence marker (written last)
│       ├── metrics.csv
│       └── metrics_meta.json
└── features/
    └── {key_hash[:32]}/
        ├── _cache_ready.json
        ├── features.npz
        └── features_meta.json
```

`_cache_ready.json` is written only **after** all data files are successfully written. A partial write (e.g. interrupted run) never produces a false cache hit.

### Invalidation

There is no TTL or manual invalidation command. To bust the cache, pass `--force-recompute` (the existing cache directory is preserved, not deleted) or change any config field that is part of the cache key.

### Sharing cache between runs

Two runs with identical `DatasetConfig` + `MetricConfig` share the same metrics cache entry regardless of where their outputs are written. This makes multi-run ablations fast: metrics are computed once and reused.

---

## Manifest

Every run writes `run_manifest.json` unconditionally. It is plain JSON — no `lapa_geom` import is needed to read it.

### What it records

| Field group | Fields |
|---|---|
| Identity | `run_id`, `timestamp`, `out_dir` |
| Dataset | `dataset_name`, `data_root`, `split` |
| Extraction | `model_type`, `embed_mode`, `seq_mode`, `checkpoint_path`, `checkpoint_url` |
| Ablation | `ablation_mode`, `depth_encoding` |
| Analysis | `enabled_analyses`, `selected_targets` |
| Counts | `n_samples`, `n_metrics_computed`, `n_features_extracted` |
| Cache | `metrics_cache_hit`, `features_cache_hit`, `metrics_cache_key`, `features_cache_key` |
| Ablation outcomes | `depth_preprocessing_valid`, `rgb_extraction_succeeded`, `depth_extraction_succeeded`, `features_concatenated` |
| Status | `status` (`success` / `partial` / `failed`) |
| Diagnostics | `warnings[]`, `errors[]` |
| Environment | `python`, package versions, `git_commit` |

See [reproducibility.md](reproducibility.md) for how to load and compare manifests.

---

## Partial failure behavior in practice

**Scenario: LAPA not installed, `--permissive`**

```
Stage 1  ✅  dataset root exists
Stage 2  ✅  adapter validated, 5400 samples indexed
Stage 3  ✅  GT metrics computed (or cache hit)
Stage 4  ❌  LapaRgbExtractor.load() → NotImplementedError
              → recorded in errors[], does not crash
Stage 5  ─   features empty → status = PARTIAL, analysis skipped
Stage 6  ✅  metrics written to outputs/run_…/metrics/
Stage 7  ✅  run_manifest.json written  (status="partial", errors=[…])
```

**Scenario: LAPA not installed, `--strict` (default)**

Same as above except `status = FAILED` and the CLI exits with code 1. The manifest is still written.

---

## Timestamped output directories

```
outputs/
└── run__calvin__lapa_rgb__2026-04-26__12-00-00/
    ├── run_manifest.json
    ├── environment.txt
    ├── metrics/               ← always written
    ├── features/              ← only if extraction succeeded
    └── analysis/              ← only if analysis ran
```

The run ID is `run__{dataset}__{model_type}__{timestamp}` by default. Pass `--run-name` to override. Two runs with identical config produce two separate output directories but share cache entries.
