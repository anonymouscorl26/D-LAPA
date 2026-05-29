# CLI Reference

> All commands exposed through the `lapa-geom` entry point.

```bash
lapa-geom --help
```

---

## Command overview

| Command | Description |
|---|---|
| [`run`](#run--full-pipeline) | Full pipeline: metrics + features + analysis |
| [`inspect-dataset`](#inspect-dataset--preview-samples) | Preview samples from a dataset |
| [`validate-dataset`](#validate-dataset--check-dataset-structure) | Check dataset root is valid |
| [`download-model`](#download-model--download-a-checkpoint) | Download a model checkpoint (placeholder) |
| [`test-feature-extractor`](#test-feature-extractor--smoke-test-an-extractor) | Smoke-test extractor load + forward pass |
| [`compute-metrics`](#compute-metrics--compute-gt-metrics-standalone) | Compute GT metrics without feature extraction |
| [`analyse`](#analyse--run-analysis-on-pre-extracted-features) | Run analysis on existing features + metrics files |
| [`sweep`](#sweep--parameter-sweep-across-all-analyses) | Broad sweep across all analyses |
| [`umap`](#umap--umap-projection) | Compute a 2D UMAP projection |

---

## `run` — Full pipeline

Run the complete pipeline: validate dataset → GT metrics → feature extraction → analysis → write artifacts.

```
lapa-geom run DATA_ROOT [OPTIONS]
```

### Arguments

| Argument | Description |
|---|---|
| `DATA_ROOT` | Path to the dataset root directory |

### Options

| Flag | Default | Description |
|---|---|---|
| `--dataset TEXT` | `calvin` | Dataset type identifier |
| `--split TEXT` | `training` | Dataset split (`training`, `validation`) |
| `--model-type TEXT` | `lapa_rgb` | Feature extractor model type |
| `--embed-mode TEXT` | `post_vq` | VQ embedding stage: `pre_vq` or `post_vq` |
| `--seq-mode TEXT` | `per_step` | Sequence aggregation: `per_step`, `mean`, or `last` |
| `--targets TEXT` | `translation_mag_mm,gripper_disp_mm` | Comma-separated GT metric targets |
| `--analyses TEXT` | `spearman,linear_probe` | Comma-separated analysis method keys |
| `--output-root PATH` | `outputs/` | Root directory for run output |
| `--cache-root PATH` | `.cache/lapa-geom` | Root directory for caches |
| `--use-cache / --no-cache` | `--use-cache` | Enable or disable cache |
| `--force-recompute` | `False` | Recompute even when a cache hit exists |
| `--strict / --permissive` | `--strict` | Fail on extraction errors vs continue with partial results |
| `--max-samples INT` | None | Cap on total samples to process |
| `--stride INT` | `1` | Step every Nth sample |
| `--checkpoint PATH` | None | Path to local model checkpoint directory |
| `--run-name TEXT` | None | Override the auto-generated run ID |
| `--ablation-mode TEXT` | `rgb_only` | Modality ablation: `rgb_only`, `depth_only`, `rgb_depth` |
| `--depth-encoding TEXT` | None | Depth encoding: `d_concat`, `d_diff`, `d_normal` |

### Examples

```bash
# Permissive run — GT metrics only (LAPA unavailable)
lapa-geom run /data/calvin --permissive --output-root outputs/

# Full run with caching and analysis
lapa-geom run /data/calvin \
  --dataset calvin \
  --split training \
  --model-type lapa_rgb \
  --embed-mode post_vq \
  --targets translation_mag_mm,gripper_disp_mm \
  --analyses spearman,linear_probe,mlp_probe,mi \
  --checkpoint /data/checkpoints/LAPA-7B-openx \
  --use-cache \
  --output-root outputs/

# Depth-only ablation, D-Diff encoding
lapa-geom run /data/calvin \
  --ablation-mode depth_only \
  --depth-encoding d_diff \
  --permissive \
  --output-root outputs/

# Subsample 200 samples, force recompute
lapa-geom run /data/calvin \
  --max-samples 200 \
  --force-recompute \
  --permissive \
  --output-root outputs/
```

---

## `inspect-dataset` — Preview samples

Print a summary of N samples from a dataset without running the pipeline.

```
lapa-geom inspect-dataset DATASET ROOT [OPTIONS]
```

| Argument | Description |
|---|---|
| `DATASET` | Dataset type (`calvin`) |
| `ROOT` | Dataset root directory |

| Flag | Default | Description |
|---|---|---|
| `--split TEXT` | `training` | Split to inspect |
| `--n INT` | `5` | Number of samples to print |

```bash
lapa-geom inspect-dataset calvin /data/calvin --split training --n 10
```

---

## `validate-dataset` — Check dataset structure

Validate that a dataset root is correctly structured for the given split.

```
lapa-geom validate-dataset DATASET ROOT [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `--split TEXT` | `training` | Split to validate |

```bash
lapa-geom validate-dataset calvin /data/calvin --split training
```

---

## `download-model` — Download a checkpoint

Placeholder command. No automatic download logic is implemented — place checkpoints manually.

```
lapa-geom download-model MODEL_TYPE [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `--destination PATH` | `./checkpoints` | Directory to save the checkpoint |

```bash
lapa-geom download-model lapa_rgb --destination checkpoints/
```

---

## `test-feature-extractor` — Smoke-test an extractor

Attempt to load a feature extractor and run it on a synthetic sample. Useful for diagnosing installation issues.

```
lapa-geom test-feature-extractor MODEL_TYPE [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `--checkpoint PATH` | None | Path to model checkpoint |

```bash
lapa-geom test-feature-extractor lapa_rgb
lapa-geom test-feature-extractor lapa_depth --checkpoint checkpoints/lapa.pt
```

**Expected output while LAPA is unavailable:**
```
Testing lapa_rgb...
  load() raised NotImplementedError: LAPA package not installed
```

---

## `compute-metrics` — Compute GT metrics standalone

Compute ground-truth metrics for a dataset without feature extraction or analysis.

```
lapa-geom compute-metrics DATASET ROOT [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `--split TEXT` | `training` | Split |
| `--n INT` | None | Limit sample count |
| `--flow / --no-flow` | `--no-flow` | Include optical flow computation |

```bash
lapa-geom compute-metrics calvin /data/calvin --split training --n 100 --flow
```

---

## `analyse` — Run analysis on pre-extracted features

Run analysis methods on existing feature and metric files without re-running the full pipeline.

```
lapa-geom analyse [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `--features-json PATH` | required | Path to serialised features (JSON) |
| `--metrics-json PATH` | required | Path to serialised metrics (JSON) |
| `--output-dir PATH` | required | Directory to write analysis results |
| `--model-type TEXT` | `lapa_rgb` | Model type label |
| `--embed-mode TEXT` | `post_vq` | Embed mode label |
| `--seq-mode TEXT` | `per_step` | Seq mode label |
| `--targets TEXT` | `translation_mag_mm` | Comma-separated targets |
| `--analyses TEXT` | `spearman,linear_probe` | Comma-separated analysis keys |
| `--test-frac FLOAT` | `0.2` | Test fraction for probes |
| `--seed INT` | `42` | Random seed |
| `--ridge-alpha FLOAT` | `1.0` | Ridge regularisation |
| `--mlp-hidden-dim INT` | `64` | MLP hidden layer size |
| `--mlp-max-iter INT` | `200` | MLP training iterations |
| `--mi-mode TEXT` | `continuous_embedding` | MI mode |
| `--mi-n-bins INT` | `4` | Target bins for `token_identity` mode |
| `--min-traj-steps INT` | `4` | Minimum trajectory steps for Spearman |

```bash
lapa-geom analyse \
  --features-json outputs/my_run/features/features_meta.json \
  --metrics-json  outputs/my_run/metrics/metrics_meta.json \
  --targets translation_mag_mm,gripper_disp_mm \
  --analyses spearman,linear_probe,mlp_probe,mi \
  --output-dir outputs/my_run/analysis/
```

---

## `sweep` — Parameter sweep across all analyses

Run all analysis methods in a single call.

```
lapa-geom sweep [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `--features-json PATH` | required | Features JSON |
| `--metrics-json PATH` | required | Metrics JSON |
| `--output-dir PATH` | required | Output directory |
| `--targets TEXT` | `translation_mag_mm` | Targets |
| `--analyses TEXT` | `spearman,linear_probe,mlp_probe,mi,rsa,umap` | Analyses |
| `--rsa-subsample INT` | `2000` | RSA subsample size |
| `--umap-neighbors INT` | `15` | UMAP `n_neighbors` |
| `--umap-min-dist FLOAT` | `0.1` | UMAP `min_dist` |
| `--umap-subsample INT` | `5000` | UMAP subsample size |

```bash
lapa-geom sweep \
  --features-json features_meta.json \
  --metrics-json  metrics_meta.json \
  --output-dir outputs/sweep/ \
  --analyses spearman,linear_probe,mlp_probe,mi,rsa,umap
```

---

## `umap` — UMAP projection

Compute a 2D UMAP projection of the feature space.

```
lapa-geom umap [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `--features-json PATH` | required | Features JSON |
| `--metrics-json PATH` | required | Metrics JSON |
| `--output-dir PATH` | required | Output directory |
| `--target TEXT` | `translation_mag_mm` | Target to colour by |
| `--n-neighbors INT` | `15` | UMAP `n_neighbors` |
| `--min-dist FLOAT` | `0.1` | UMAP `min_dist` |
| `--metric TEXT` | `euclidean` | Distance metric |
| `--seed INT` | `42` | Random seed |
| `--subsample INT` | None | Subsample before fitting |

```bash
lapa-geom umap \
  --features-json features_meta.json \
  --metrics-json  metrics_meta.json \
  --output-dir outputs/umap/ \
  --target translation_mag_mm \
  --subsample 2000
```

---

## Valid enum values

### `--embed-mode`
| Value | Description |
|---|---|
| `pre_vq` | VQGAN encoder output — 256-dim visual tokens |
| `post_vq` | LLaMA-2 action tokens — 4-dim latent action |

### `--seq-mode`
| Value | Description |
|---|---|
| `per_step` | Per-timestep features (default; required for step-level analysis) |
| `mean` | Mean-pooled over trajectory |
| `last` | Last step only |

### `--ablation-mode`
| Value | Extractors used |
|---|---|
| `rgb_only` | `LapaRgbExtractor` only (default) |
| `depth_only` | `LapaDepthExtractor` only |
| `rgb_depth` | Both; feature vectors concatenated |

### `--depth-encoding`
| Value | Channels | Description |
|---|---|---|
| `d_concat` | 2 + pad | depth_t and depth_t1 stacked |
| `d_diff` | 3 | depth_t, depth_t1, and their difference ← recommended |
| `d_normal` | 6 | Surface normal maps for both frames |

### `--analyses` keys
`spearman` · `linear_probe` · `mlp_probe` · `mi` · `rsa` · `umap`

### `--mi-mode`
`continuous_embedding` (default) · `token_identity`

---

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success, or partial when `--permissive` |
| `1` | Validation failure, dataset not found, or extraction failed in `--strict` mode |
