# Analysis Methods

> Every analysis available through `lapa-geom`, what it measures, how to interpret results, and which are primary vs supplementary.

---

## Overview

| Method | CLI key | Primary? | Primary metric |
|---|---|---|---|
| Spearman rank correlation | `spearman` | ✅ Yes | `mean_trajectory_rho` |
| Linear probe (Ridge) | `linear_probe` | ✅ Yes | `r2` |
| MLP probe | `mlp_probe` | ✅ Yes | `r2` (nonlinear upper bound) |
| Mutual information | `mi` | ✅ Yes | `mi_bits` |
| UMAP projection | `umap` | Supplementary | Visual only |
| RSA | `rsa` | Supplementary | Structural comparison |

> **RSA and UMAP do not drive decisions** about which representations are better. They are supplementary diagnostic tools. Their result schemas mark `supplementary=True` to make this explicit.

---

## Spearman Rank Correlation

**Module:** `lapa_geom.analysis.spearman.SpearmanAnalyzer`

**What it measures:** Rank correlation between the L2 norm of the feature vector and a scalar ground-truth target.

**Design choice:** High-dimensional feature vectors are reduced to a scalar (L2 norm) before computing correlation. This tests whether *representation magnitude* tracks *physical magnitude*.

**Primary metric:** `mean_trajectory_rho` — per-trajectory rho values are averaged. Trajectories with fewer than `min_steps` (default 4) samples are excluded.

**Reference metric:** `global_rho` — computed by pooling all samples. Can be inflated by cross-trajectory structure; not the primary decision criterion.

**Output schema:**

```json
{
  "global_rho": 0.612,
  "global_p_value": 0.0001,
  "mean_trajectory_rho": 0.483,
  "std_trajectory_rho": 0.21,
  "n_trajectories": 45,
  "n_trajectories_excluded": 3,
  "target_name": "translation_mag_mm",
  "model_type": "lapa_rgb"
}
```

**Interpretation guide:**

| `mean_trajectory_rho` | Interpretation |
|---|---|
| > 0.5 | Strong within-trajectory structure |
| 0.3 – 0.5 | Meaningful within-trajectory structure |
| < 0.3 | Weak or negligible |
| High global, low trajectory | Model separates trajectories but does not track motion within them |

---

## Linear Probe (Ridge Regression)

**Module:** `lapa_geom.analysis.linear_probe.LinearProbeAnalyzer`

**What it measures:** How well a linear model can predict the target from the feature vector.

**Protocol:**
- Stratified train/test split (default 80/20) by trajectory.
- Ridge regression (`sklearn.linear_model.Ridge`), default `alpha=1.0`.
- Baseline: constant predictor (mean of training targets).

**Output schema:**

```json
{
  "r2": 0.41,
  "mae": 3.2,
  "baseline_mae": 5.5,
  "n_train": 4320,
  "n_test": 1080
}
```

**Interpretation guide:**

| Field | Good signal |
|---|---|
| `r2` | Higher is better (max 1.0) |
| `mae < baseline_mae` | Model beats the constant predictor |
| Low `r2` | May indicate nonlinear structure (see MLP probe gap) |

---

## MLP Probe

**Module:** `lapa_geom.analysis.mlp_probe.MLPProbeAnalyzer`

**What it measures:** Nonlinear predictability of the target from features using a small MLP (`sklearn.neural_network.MLPRegressor`).

**Protocol:** Same train/test split as linear probe. Configurable hidden dimension and iteration count.

**Combined with linear probe:** `run_probe_bundle()` returns a `ProbeBundleResult` containing both results plus `r2_gap = mlp_r2 − linear_r2`. A large gap indicates nonlinear structure in the representation that a linear model cannot capture.

**Output schema:**

```json
{
  "linear": { "r2": 0.41, "mae": 3.2, "baseline_mae": 5.5, ... },
  "mlp":    { "r2": 0.58, "mae": 2.7 },
  "r2_gap": 0.17
}
```

---

## Mutual Information

**Module:** `lapa_geom.analysis.mi.MIAnalyzer`

**What it measures:** Statistical dependence between features and target, without assuming a functional form.

**Two modes** (set via `--mi-mode`):

| Mode | Feature treatment | Target treatment | sklearn function |
|---|---|---|---|
| `continuous_embedding` | Each column separately | Raw continuous values | `mutual_info_regression` |
| `token_identity` | Argmax → integer code | Binned into `n_bins` equal-frequency bins | `mutual_info_classif` |

`continuous_embedding` is appropriate for dense floating-point vectors (the common case). The reported MI is the mean across all feature dimensions.

`token_identity` is appropriate when model output is a discrete token index (e.g. VQ-VAE post-VQ codes).

**Output schema:**

```json
{
  "mi_bits": 0.38,
  "mode": "continuous_embedding",
  "target_name": "translation_mag_mm"
}
```

**Interpretation:** MI > 0 means features carry statistically detectable information about the target. Absolute values in bits are not easily comparable across models or targets; relative comparisons within the same run are meaningful.

---

## UMAP Projection

**Module:** `lapa_geom.analysis.umap_vis.UMAPAnalyzer`

**Status:** Supplementary — no p-values, no ranking.

**Requirements:** `umap-learn` must be installed (`pip install umap-learn`). Skipped with a warning if absent.

**Configuration:**

| Parameter | Default | Description |
|---|---|---|
| `n_neighbors` | 15 | UMAP locality |
| `min_dist` | 0.1 | UMAP spread |
| `metric` | `euclidean` | Distance metric |
| `subsample` | None | Random subsample size before fitting |

**Output:** `UMAPResult` schema + CSV of 2D coordinates and target values written to the run's analysis directory.

**Interpretation:** Useful for checking visible cluster structure correlated with the target. UMAP projections are sensitive to hyperparameters — do not use to draw strong conclusions.

---

## RSA — Representational Similarity Analysis

**Module:** `lapa_geom.analysis.rsa.RSAAnalyzer`

**Status:** Supplementary only. Not used as a primary decision criterion.

**What it measures:** Whether the pairwise distance structure of the feature space mirrors the pairwise distance structure of the target space.

**Protocol:**
1. Construct a Representational Dissimilarity Matrix (RDM) from features (Euclidean distance).
2. Construct a target RDM from target values.
3. Compute Spearman ρ between the two vectorised RDMs.

Because RDMs scale as O(n²), `subsample_size` (default 2000) is applied before constructing them.

**Output schema:**

```json
{
  "rsa_score": 0.24,
  "p_value": 0.003,
  "n_samples": 2000,
  "feature_metric": "euclidean",
  "target_metric": "euclidean",
  "supplementary": true
}
```

`"supplementary": true` is always set to document that this is not a primary analysis.

---

## Feature–metric alignment

Before any analysis runs, `align_features_metrics()` joins `FeatureVector` and `GroundTruthMetrics` lists by `sample_id`. Samples present in only one list are dropped.

`extract_target(aligned, target_name)` extracts a named target column as a numpy array.

**Valid target names** (from `GroundTruthMetrics`):

| Name | Units | Required modality |
|---|---|---|
| `translation_mag_m` | metres | `robot_obs` |
| `translation_mag_mm` | millimetres | `robot_obs` |
| `gripper_disp_m` | metres | `robot_obs` |
| `gripper_disp_mm` | millimetres | `robot_obs` |
| `depth_change_mag` | native depth units | depth frames |
| `optical_flow_mag` | pixels | RGB frames |

---

## AnalysisRunner

`AnalysisRunner.run(aligned, targets, analyses, cfg, out_dir, run_id)` runs all enabled analyses for all enabled targets. Error isolation ensures one failing analysis does not block others.

**Outputs written:**
- `{out_dir}/spearman_{target}.json` — one per enabled target
- `{out_dir}/probe_{target}.json`
- `{out_dir}/mi_{target}.json`
- `{out_dir}/rsa_{target}.json`
- `{out_dir}/umap_{target}/umap_result.json` + `umap_coords.csv`
- `{out_dir}/analysis_results.json` — combined all-results container
- `{out_dir}/summary.csv` — one row per `(target, analysis)`
