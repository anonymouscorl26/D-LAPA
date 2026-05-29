# Limitations and Deferred Work

> An honest account of what does not work yet, what is partially implemented, and what is explicitly out of scope.

---

## Feature extraction — blocked on upstream LAPA package

**Status: structurally complete, runtime-limited**

`LapaRgbExtractor` and `LapaDepthExtractor` have:
- Complete interfaces (`load()` / `extract()`)
- Cache keys, manifest fields, and ablation orchestration
- 617 passing tests

But their `load()` methods raise `NotImplementedError` because the upstream LAPA model package is not publicly available as a pip package.

**Impact:**
- All three ablation modes (`rgb_only`, `depth_only`, `rgb_depth`) cannot produce feature vectors until the LAPA package is installed.
- GT metric computation works independently — no model required.
- Depth preprocessing (D-Concat, D-Diff, D-Normal) works independently.
- Analysis (Spearman, probes, MI, UMAP, RSA) works on any pre-extracted features loaded via `lapa-geom analyse`.

**Integration steps when the LAPA package becomes available:**

1. Install the package into the project venv.
2. Edit `LapaRgbExtractor.load()` to call `lapa.model.load(checkpoint_path)`.
3. Edit `LapaDepthExtractor.load()` similarly.
4. Assign the loaded model to `self._model`.
5. The rest of the pipeline requires no changes.

---

## Checkpoint management — placeholder

**Status: placeholder only**

`lapa-geom download-model` is a placeholder command. There is no automatic checkpoint download or management. Checkpoints must be placed manually and referenced with `--checkpoint`.

`checkpoint_path` and `checkpoint_url` are recorded in the manifest but no validation or download logic exists beyond storing the configured values.

---

## Datasets — CALVIN only

**Status: one adapter implemented**

Only the CALVIN manipulation dataset adapter is implemented. The `BaseDatasetAdapter` interface is designed for extension — see [CONTRIBUTING.md](../CONTRIBUTING.md).

**CALVIN adapter known limitations:**
- Supports `training` and `validation` splits only.
- Assumes the directory layout produced by the official CALVIN data pipeline.
- No automatic re-indexing when the dataset changes.
- No mechanism to validate depth availability before starting a full run.

---

## Depth availability — per-sample optional

**Status: per-sample optional, no pre-run validation**

Depth frames are optional in `FramePairSample`. When a dataset does not provide depth:
- `depth_change_mag` is `None` in GT metrics.
- Depth-based extractors (`depth_only`, `rgb_depth`) are skipped or recorded as failed.

There is no mechanism to validate depth availability across the full dataset before starting a run. The `validate-dataset` command only checks directory structure, not depth frame presence.

---

## Optical flow — expensive and optional

**Status: working but disabled by default**

`compute_optical_flow=False` is the default in `MetricConfig` because the Farnebäck method is CPU-intensive. Enabling it with `--flow` significantly increases runtime.

**Limitations:**
- Only the Farnebäck algorithm is implemented (`FlowMethod.FARNEBACK`).
- No GPU-accelerated flow (RAFT, FlowNet2) is supported.
- Flow is computed on the full frame; no region masking.
- Flow magnitude is a scalar (mean L2 norm) — spatial structure is discarded.

---

## Analysis — no longitudinal tracking

**Status: by design**

The analysis layer computes correlation metrics on a **single run's** features and metrics. It does not implement:
- Longitudinal comparison across multiple runs automatically.
- Experiment tracking or logging to external services.
- Statistical significance testing across runs (e.g. paired t-tests).

For multi-run comparison, load `run_manifest.json` and `analysis_results.json` files manually. See [reproducibility.md](reproducibility.md).

---

## Modality fusion — concatenation only

**Status: working but limited**

`FusionMode.RGB_DEPTH` concatenates RGB and depth feature vectors along the feature dimension. No attention-based or learned fusion is implemented. The concatenated vector has twice the feature dimension.

---

## UMAP and RSA — supplementary only

By design, UMAP and RSA are not used as primary decision criteria. They are supplementary diagnostic tools and their result schemas explicitly mark `supplementary=True`.

**UMAP limitation:** Results are sensitive to `n_neighbors` and `min_dist` hyperparameters. Do not draw strong conclusions from UMAP projections without hyperparameter sensitivity analysis.

**RSA limitation:** RDMs scale as O(n²) — `subsample_size` (default 2000) is applied before constructing them to keep runtime manageable.

---

## Summary table

| Limitation | Severity | Workaround |
|---|---|---|
| Feature extraction blocked (no LAPA package) | High | Use `--permissive`; analyse pre-extracted features when available |
| No checkpoint download | Medium | Download manually; set `--checkpoint` |
| CALVIN only | Medium | Implement `BaseDatasetAdapter` for new datasets |
| No depth pre-run validation | Low | Run with `--permissive` and check manifest |
| Optical flow slow | Low | Disable (default); enable only when needed |
| RGB+Depth fusion is concatenation only | Low | Acceptable for ablation; learned fusion is future work |
