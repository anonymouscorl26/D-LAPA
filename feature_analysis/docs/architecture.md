# Architecture

> System design, data contracts, module boundaries, and failure philosophy for `lapa-geo-correlation`.

---

## Module map

```
src/lapa_geom/
│
├── config.py               ← Pydantic configs + all enumerations (single source of truth)
├── cli.py                  ← Typer CLI; thin dispatcher, no business logic
│
├── data/                   ── Dataset layer ──────────────────────────────────
│   ├── base.py             ← BaseDatasetAdapter ABC (iter, len, validate)
│   ├── calvin_adapter.py   ← CALVIN dataset adapter
│   └── sample.py           ← FramePairSample — the universal data contract
│
├── features/               ── Feature extraction layer ──────────────────────
│   ├── base.py             ← BaseFeatureExtractor ABC + FeatureVector
│   ├── _lapa_runner.py     ← Shared JAX/LAPA helpers (lazy imports)
│   ├── lapa_rgb_extractor.py   ← RGB → LAPA features
│   ├── lapa_depth_extractor.py ← Depth → pseudo-RGB → LAPA features
│   ├── depth_preprocessing.py  ← Pure D-Concat / D-Diff / D-Normal encoding
│   ├── fusion.py           ← concat_features(), FusedFeatureExtractor
│   └── modality_ablation.py    ← ModalityAblationRunner (orchestrates streams)
│
├── metrics/                ── Ground-truth computation layer ─────────────────
│   └── gt_computer.py      ← GroundTruthComputer + GroundTruthMetrics
│
├── analysis/               ── Statistical analysis layer ─────────────────────
│   ├── base.py             ← AlignedData, align_features_metrics(), extract_target()
│   ├── schemas.py          ← Pydantic result schemas (all analyses)
│   ├── spearman.py         ← SpearmanAnalyzer
│   ├── linear_probe.py     ← LinearProbeAnalyzer (Ridge regression)
│   ├── mlp_probe.py        ← MLPProbeAnalyzer + run_probe_bundle()
│   ├── mi.py               ← MIAnalyzer (mutual information)
│   ├── umap_vis.py         ← UMAPAnalyzer
│   ├── rsa.py              ← RSAAnalyzer (supplementary)
│   ├── runner.py           ← AnalysisRunner — orchestrates all analyses
│   └── reporting.py        ← Report generation helpers
│
├── pipeline/               ── Orchestration layer ─────────────────────────────
│   ├── run_pipeline.py     ← PipelineRunner (end-to-end), PipelineStatus, PipelineResult
│   ├── manifest.py         ← RunManifest, build_manifest(), write_manifest()
│   ├── cache.py            ← CacheStore, CacheKey, make_*_cache_key()
│   └── artifacts.py        ← save/load helpers for metrics and features
│
└── utils/                  ── Utilities ───────────────────────────────────────
    ├── download.py         ← resolve_checkpoint(), checkpoint registry
    ├── io.py               ← make_output_dir()
    ├── logging.py          ← Logging configuration
    ├── runtime_checks.py   ← lapa-geom check-runtime
    ├── seed.py             ← Reproducible seeding
    └── timestamps.py       ← make_run_id(), now_str()
```

---

## Data contracts

Three narrow contracts pass data between layers. No layer reaches into another's internals.

### `FramePairSample` — the universal unit of data

Every dataset adapter produces `FramePairSample` objects. Every downstream module consumes them.

```python
FramePairSample(
    rgb_t         # (H, W, 3) uint8  — primary camera at time t
    rgb_t1        # (H, W, 3) uint8  — primary camera at time t+1
    depth_t       # (H, W) float32   — depth at t,   or None
    depth_t1      # (H, W) float32   — depth at t+1, or None
    robot_obs_t   # (15,) float32    — robot state at t,   or None
    robot_obs_t1  # (15,) float32    — robot state at t+1, or None
    action_t      # dataset-specific action, or None
    trajectory_id # str
    timestep      # int
    dataset_name  # str
    sample_id     # str — globally unique within a run
)
```

**Pydantic-enforced invariants:**
- `rgb_t` and `rgb_t1` must have identical shapes.
- `depth_t` / `depth_t1` are always both present or both `None`.
- `robot_obs_t` / `robot_obs_t1` are always both present or both `None`.

No module outside `data/` imports a dataset-specific type. All downstream code works through `FramePairSample` only.

---

### `GroundTruthMetrics` — per-sample geometric measurements

Output of `GroundTruthComputer`. One record per sample.

```python
GroundTruthMetrics(
    sample_id
    dataset_name
    translation_mag_m      # float | None — Euclidean XYZ displacement (metres)
    translation_mag_mm     # float | None — same, millimetres
    gripper_disp_m         # float | None — gripper opening change (metres)
    gripper_disp_mm        # float | None — same, millimetres
    depth_change_mag       # float | None — mean absolute depth diff (native units)
    optical_flow_mag       # float | None — mean L2 optical flow norm (pixels)
)
```

Fields are `None` when the required modality was absent or the metric was disabled. In strict mode a missing modality raises `ValueError`; in permissive mode the field is `None`.

---

### `FeatureVector` — per-sample extracted representation

Output of any feature extractor. One record per sample.

```python
FeatureVector(
    features      # np.ndarray (feature_dim,)
    embed_mode    # 'pre_vq' | 'post_vq'
    seq_mode      # 'per_step' | 'mean' | 'last'
    sample_id     # str
    dataset_name  # str
    model_type    # 'lapa_rgb' | 'lapa_depth' | 'lapa_rgb+lapa_depth'
    metadata      # dict — arbitrary extra info
)
```

`feature_dim` is a computed property (`features.shape[-1]`). For `FusionMode.RGB_DEPTH`, the feature array is the concatenation of both streams, and `model_type = 'lapa_rgb+lapa_depth'`.

---

### Analysis result schemas

All results are Pydantic models from `analysis/schemas.py`, serialisable to JSON via `.model_dump()`:

| Schema | Primary metric | Notes |
|---|---|---|
| `SpearmanResult` | `mean_trajectory_rho` | Also records `global_rho`, `n_trajectories` |
| `LinearProbeResult` | `r2` | `baseline_mae` for sanity checking |
| `MLPProbeResult` | `r2` | Nonlinear upper bound |
| `ProbeBundleResult` | `r2_gap` | `mlp_r2 − linear_r2` — measures nonlinear structure |
| `MIResult` | `mi_bits` | Model-free dependence estimate |
| `UMAPResult` | `n_samples` | Descriptive only; `supplementary=True` implicit |
| `RSAResult` | `rsa_score` | `supplementary=True` always set |
| `AnalysisResults` | — | Container for all of the above per-run |

---

## Layer responsibilities

### `data/` — Dataset adapters

- Map raw dataset files into a stream of `FramePairSample` objects.
- Must implement `BaseDatasetAdapter`: `__iter__`, `__len__`, `validate()`.
- Must never expose dataset-specific types to callers.
- Stride and `max_samples` filtering live inside the adapter.

### `metrics/` — Ground-truth computation

- Pure computation: no model loading, no file I/O.
- `GroundTruthComputer` is constructed from `MetricConfig` (flags + settings).
- Robot-obs layout is fixed per dataset (CALVIN: 15-element vector, indices `[0:3]` = XYZ, `[6]` = gripper).
- Optical flow uses OpenCV Farnebäck by default.

### `features/` — Feature extraction

Three sub-layers:

1. **Individual extractors** (`LapaRgbExtractor`, `LapaDepthExtractor`): each implements `BaseFeatureExtractor` with `load()` + `extract()`.
2. **Depth preprocessing** (`depth_preprocessing.py`): pure stateless functions. Fully independent of any model.
3. **Ablation runner** (`modality_ablation.py`): orchestrates multi-stream extraction and concatenation. Captures load failures without re-raising; routes based on `FusionMode`.

### `analysis/` — Statistical analysis

- `align_features_metrics()` joins `FeatureVector` and `GroundTruthMetrics` lists by `sample_id`.
- Each analyser is stateless: construct → call `compute()` → get a result schema.
- `AnalysisRunner` orchestrates all enabled analyses; isolates per-analysis errors so one failure does not block others.

### `pipeline/` — End-to-end orchestration

- `PipelineRunner.run(cfg)` is the single entry point for a full run.
- Accepts optional factory callables so tests can inject lightweight mocks.
- Cache and manifest writing are handled inside `run()`.

---

## Why the design is modular

Each layer has a single responsibility and communicates through narrow data contracts. This means:

- You can add a new dataset without touching feature extractors or analysis code.
- You can add a new analysis without touching the dataset or metrics layer.
- You can test each layer in isolation with synthetic data.
- The pipeline never silently swallows errors — it captures them and records them in the manifest.

---

## Intentional loud failures

| Boundary | Failure | Mode |
|---|---|---|
| `LapaRgbExtractor.load()` | `NotImplementedError` | LAPA package unavailable |
| `LapaDepthExtractor.load()` | `NotImplementedError` or `FileNotFoundError` | Package absent or no checkpoint |
| `FramePairSample` construction | `ValidationError` | Shape mismatch on rgb_t/rgb_t1 |
| `concat_features()` | `ValueError` | `sample_id` mismatch between streams |
| `ModalityAblationRunner` construction | `ValueError` | Missing required extractor |
| `PipelineRunner.run()` with bad root | `PipelineError` | Not caught internally |
| `GroundTruthComputer` in strict mode | `ValueError` | Missing required modality |

These failures are documented in tests and surfaced clearly in `run_manifest.json`.

---

## Configuration model hierarchy

All config is defined in `config.py` as Pydantic `BaseModel` subclasses:

```
PipelineConfig
├── DatasetConfig      name, root, split, max_samples, stride
├── FeatureConfig      model_type, embed_mode, seq_mode, depth_encoding,
│                      fusion_mode, checkpoint_path, checkpoint_url, device
├── MetricConfig       compute_* flags, depth_region, flow_method, …
├── AnalysisConfig     enabled analyses, probe settings, MI mode, UMAP params
├── CacheConfig        enabled, root, force_recompute
└── OutputConfig       output_root, run_name
```

All enum values are lowercase string aliases (`EmbedMode.POST_VQ = "post_vq"`) so CLI flags map directly to config fields without translation.
