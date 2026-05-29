<div align="center">

# LAPA-Geo-Correlation

**Measure how well LAPA latent action representations correlate with geometric ground-truth motion.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://python.org)
[![Tests](https://img.shields.io/badge/Tests-617%20passing-brightgreen?logo=pytest)](tests/)
[![JAX](https://img.shields.io/badge/Backend-JAX%20%2B%20CUDA12-orange?logo=nvidia)](https://github.com/google/jax)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](Dockerfile)

*Translation · Gripper displacement · Depth change · Optical flow magnitude*

</div>

---

## What is this?

This repository implements a **modular evaluation pipeline** for the D-LAPA research project. Given a manipulation dataset and a LAPA checkpoint, it:

1. **Extracts latent action features** from RGB or depth frames using the 7B-parameter LAPA-7B-openx model (VQGAN + LLaMA-2).
2. **Computes geometric ground-truth metrics** — end-effector translation, gripper displacement, depth change, optical flow magnitude.
3. **Runs a correlation analysis suite** — Spearman ρ, linear/MLP probes, mutual information, UMAP, and RSA — to measure how much geometric signal the latent space encodes.

> **Without LAPA installed:** the pipeline runs in `--permissive` mode, computes GT metrics, and records feature extraction errors in the manifest. All 617 tests pass in this state.

---

## Pipeline overview

```
┌────────────────────────────────────────────────────────────────────────────┐
│                         lapa-geo-correlation                               │
│                                                                            │
│  ┌──────────────┐    ┌────────────────────┐    ┌──────────────────────┐   │
│  │   Dataset    │───▶│  Ground-Truth       │───▶│  Analysis Suite      │   │
│  │   Loader     │    │  Metrics           │    │                      │   │
│  │              │    │  ─────────────     │    │  ┌────────────────┐  │   │
│  │  CALVIN      │    │  translation_mag   │    │  │ Spearman ρ     │  │   │
│  │  (LeRobot,   │    │  gripper_disp      │    │  │ Ridge probe    │  │   │
│  │   OXE, etc.) │    │  depth_change      │    │  │ MLP probe      │  │   │
│  └──────────────┘    │  optical_flow_mag  │    │  │ Mutual Info    │  │   │
│          │           └────────────────────┘    │  │ UMAP / RSA     │  │   │
│          │                                     │  └────────────────┘  │   │
│          ▼                                     └──────────────────────┘   │
│  ┌──────────────────────────────────────────┐           ▲                 │
│  │   Feature Extraction                     │───────────┘                 │
│  │                                          │                             │
│  │  ┌────────────┐   ┌───────────────────┐  │                             │
│  │  │ LAPA RGB   │   │  LAPA Depth       │  │                             │
│  │  │ Extractor  │   │  Extractor        │  │                             │
│  │  │            │   │  ┌─────────────┐  │  │                             │
│  │  │ VQGAN      │   │  │ D-Diff      │  │  │                             │
│  │  │ (256 tok.) │   │  │ D-Concat    │  │  │                             │
│  │  │ LLaMA-2 7B │   │  │ D-Normal    │  │  │                             │
│  │  │ (4 tokens) │   │  └─────────────┘  │  │                             │
│  │  └────────────┘   └───────────────────┘  │                             │
│  │   Ablation: rgb_only │ depth_only │ rgb_depth                          │
│  └──────────────────────────────────────────┘                             │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## LAPA model internals

LAPA is a **JAX-based** robot foundation model. The architecture has **two quantization-adjacent stages** that produce four distinct feature taps:

```
Input image (H×W×3 uint8)
      │
      ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         LAPA-7B-openx                                   │
│                                                                         │
│  ┌───────────────────────────────────┐                                  │
│  │  VQGAN Encoder  (stage 1)         │                                  │
│  │  quant_conv → z_e (16×16×64)     │ ← embed_mode=pre_vq  → (64,)     │
│  │  VQ nearest-neighbour → z_q       │ ← embed_mode=post_vq → (64,)     │
│  │  → 256 discrete token indices     │                                  │
│  └──────────────┬────────────────────┘                                  │
│                 │ 256 int tokens                                         │
│                 ▼                                                        │
│  ┌─────────────────────────────────────────────────────────┐            │
│  │  LLaMA-2 7B trunk  (stage 2)                            │            │
│  │  32 transformer blocks                                  │            │
│  │  → h (before ln_f)  ← embed_mode=pre_mlp  → (4096,)   │            │
│  │  ln_f(h) (after ln_f) ← embed_mode=mlp_last → (4096,) │            │
│  │  delta_head → 4 discrete action tokens                  │            │
│  └─────────────────────────────────────────────────────────┘            │
└─────────────────────────────────────────────────────────────────────────┘
```

| `embed_mode` | Stage | Shape | What it captures |
|---|---|---|---|
| `pre_vq` | VQGAN (after `quant_conv`, before codebook lookup) | `(64,)` | Continuous visual latent z_e, mean-pooled over 16×16 spatial grid |
| `post_vq` | VQGAN (selected codebook embedding z_q) | `(64,)` | Quantized visual code, mean-pooled; discrete in ID space, continuous in embedding space |
| `pre_mlp` | LLaMA-2 trunk (before final `ln_f` RMSNorm) | `(4096,)` | Deep transformer hidden state at `<delta>` slot; encodes action-predictive context |
| `mlp_last` | LLaMA-2 trunk (after `ln_f`, before `delta_head`) | `(4096,)` | Same position, post-normalization; direct input to the action prediction head |

> **Important:** `pre_mlp` / `mlp_last` are **not** pre-VQ / post-VQ in the VQ-VAE sense.
> They are LLaMA-2 trunk activations that sit **32 transformer blocks downstream** of the
> VQGAN codebook lookup. The names refer to their position relative to the delta_head MLP, not
> to the quantization step.

For the **LAQ depth model** (`model_type=lapa_depth`, `--model-type lapa_depth`):

| `embed_mode` | Stage | Shape | What it captures |
|---|---|---|---|
| `pre_vq` | LAQ temporal encoder output (before NSVQ) | `(1024,)` | Continuous depth-motion latent |
| `post_vq` | LAQ NSVQ codebook embeddings (4 × 32, flattened) | `(128,)` | Quantized depth-motion code |


| `seq_mode` | Shape | Use case |
|---|---|---|
| `per_step` | `(256,)` or `(4,)` | Step-level correlation (default) |
| `mean` | `(1,)` | Trajectory-level summaries |
| `last` | `(1,)` | Causal last-step feature |

---

## How weights are loaded

Weight loading goes through two layers:

### 1 — `resolve_checkpoint()` → local path

```
FeatureConfig.checkpoint_path  ─────────────────────────────────────────┐
  (set to a local directory)                                             │
                                                                         ▼
FeatureConfig.checkpoint_url  ──▶  download to cache_dir  ──▶  local path
  (set to a URL)                                                         │
                                                                         │
model_type registry lookup  ─────────────────────────────────────────────┘
  (future: auto-download)
```

The resolved path **must be a directory** containing three components:

```
lapa_checkpoints/
├── tokenizer.model      # SentencePiece vocabulary (LLaMA-2)
├── vqgan/               # VQGAN checkpoint directory
└── params/              # LLaMA-2 parameter checkpoint directory
```

### 2 — `build_lapa_inference(ckpt_dir)` → `LAPAInference`

```python
# src/lapa_geom/features/_lapa_runner.py

from latent_pretraining.inference import LAPAInference   # JAX
from latent_pretraining.delta_llama import VideoLLaMAConfig
from tux import JaxDistributedConfig, set_random_seed

model = LAPAInference(
    image_size=256,
    tokens_per_delta=4,
    vqgan_checkpoint="lapa_checkpoints/vqgan",
    vocab_file="lapa_checkpoints/tokenizer.model",
    load_checkpoint="params::lapa_checkpoints/params",
    mesh_dim="1,-1,1,1",     # single-device mesh
    dtype="float32",
    load_llama_config="7b",
    ...
)
```

`LAPAInference` is the class from the **official LAPA repository**
(`latent_pretraining/inference.py`).  It loads all weights at construction
time via JAX's parameter loading utilities.

### Loading weights locally

Yes — **fully supported and recommended** for offline/HPC use.  Set
`checkpoint_path` in `FeatureConfig` to a local directory:

```python
from lapa_geom.config import FeatureConfig, EmbedMode
from lapa_geom.features.lapa_rgb_extractor import LapaRgbExtractor
from pathlib import Path

config = FeatureConfig(
    checkpoint_path=Path("/data/checkpoints/LAPA-7B-openx"),
    embed_mode=EmbedMode.POST_VQ,
)
extractor = LapaRgbExtractor(config)
extractor.load()   # reads entirely from /data/checkpoints/LAPA-7B-openx/
```

As long as the directory has `tokenizer.model`, `vqgan/`, and `params/`,
no network access is needed at all.

---

---

## Installation

### Option A — Docker (recommended)

```bash
git clone https://github.com/tuananhroman/LAPA-Geo-Correlation.git
cd lapa-geo-correlation

# CPU (core pipeline, no model)
docker compose run lapa-geom --help

# GPU / LAPA-runtime (build once, then run)
docker compose run lapa-geom-gpu check-runtime
```

Mount your data and output directories via `docker-compose.yml` volume entries.

### Option B — Local install

#### 1 — Clone and install the core package

```bash
git clone https://github.com/tuananhroman/LAPA-Geo-Correlation.git
cd lapa-geo-correlation
git submodule update --init        # pulls vendor/lapa

python3 -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"            # core + test extras
```

#### 2 — LAPA runtime dependencies (GPU feature extraction only)

```bash
# JAX with CUDA 12 — pinned version used by LAPA
pip install "jax[cuda12]==0.4.23" \
  --find-links https://storage.googleapis.com/jax-releases/jax_cuda_releases.html

pip install flax==0.7.0 optax==0.1.7 chex==0.1.82 einops \
    "transformers==4.29.2" "datasets==2.13.0" tqdm ml_collections \
    sentencepiece Pillow "scipy>=1.11" albumentations tiktoken

pip install git+https://github.com/lhao499/tux.git
```

The vendored `latent_pretraining` package at `vendor/lapa` is added to
`sys.path` automatically on first import — no `PYTHONPATH` export needed.

#### 3 — Download checkpoint weights

```bash
mkdir -p lapa_checkpoints && cd lapa_checkpoints

# SentencePiece tokenizer (~300 MB)
wget https://huggingface.co/latent-action-pretraining/LAPA-7B-openx/resolve/main/tokenizer.model

# VQGAN image tokenizer (~1 GB)
wget -r --no-parent \
  https://huggingface.co/latent-action-pretraining/LAPA-7B-openx/resolve/main/vqgan/

# LLaMA-2 7B parameter checkpoint (~13 GB)
wget -r --no-parent \
  https://huggingface.co/latent-action-pretraining/LAPA-7B-openx/resolve/main/params/
```

Expected directory structure:

```
lapa_checkpoints/
├── tokenizer.model
├── vqgan/
└── params/
```

Set `FeatureConfig.checkpoint_path` to this directory. **No network access is needed after this point.**

---

---

## Depth encoding

Depth frames are encoded into pseudo-RGB tensors before passing to LAPA's VQGAN (which expects `uint8` RGB). Three strategies are available:

```
Raw depth pair: (depth_t, depth_t1)  →  shape (H, W) float32 each
        │
        ├── d_diff   → [depth_t, depth_t1, depth_t1 − depth_t]   (3 ch)  ← recommended
        ├── d_concat → [depth_t, depth_t1, zeros]                (2 ch + pad)
        └── d_normal → [nx_t, ny_t, nz_t, nx_t1, ny_t1, nz_t1]  (6 ch, surface normals)
        │
        ▼
  Per-channel min-max normalise → uint8 [0, 255]  (H × W × 3)
        │
        ▼
  LAPA VQGAN → 256 visual tokens → LLaMA-2 → 4 action tokens
```

| Encoding | Channels | Signal | Recommended for |
|---|---|---|---|
| `d_diff` | 3 | Absolute depth + temporal change | Most experiments |
| `d_concat` | 2+pad | Absolute depth only | Ablation baseline |
| `d_normal` | 6 | Surface orientation change | Surface-geometry hypotheses |

---

---

## Repository structure

```
lapa-geo-correlation/
├── src/lapa_geom/
│   ├── cli.py                       # Typer CLI entry point (lapa-geom)
│   ├── config.py                    # Pydantic configs + all enumerations
│   ├── data/
│   │   ├── base.py                  # BaseDatasetAdapter ABC
│   │   ├── calvin_adapter.py        # CALVIN dataset adapter
│   │   └── sample.py                # FramePairSample — universal data contract
│   ├── features/
│   │   ├── _lapa_runner.py          # JAX/LAPA helpers (lazy imports)
│   │   ├── lapa_rgb_extractor.py    # RGB → LAPA features
│   │   ├── lapa_depth_extractor.py  # Depth → pseudo-RGB → LAPA features
│   │   ├── depth_preprocessing.py   # Pure D-Concat/D-Diff/D-Normal encoding
│   │   ├── modality_ablation.py     # ModalityAblationRunner
│   │   ├── fusion.py                # concat_features(), FusedFeatureExtractor
│   │   └── base.py                  # BaseFeatureExtractor, FeatureVector
│   ├── metrics/
│   │   └── gt_computer.py           # GroundTruthComputer, GroundTruthMetrics
│   ├── analysis/
│   │   ├── spearman.py              # SpearmanAnalyzer
│   │   ├── linear_probe.py          # LinearProbeAnalyzer (Ridge)
│   │   ├── mlp_probe.py             # MLPProbeAnalyzer + run_probe_bundle()
│   │   ├── mi.py                    # MIAnalyzer (mutual information)
│   │   ├── umap_vis.py              # UMAPAnalyzer
│   │   ├── rsa.py                   # RSAAnalyzer (supplementary)
│   │   ├── runner.py                # AnalysisRunner — orchestrates all analyses
│   │   ├── reporting.py             # Report generation
│   │   ├── schemas.py               # Pydantic result schemas
│   │   └── base.py                  # AlignedData, align_features_metrics()
│   ├── pipeline/
│   │   ├── run_pipeline.py          # PipelineRunner — end-to-end orchestrator
│   │   ├── manifest.py              # RunManifest, build/write helpers
│   │   ├── cache.py                 # CacheStore, CacheKey, make_*_cache_key()
│   │   └── artifacts.py             # save/load helpers for metrics and features
│   └── utils/
│       ├── download.py              # resolve_checkpoint, checkpoint registry
│       ├── io.py                    # make_output_dir
│       ├── logging.py               # Logging configuration
│       ├── runtime_checks.py        # lapa-geom check-runtime
│       ├── seed.py                  # Reproducible seeding
│       └── timestamps.py            # make_run_id, now_str
├── tests/                           # pytest suite (617 tests, no GPU required)
├── docs/                            # Extended documentation
├── vendor/lapa/                     # LAPA git submodule
├── Dockerfile                       # Multi-stage CPU/GPU image
├── docker-compose.yml               # CPU + GPU compose services
└── pyproject.toml                   # Project metadata + uv config
```

---

## Reproducing paper results

> **TL;DR** — `bash reproduce/reproduce_all.sh` runs every stage end-to-end after you fill in `conf/paths.yaml`.

The `reproduce/` directory contains an idempotent, stage-by-stage script that takes a freshly-cloned repo to the paper-ready figure set:

| Stage | Script | What it does |
|-------|---------|--------------|
| 00 | [`reproduce/00_env.sh`](reproduce/00_env.sh) | Creates the `lapa_geom` conda env and `pip install -e .` |
| 01 | [`reproduce/01_download.md`](reproduce/01_download.md) | **Manual** — points you at the LAPA / LAQ / CALVIN / LIBERO / libero3 assets and asks you to fill in [`conf/paths.yaml`](conf/paths.yaml.example) |
| 02 | [`reproduce/02_prepare.sh`](reproduce/02_prepare.sh) | Builds the VQGAN-codebook + pretrained-LAPA + LAQ-OpenX `.npz` caches |
| 03 | [`reproduce/03_track_a.sh`](reproduce/03_track_a.sh) | **Track A** — runs `lapa-geom run` on CALVIN + LIBERO-100 across the 4-cell ablation (RGB pre/post-VQ × depth pre/post-VQ) → fig A, B, C, D, E, F, G |
| 04 | [`reproduce/04_track_b.sh`](reproduce/04_track_b.sh) | **Track B** — grouped-by-`video_id` probe on the 304k libero3 pre-extracted feature shards → fig X1..X6 |
| 05 | [`reproduce/05_figures.sh`](reproduce/05_figures.sh) | Renders every figure into `outputs/figures/` (skips gracefully if a run is missing) |

Per-machine paths live in `conf/paths.yaml` (gitignored). A template is checked in at [`conf/paths.yaml.example`](conf/paths.yaml.example); copy and edit before running stages 02+.

### Two experimental tracks

The paper reports two complementary experiments. They share the LAPA-7B model and the same probe machinery but differ in dataset scale and how features are extracted.

| | **Track A — full pipeline** | **Track B — pre-extracted shards** |
|---|---|---|
| Datasets | CALVIN (val), LIBERO-100 (test) | libero3 (304k frames, 11 representations) |
| Feature source | `lapa-geom run` — on-the-fly LAPA / LAQ extraction | `.pt` shards produced by `latent_pretraining.inference_update_jsonl_train` (upstream LAPA) — see [`scripts/extract_libero3_features.py`](scripts/extract_libero3_features.py) for the exact invocation |
| Probes | Ridge + MLP, 80/20 random split | Ridge + MLP, **grouped 80/20** (by `video_id`) — prevents within-video leakage |
| Figures produced | figA, figA2 (CALVIN), figB, figC, figC2 (CALVIN), figD, figE, figE2, figF, figG | figX1..X6, figX_grouped_probe_report |
| CLI entry | `lapa-geom run …` | `lapa-geom probe-libero3 …` |
| Driver script | `reproduce/03_track_a.sh` | `reproduce/04_track_b.sh` |

The Track B feature shards (`feature_model{1..6}`, `z_rgb_*`, `z_depth_*`) are produced **outside** this repo — see `scripts/extract_libero3_features.py` for the upstream LAPA command (`latent_pretraining.inference_update_jsonl_train` with `--vqgan_checkpoint`, `--vocab_file`, `--load_checkpoint params::…/streaming_params_22485_ssv2`, `--mesh_dim 1,1,1,1`). The shards must be reachable at `datasets.libero3_features` in `conf/paths.yaml`.

### Dataset and checkpoint setup

The repo never hardcodes machine-specific paths. Everything is resolved through [`src/lapa_geom/utils/paths.py`](src/lapa_geom/utils/paths.py)'s `load_paths()` which reads `conf/paths.yaml`:

```yaml
datasets:
  libero_raw:        /path/to/libero/raw
  libero_depth:      /path/to/libero/generated_depth_val
  libero3_features:  /path/to/libero3/shards
  calvin:            /path/to/calvin/ABCD
  calvin_depth:      /path/to/calvin/generated_depth

checkpoints:
  lapa:     /path/to/LAPA/lapa_checkpoints      # tokenizer.model, vqgan/, streaming_params_22485_ssv2
  laq:      /path/to/LAPA/laq/results/vae.25000.pt
  lapa_src: /path/to/vendor/lapa                # only needed for Track B feature extraction
```

After editing, sanity-check with:

```bash
python -c "from lapa_geom.utils.paths import load_paths; print(load_paths())"
```

Figure scripts that need a particular run will skip gracefully (`[figX] no runs available — skipping`) when its artifacts are absent, so partial reproduction is supported out of the box.

---

---

## Quickstart

### Validate a dataset

```bash
lapa-geom validate-dataset calvin /path/to/calvin --split training
lapa-geom inspect-dataset calvin /path/to/calvin --split training --n 10
```

### GT metrics only (no model required)

```bash
lapa-geom run /path/to/calvin \
  --dataset calvin --split training \
  --model-type lapa_rgb \
  --permissive \
  --output-root outputs/
```

### Full pipeline (LAPA installed + checkpoint available)

```bash
lapa-geom run /path/to/calvin \
  --dataset calvin --split training \
  --model-type lapa_rgb \
  --embed-mode post_vq \
  --checkpoint-path /data/checkpoints/LAPA-7B-openx \
  --targets translation_mag_mm,gripper_disp_mm \
  --analyses spearman,linear_probe,mlp_probe,mi \
  --output-root outputs/
```

### Depth encoding ablation

```bash
# D-Diff (recommended)
lapa-geom run /path/to/calvin --model-type lapa_depth \
  --depth-encoding d_diff --ablation-mode depth_only \
  --checkpoint-path /data/checkpoints/LAPA-7B-openx --output-root outputs/

# Fused RGB + Depth
lapa-geom run /path/to/calvin --model-type lapa_rgb \
  --depth-encoding d_diff --ablation-mode rgb_depth \
  --checkpoint-path /data/checkpoints/LAPA-7B-openx --output-root outputs/
```

### Analyse pre-extracted features

```bash
lapa-geom analyse \
  --features-json outputs/run_.../features/features.json \
  --metrics-json  outputs/run_.../metrics/metrics.json \
  --targets translation_mag_mm,gripper_disp_mm \
  --analyses spearman,linear_probe,mlp_probe,mi \
  --output-dir outputs/analysis/
```

### UMAP projection

```bash
lapa-geom umap \
  --features-json outputs/run_.../features/features.json \
  --metrics-json  outputs/run_.../metrics/metrics.json \
  --target translation_mag_mm \
  --output-dir outputs/umap/
```

---

---

## Output layout

A successful run produces:

```
outputs/run__calvin__lapa_rgb__2026-04-26__12-00-00/
├── run_manifest.json         # Full provenance: config, git SHA, timing, status
├── environment.txt           # pip freeze + Python version
├── metrics/
│   ├── metrics.csv           # Per-sample GT metrics (one row per sample)
│   └── metrics_meta.json     # Schema metadata
├── features/                 # (only if extraction succeeded)
│   ├── features.npz          # Stacked feature matrix (N × D), float32
│   └── features_meta.json    # model_type, embed_mode, feature_dim, …
└── analysis/
    ├── analysis_results.json # All results per analysis × target
    ├── summary.csv           # Flattened: analysis, target, primary_metric
    ├── spearman_{target}.json
    ├── probe_{target}.json
    ├── mi_{target}.json
    └── umap_{target}/
        ├── umap_result.json
        └── umap_coords.csv
```

See [docs/artifacts.md](docs/artifacts.md) for full schemas and loading examples.

---

---

## Running tests

```bash
source .venv/bin/activate
PYTHONPATH=src python3 -m pytest tests/ -v
```

The full suite runs **without a GPU** and **without the LAPA package installed**. The 617 tests exercise the complete pipeline through its error-path contracts — extractors raise `NotImplementedError` (not silent failures) when `latent_pretraining` is absent, and `FileNotFoundError` when no checkpoint is provided.

---

---

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | System design, data contracts, module map |
| [docs/pipeline.md](docs/pipeline.md) | Execution flow, caching, manifests, partial failures |
| [docs/analysis.md](docs/analysis.md) | Analysis methods: Spearman, probes, MI, UMAP, RSA |
| [docs/ablation-guide.md](docs/ablation-guide.md) | Ablation modes and depth encodings |
| [docs/reproducibility.md](docs/reproducibility.md) | Manifests, cache keys, determinism |
| [docs/cli-reference.md](docs/cli-reference.md) | All CLI commands with flags and examples |
| [docs/artifacts.md](docs/artifacts.md) | Output file formats and schemas |
| [docs/limitations.md](docs/limitations.md) | Known limitations and deferred work |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to add datasets, extractors, analyses |

---

## Citation

If you use this evaluation framework, please also cite the original LAPA paper:

```bibtex
@article{ye2024lapa,
  title   = {Latent Action Pretraining from Videos},
  author  = {Ye, Seonghyeon and others},
  journal = {arXiv},
  year    = {2024},
  url     = {https://github.com/LatentActionPretraining/LAPA}
}
```
