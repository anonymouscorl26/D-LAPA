# Reproduce step 01 — Datasets & checkpoints

This is a **manual** step: the data and checkpoints are large and gated, so we
cannot fully automate the download. After this step you should have the
following files on disk, and the corresponding entries set in `conf/paths.yaml`.

## 1. LAPA checkpoints (Track A + Track B)

LAPA-7B (VQGAN + LLaMA-2 backbone) — the source of every RGB / `z_rgb`
representation in the paper.

```
checkpoints:
  lapa: /path/to/LAPA/lapa_checkpoints
```

Expected structure:

```
lapa_checkpoints/
├── tokenizer.model
├── vqgan                              # VQGAN codebook (vocab=8192)
├── streaming_params_22485_ssv2        # main pre-trained weights (LLaMA-2)
└── ...
```

These are the files referenced by `gen_z_rgb_train_4x3090.sh` /
`gen_z_rgb_train.sh` in the upstream LAPA repo as
`--vqgan_checkpoint`, `--vocab_file`, `--load_checkpoint`.

## 2. LAQ depth VQ-VAE (Track A only)

```
checkpoints:
  laq: /path/to/LAPA/laq/results/vae.25000.pt
```

## 3. CALVIN (Track A — figA/B/C/D/E/F/G LIBERO-100 panels)

Download CALVIN ABCD or D from the official release and point
`datasets.calvin` at it:

```
datasets:
  calvin: /path/to/calvin/ABCD
```

For the depth panels you also need pre-generated depth maps — use
`lapa-geom generate-depth` (Depth-Anything-V2 backend) to populate
`datasets.calvin_depth/<split>/<scene>/<frame_idx>.npy`.

## 4. LIBERO-100 (Track A)

```
datasets:
  libero_raw:   /path/to/libero/raw           # hdf5 scene files
  libero_depth: /path/to/libero/generated_depth_val
```

Generate depth with `lapa-geom generate-depth ... --dataset libero100`.

## 5. libero3 pre-extracted features (Track B — figX1..X6)

Track B uses 304k pre-extracted `.pt` feature shards (`feature_model{1..6}`,
`z_depth_indices`, `z_depth_feature`). These shards are produced by the LAPA
side of the codebase; see `scripts/extract_libero3_features.py` for the exact
upstream invocation. Once produced, point:

```
datasets:
  libero3_features: /path/to/libero3/shards
```

## 6. Optional caches

`scripts/build_pretrained_lapa_cache.py` and
`scripts/build_laq_openx_cache.py` consume the per-shard JSONL outputs of the
upstream LAPA inference pipeline (`gen_z_rgb_train_4x3090.sh`). If you have
those JSONLs locally, set:

```
downloads:
  pretrained_lapa: /path/to/z_rgb_train_shard0_0_libero_300k
  laq_openx:       /path/to/z_rgb_train_shard0
```

…and run the two `scripts/build_*_cache.py` to generate the consolidated
`.npz` caches that figX5 / figX6 consume.

## Sanity check

After editing `conf/paths.yaml`, run:

```bash
python -c "from lapa_geom.utils.paths import load_paths; \
           import json; print(json.dumps({k: {kk: str(vv) for kk, vv in v.items()} \
           for k, v in load_paths().items()}, indent=2))"
```

You should see every path you configured printed back as an absolute path.
Missing files are reported at runtime by the individual figure / experiment
scripts; they will skip gracefully when a particular asset is absent.
