# Ablation Guide

> The two dimensions of the modality ablation system: **ablation mode** (which input streams to use) and **depth encoding** (how raw depth pairs are converted to pseudo-RGB tensors).

---

## Ablation modes

The `--ablation-mode` flag (default: `rgb_only`) controls which feature extractor(s) run.

| Mode | CLI value | Extractor(s) | Feature dim (post_vq) |
|---|---|---|---|
| RGB only | `rgb_only` | `LapaRgbExtractor` | 4 |
| Depth only | `depth_only` | `LapaDepthExtractor` | 4 |
| RGB + Depth fused | `rgb_depth` | Both; vectors concatenated | 8 |

`rgb_only` is the default and is backward-compatible with pre-ablation runs.

---

## Runtime status

Both extractors are **structurally complete** (interfaces, preprocessing, cache keys, manifest fields all working) but require the upstream LAPA package to run the model forward pass.

| Component | Status |
|---|---|
| Depth preprocessing (D-Concat, D-Diff, D-Normal) | ✅ Working — no model needed |
| `LapaRgbExtractor.load()` / `.extract()` | ⚠️ `NotImplementedError` until LAPA is installed |
| `LapaDepthExtractor.load()` / `.extract()` | ⚠️ `NotImplementedError` or `FileNotFoundError` |
| Modality concatenation (`concat_features`) | ✅ Working |
| `ModalityAblationRunner` (orchestration, error capture) | ✅ Working |
| Ablation outcomes in manifests | ✅ Working |

---

## How to run each ablation mode

### RGB only (default)

```bash
lapa-geom run /data/calvin \
  --dataset calvin --split training \
  --model-type lapa_rgb \
  --ablation-mode rgb_only \
  --checkpoint /data/checkpoints/LAPA-7B-openx \
  --output-root outputs/
```

### Depth only

```bash
lapa-geom run /data/calvin \
  --dataset calvin --split training \
  --model-type lapa_depth \
  --ablation-mode depth_only \
  --depth-encoding d_diff \
  --checkpoint /data/checkpoints/LAPA-7B-openx \
  --output-root outputs/
```

`--depth-encoding` is required when `--ablation-mode depth_only` or `rgb_depth` is used.

### RGB + Depth concatenated

```bash
lapa-geom run /data/calvin \
  --dataset calvin --split training \
  --model-type lapa_rgb \
  --ablation-mode rgb_depth \
  --depth-encoding d_diff \
  --checkpoint /data/checkpoints/LAPA-7B-openx \
  --output-root outputs/
```

In `rgb_depth` mode, both extractors are loaded and run independently. Their feature vectors are concatenated along the feature dimension before analysis. The resulting `FeatureVector` has `model_type = 'lapa_rgb+lapa_depth'`.

---

## Depth encodings

When depth information is used (`depth_only` or `rgb_depth`), the raw depth pair `(depth_t, depth_t1)` — both `(H, W)` float32 — is converted to a pseudo-RGB tensor by one of three encodings.

### D-Concat — `d_concat`

```
Input:  depth_t  (H, W)   depth_t1  (H, W)
Output: [depth_t, depth_t1, zeros]   shape (H, W, 3) → uint8 [0, 255]
```

**Channels:** 2 (+ 1 zero-padding)

**Properties:**
- Simplest encoding.
- Preserves both absolute depth frames.
- No explicit change signal — the model must learn temporal differences implicitly.

**Use when:** ablating whether temporal depth change is necessary, or if depth context alone is sufficient.

---

### D-Diff — `d_diff` ← recommended default

```
Input:  depth_t  (H, W)   depth_t1  (H, W)
Output: [depth_t, depth_t1, depth_t1 − depth_t]   shape (H, W, 3) → uint8 [0, 255]
```

**Channels:** 3

**Properties:**
- Preserves both absolute frames **and** the explicit change signal.
- Invertible: original frames can be recovered from the encoding.
- No information loss relative to D-Concat.
- Third channel is semantically aligned with `depth_change_mag` GT metric.

**Use when:** in doubt — recommended for most experiments.

---

### D-Normal — `d_normal`

```
Input:  depth_t  (H, W)   depth_t1  (H, W)
Output: [nx_t, ny_t, nz_t, nx_t1, ny_t1, nz_t1]   shape (H, W, 6)
        → first 3 channels used as pseudo-RGB → uint8 [0, 255]
```

**Channels:** 6 (3 per frame)

**Surface normal computation** per pixel `(y, x)`:

$$
\mathbf{n}_{\text{raw}} = \left(-\frac{\partial z}{\partial x},\ -\frac{\partial z}{\partial y},\ 1\right)
\qquad
\mathbf{n} = \frac{\mathbf{n}_{\text{raw}}}{\|\mathbf{n}_{\text{raw}}\|}
$$

Computed using NumPy central-difference gradients.

**Properties:**
- Encodes surface orientation rather than absolute depth.
- Independent of overall scene scale.

**Use when:** you hypothesise that surface orientation change (not depth magnitude) is the relevant geometric signal.

---

## Encoding comparison

| Encoding | Channels | Absolute depth | Change signal | Surface orientation |
|---|---|---|---|---|
| `d_concat` | 2+pad | ✅ | ❌ | ❌ |
| `d_diff` | 3 | ✅ | ✅ | ❌ |
| `d_normal` | 6→3 | ❌ | ❌ | ✅ |

---

## NaN / Inf handling

All encoding functions call `_sanitize()` before computing, which replaces `NaN` and `Inf` values with `0.0`. This keeps arithmetic well-defined — invalid pixels become zero vectors.

---

## Manifest fields for ablation outcomes

After a run, `run_manifest.json` records:

```json
{
  "ablation_mode": "rgb_depth",
  "depth_encoding": "d_diff",
  "depth_preprocessing_valid": true,
  "rgb_extraction_succeeded": false,
  "depth_extraction_succeeded": false,
  "features_concatenated": false
}
```

Each boolean reflects whether that specific step completed without error, regardless of the overall run status.
