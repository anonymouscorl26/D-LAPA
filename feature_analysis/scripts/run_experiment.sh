#!/usr/bin/env bash
# Single experiment runner for the 5-family RGB/depth comparison.
#
# Usage:
#   run_experiment.sh <run_name> <dataset> <split> <ablation_mode> <embed_mode> <ckpt_dir> [model_type]
#
# - dataset:       calvin | libero100
# - split:         training | validation | test  (CALVIN: training|validation only)
# - ablation_mode: rgb_only | depth_only | rgb_depth
# - embed_mode:    pre_mlp | mlp_last (RGB) | pre_vq | post_vq (VQ stages)
# - ckpt_dir:      e.g. /home/linhkastner/lapa/LAPA/lapa_checkpoints
#                  or  /mnt/hdd/Linh/lapa_ckpt_ft_libero
#                  (Ignored / can be a dummy path for model_type=lapa_depth)
# - model_type:    lapa_rgb (default) | lapa_depth
#                  lapa_depth uses the LAQ VQ-VAE; lapa_rgb uses LAPA VQGAN+LLaMA-2.
set -euo pipefail

RUN_NAME="${1:?run_name}"
DATASET="${2:?dataset}"
SPLIT="${3:?split}"
ABLATION="${4:?ablation_mode}"
EMBED="${5:?embed_mode}"
LAPA_CKPT="${6:?ckpt_dir}"
MODEL_TYPE="${7:-lapa_rgb}"
GPU_ID="${8:-1}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUTS="${REPO}/outputs"

# Resolve all machine-specific paths via conf/paths.yaml. Override individual
# vars in the environment if you need to point at a non-default location.
if [[ -f "${REPO}/conf/paths.yaml" ]]; then
  eval "$(PYTHONPATH="${REPO}/src" python - <<'PY'
from lapa_geom.utils.paths import load_paths
p = load_paths()
print(f"LAQ_CKPT_DEFAULT={p['checkpoints']['laq']}")
print(f"LIBERO_RAW_DEFAULT={p['datasets']['libero_raw']}")
print(f"LIBERO_DEPTH_DEFAULT={p['datasets']['libero_depth']}")
print(f"CALVIN_ROOT_DEFAULT={p['datasets']['calvin']}")
print(f"CALVIN_DEPTH_DEFAULT={p['datasets']['calvin_depth']}")
PY
)"
else
  echo "[run_experiment] WARN: conf/paths.yaml not found; falling back to legacy defaults" >&2
fi

LAQ_CKPT="${LAQ_CKPT:-${LAQ_CKPT_DEFAULT:-/home/linhkastner/lapa/LAPA/laq/results/vae.25000.pt}}"
# LAQ_CKPT is a file; the docker mount expects the parent directory.
LAQ_CKPT_DIR="$(dirname "${LAQ_CKPT}")"

# Resolve dataset paths.
if [[ "${DATASET}" == "libero100" ]]; then
  DATA_HOST="${LIBERO_RAW_OVERRIDE:-${LIBERO_RAW_DEFAULT:-/mnt/hdd/Linh/datasets/libero/raw}}"
  DEPTH_HOST="${LIBERO_DEPTH_OVERRIDE:-${LIBERO_DEPTH_DEFAULT:-/mnt/hdd/Linh/datasets/libero/generated_depth_val}}"
  DATA_MOUNT=/data/libero/raw
  DEPTH_MOUNT=/data/libero/generated_depth
  DEPTH_ENV_NAME=LAPA_GEOM_LIBERO_DEPTH_ROOT
elif [[ "${DATASET}" == "calvin" ]]; then
  _CALVIN_DEFAULT="${CALVIN_ROOT_DEFAULT:-/mnt/hdd/Linh/lapa-geo-correlation/data/calvin_debug_dataset}"
  DATA_HOST="${CALVIN_DATA_ROOT:-${_CALVIN_DEFAULT}}"
  if [[ "${DATA_HOST}" == "${_CALVIN_DEFAULT}" && "${_CALVIN_DEFAULT}" == *"calvin_debug_dataset"* ]]; then
    echo "[WARNING] run_experiment.sh: CALVIN_DATA_ROOT is not set." >&2
    echo "[WARNING] Using the 1-episode debug dataset at:" >&2
    echo "[WARNING]   ${DATA_HOST}" >&2
    echo "[WARNING] This produces ~42 test samples (n_test=42) — unsuitable for real evaluation." >&2
    echo "[WARNING] Set CALVIN_DATA_ROOT to the full CALVIN dataset before running final evals." >&2
  fi
  DEPTH_HOST="${CALVIN_DEPTH_OVERRIDE:-${CALVIN_DEPTH_DEFAULT:-/mnt/hdd/Linh/datasets/calvin/generated_depth}}"
  DATA_MOUNT=/data/calvin
  DEPTH_MOUNT=/data/calvin_generated_depth
  DEPTH_ENV_NAME=LAPA_GEOM_CALVIN_DEPTH_ROOT
else
  echo "[ERROR] unknown dataset ${DATASET}" >&2; exit 2
fi

EXTRA_DEPTH_FLAGS=""
if [[ "${ABLATION}" != "rgb_only" ]]; then
  EXTRA_DEPTH_FLAGS="--depth-checkpoint /data/laq_checkpoint/vae.25000.pt"
fi

# --model-type flag: only pass explicitly when not the default.
# lapa_depth uses the LAQ VQ-VAE and ignores the LAPA checkpoint.
MODEL_TYPE_FLAG=""
if [[ "${MODEL_TYPE}" != "lapa_rgb" ]]; then
  MODEL_TYPE_FLAG="--model-type ${MODEL_TYPE}"
fi

# For lapa_depth, the LAPA checkpoint is not used but we still need to mount
# something (use a dummy path the container won't try to load).
CKPT_TAG=$(basename "${LAPA_CKPT}")
CKPT_MOUNT="/data/ckpt_${CKPT_TAG}"

# Cache root includes MODEL_TYPE so lapa_rgb/pre_vq and lapa_depth/pre_vq
# never share the same cache directory (they have different feature dims).
CACHE_SUFFIX="${DATASET}_${MODEL_TYPE}_${CKPT_TAG}_${EMBED}"

docker run --rm --gpus "\"device=${GPU_ID}\"" --entrypoint bash \
  -v "${REPO}":/workspace \
  -v "${DATA_HOST}":"${DATA_MOUNT}":ro \
  -v "${DEPTH_HOST}":"${DEPTH_MOUNT}":ro \
  -v "${LAPA_CKPT}":"${CKPT_MOUNT}":ro \
  -v "${LAQ_CKPT_DIR}":/data/laq_checkpoint:ro \
  -v "${OUTPUTS}":/data/outputs \
  -e PYTHONPATH=/workspace/src \
  -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
  -e XLA_PYTHON_CLIENT_ALLOCATOR=platform \
  -e "${DEPTH_ENV_NAME}=${DEPTH_MOUNT}" \
  lapa-geo-correlation:gpu -c "
    set -euo pipefail
    pip install --quiet h5py >/dev/null 2>&1 || true
    python3 /workspace/patch_execstack.py >/dev/null 2>&1 || true
    cd /workspace
    python3 -m lapa_geom.cli run ${DATA_MOUNT} \
      --dataset ${DATASET} --split ${SPLIT} \
      --embed-mode ${EMBED} --seq-mode per_step \
      --analyses linear_probe,mlp_probe \
      --ablation-mode ${ABLATION} \
      --checkpoint ${CKPT_MOUNT} \
      ${EXTRA_DEPTH_FLAGS} \
      ${MODEL_TYPE_FLAG} \
      --targets translation_mag_mm,translation_direction_unit \
      --translation-direction-epsilon 2.0 \
      --ridge-alpha 10.0 --mlp-hidden-dim 256 --mlp-max-iter 500 \
      --seed 42 --test-frac 0.2 \
      --stride "${LAPA_GEOM_STRIDE:-8}" ${LAPA_GEOM_MAX_SAMPLES:+--max-samples ${LAPA_GEOM_MAX_SAMPLES}} \
      --cache-root /data/outputs/.cache_${CACHE_SUFFIX}/lapa-geom \
      --output-root /data/outputs --run-name ${RUN_NAME}
  "
