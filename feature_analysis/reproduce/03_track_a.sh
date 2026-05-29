#!/usr/bin/env bash
# Reproduce step 03 — Track A: full pipeline on CALVIN + LIBERO-100.
#
# Runs the 4-cell ablation matrix (RGB pre/post-VQ, depth pre/post-VQ) used
# to produce figures A, B, C, D, E, F, G. Each invocation goes through the
# regular `lapa-geom run` Typer entry point (defined in src/lapa_geom/cli.py)
# so the same pipeline that ships in the paper supplement is exercised.
#
# Defaults are conservative (small --stride to keep runtime tractable on a
# single A6000). Override with env vars below.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# --- knobs (env vars) -------------------------------------------------------
STRIDE="${LAPA_GEOM_STRIDE:-8}"
MAX_SAMPLES="${LAPA_GEOM_MAX_SAMPLES:-}"
RUN_TAG="${LAPA_GEOM_RUN_TAG:-track_a_$(date +%Y%m%d_%H%M%S)}"
DATASETS="${LAPA_GEOM_TRACK_A_DATASETS:-libero100 calvin}"
SPLIT_LIBERO="${LAPA_GEOM_LIBERO_SPLIT:-test}"
SPLIT_CALVIN="${LAPA_GEOM_CALVIN_SPLIT:-validation}"
# ---------------------------------------------------------------------------

# Resolve all machine-specific paths via the central paths.yaml.
eval "$(python - <<'PY'
from lapa_geom.utils.paths import load_paths
p = load_paths()
print(f'LAPA_CKPT={p["checkpoints"]["lapa"]}')
print(f'LAQ_CKPT={p["checkpoints"]["laq"]}')
print(f'LIBERO_RAW={p["datasets"]["libero_raw"]}')
print(f'LIBERO_DEPTH={p["datasets"]["libero_depth"]}')
print(f'CALVIN_ROOT={p["datasets"]["calvin"]}')
print(f'CALVIN_DEPTH={p["datasets"]["calvin_depth"]}')
print(f'OUT_ROOT={p["outputs"]["root"]}')
PY
)"

mkdir -p "${OUT_ROOT}"

# Pairs of (RGB embed_mode, depth embed_mode, ablation, model_type, suffix).
# Naming follows the priority_* runs canonical in figures/_lib.py.
declare -a CELLS=(
  "A_rgb_prevq    pre_vq   rgb_only    lapa_rgb"
  "B_rgb_postvq   post_vq  rgb_only    lapa_rgb"
  "C_depth_prevq  pre_vq   depth_only  lapa_depth"
  "D_depth_postvq post_vq  depth_only  lapa_depth"
)

run_cell () {
  local name="$1" embed="$2" abl="$3" mtype="$4" dataset="$5" split="$6" data_root="$7" depth_root="$8"
  local run_name="${RUN_TAG}/${name}__${dataset}_${split}"
  local cache="${OUT_ROOT}/.cache_${dataset}_${mtype}_${embed}/lapa-geom"

  local depth_env=""
  local depth_flag=""
  if [[ "${abl}" != "rgb_only" ]]; then
    depth_flag="--depth-checkpoint ${LAQ_CKPT}"
  fi
  if [[ "${dataset}" == "libero100" ]]; then
    depth_env="LAPA_GEOM_LIBERO_DEPTH_ROOT=${depth_root}"
  else
    depth_env="LAPA_GEOM_CALVIN_DEPTH_ROOT=${depth_root}"
  fi

  echo "[03_track_a] ${run_name}"
  env ${depth_env} \
  lapa-geom run "${data_root}" \
    --dataset "${dataset}" --split "${split}" \
    --embed-mode "${embed}" --seq-mode per_step \
    --analyses linear_probe,mlp_probe \
    --ablation-mode "${abl}" \
    --checkpoint "${LAPA_CKPT}" \
    ${depth_flag} \
    --model-type "${mtype}" \
    --targets translation_mag_mm,translation_direction_unit \
    --translation-direction-epsilon 2.0 \
    --ridge-alpha 10.0 --mlp-hidden-dim 256 --mlp-max-iter 500 \
    --seed 42 --test-frac 0.2 \
    --stride "${STRIDE}" ${MAX_SAMPLES:+--max-samples ${MAX_SAMPLES}} \
    --cache-root "${cache}" \
    --output-root "${OUT_ROOT}" --run-name "${run_name}"
}

for ds in ${DATASETS}; do
  if [[ "${ds}" == "libero100" ]]; then
    data_root="${LIBERO_RAW}"; depth_root="${LIBERO_DEPTH}"; split="${SPLIT_LIBERO}"
  elif [[ "${ds}" == "calvin" ]]; then
    data_root="${CALVIN_ROOT}"; depth_root="${CALVIN_DEPTH}"; split="${SPLIT_CALVIN}"
  else
    echo "[03_track_a] WARN: unknown dataset '${ds}', skipping." >&2; continue
  fi
  for line in "${CELLS[@]}"; do
    # shellcheck disable=SC2086
    set -- ${line}
    run_cell "$1" "$2" "$3" "$4" "${ds}" "${split}" "${data_root}" "${depth_root}"
  done
done

echo "[03_track_a] done."
