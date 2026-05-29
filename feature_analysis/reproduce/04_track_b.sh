#!/usr/bin/env bash
# Reproduce step 04 — Track B: grouped-by-video_id probe on libero3 features.
#
# Produces outputs/libero3_grouped_probe_<ts>/ which figX1..X6 consume.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

DATA_DIR="${LAPA_GEOM_LIBERO3_DIR:-}"
RIDGE_ONLY="${LAPA_GEOM_RIDGE_ONLY:-0}"
LAPA_LIVE="${LAPA_GEOM_LIVE_LAPA:-0}"

args=()
[[ -n "${DATA_DIR}" ]] && args+=(--data-dir "${DATA_DIR}")
[[ "${RIDGE_ONLY}" == "1" ]] && args+=(--ridge-only)
[[ "${LAPA_LIVE}"  == "1" ]] && args+=(--lapa)

echo "[04_track_b] lapa-geom probe-libero3 ${args[*]}"
lapa-geom probe-libero3 "${args[@]}"
