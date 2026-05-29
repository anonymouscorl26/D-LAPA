#!/usr/bin/env bash
# Reproduce the full paper pipeline end-to-end.
#
# Stages:
#   00_env.sh       — conda env + editable install
#   01_download.md  — MANUAL  (datasets + checkpoints)
#   02_prepare.sh   — derived caches (VQGAN codebook + LAPA/LAQ feature .npz)
#   03_track_a.sh   — full pipeline on CALVIN + LIBERO-100 (figA..G)
#   04_track_b.sh   — grouped probe on libero3 pre-extracted shards (figX1..X6)
#   05_figures.sh   — render every paper figure into outputs/figures/
#
# Flags:
#   --skip-env, --skip-download, --skip-prepare,
#   --skip-track-a, --skip-track-b, --skip-figures
#
# Defaults: all stages run.
set -euo pipefail

DO_ENV=1; DO_DL=1; DO_PREP=1; DO_A=1; DO_B=1; DO_FIG=1
for arg in "$@"; do
  case "${arg}" in
    --skip-env)      DO_ENV=0  ;;
    --skip-download) DO_DL=0   ;;
    --skip-prepare)  DO_PREP=0 ;;
    --skip-track-a)  DO_A=0    ;;
    --skip-track-b)  DO_B=0    ;;
    --skip-figures)  DO_FIG=0  ;;
    -h|--help)
      grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "[reproduce_all] unknown arg: ${arg}" >&2; exit 2 ;;
  esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

[[ "${DO_ENV}"  == "1" ]] && bash "${HERE}/00_env.sh"

if [[ "${DO_DL}"  == "1" ]]; then
  echo "[reproduce_all] step 01 is manual — see ${HERE}/01_download.md"
fi

[[ "${DO_PREP}" == "1" ]] && bash "${HERE}/02_prepare.sh"
[[ "${DO_A}"    == "1" ]] && bash "${HERE}/03_track_a.sh"
[[ "${DO_B}"    == "1" ]] && bash "${HERE}/04_track_b.sh"
[[ "${DO_FIG}"  == "1" ]] && bash "${HERE}/05_figures.sh"

echo "[reproduce_all] done."
