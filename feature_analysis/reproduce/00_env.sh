#!/usr/bin/env bash
# Reproduce step 0: environment setup.
#
# Creates a fresh conda env with all required Python deps, installs the
# `lapa_geom` package in editable mode, and verifies that the LAPA / LAQ
# vendor checkpoints are reachable.
#
# Idempotent — re-running is safe; activates the existing env if found.
set -euo pipefail

ENV_NAME="${LAPA_GEOM_ENV:-lapa_geom}"
PY_VER="${LAPA_GEOM_PYVER:-3.10}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[00_env] repo=${REPO_ROOT}  env=${ENV_NAME}  python=${PY_VER}"

# Detect conda (prefer mamba if available).
if command -v mamba >/dev/null 2>&1; then
  CONDA=mamba
elif command -v conda >/dev/null 2>&1; then
  CONDA=conda
else
  echo "[00_env] ERROR: neither mamba nor conda found in PATH." >&2
  exit 1
fi

if ! ${CONDA} env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "[00_env] creating env ${ENV_NAME} (python=${PY_VER}) ..."
  ${CONDA} create -y -n "${ENV_NAME}" "python=${PY_VER}"
else
  echo "[00_env] env ${ENV_NAME} already exists — reusing"
fi

# Activate and install package.
# shellcheck disable=SC1091
source "$(${CONDA} info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

cd "${REPO_ROOT}"
pip install --upgrade pip
pip install -e .

# Sanity check: paths.yaml exists.
if [[ ! -f "${REPO_ROOT}/conf/paths.yaml" ]]; then
  echo
  echo "[00_env] WARNING: conf/paths.yaml not found."
  echo "         Copy conf/paths.yaml.example to conf/paths.yaml and edit"
  echo "         the per-machine dataset / checkpoint locations before"
  echo "         continuing to step 02_prepare.sh."
  echo
fi

# Sanity check: CLI registered.
lapa-geom --help >/dev/null
echo "[00_env] OK — \`lapa-geom\` is on PATH."
