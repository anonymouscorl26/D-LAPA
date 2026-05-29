#!/usr/bin/env bash
# Reproduce step 02 — prepare derived caches & sanity-check paths.
#
# Idempotent. Skips any cache that already exists.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if [[ ! -f conf/paths.yaml ]]; then
  echo "[02_prepare] ERROR: conf/paths.yaml missing." >&2
  echo "             Copy conf/paths.yaml.example -> conf/paths.yaml and edit it." >&2
  exit 1
fi

# 1) Verify paths.yaml is well-formed and required Python deps are installed.
python - <<'PY'
from lapa_geom.utils.paths import load_paths
p = load_paths()
print("[02_prepare] paths.yaml loaded:")
for section, items in p.items():
    for k, v in items.items():
        print(f"  {section}.{k} = {v}  exists={v.exists()}")
PY

OUT_ROOT="$(python -c 'from lapa_geom.utils.paths import load_paths; print(load_paths()["outputs"]["root"])')"
mkdir -p "${OUT_ROOT}"

# 2) Extract VQGAN codebook (needed by figX5 / figX6 manifold panels).
if [[ ! -f "${OUT_ROOT}/_vqgan_codebook_embeddings.npy" ]]; then
  echo "[02_prepare] extracting VQGAN codebook ..."
  python scripts/extract_vqgan_codebook.py || \
    echo "[02_prepare] WARN: extract_vqgan_codebook.py failed (checkpoint missing?)."
else
  echo "[02_prepare] VQGAN codebook cache present — skipping."
fi

# 3) Pre-trained LAPA cache (Track B figX5/X6 require this).
if [[ ! -f "${OUT_ROOT}/_pretrained_lapa_cache__libero3__n304504.npz" ]]; then
  echo "[02_prepare] building pretrained LAPA cache (Track B)..."
  python scripts/build_pretrained_lapa_cache.py || \
    echo "[02_prepare] WARN: build_pretrained_lapa_cache.py failed (downloads/pretrained_lapa missing?)."
else
  echo "[02_prepare] pretrained LAPA cache present — skipping."
fi

# 4) Optional LAQ OpenX cache (used by figX comparison panels).
if [[ ! -f "${OUT_ROOT}/_laq_openx_cache__libero3__n304504.npz" ]]; then
  echo "[02_prepare] building LAQ OpenX cache ..."
  python scripts/build_laq_openx_cache.py || \
    echo "[02_prepare] WARN: build_laq_openx_cache.py failed (downloads/laq_openx missing?)."
else
  echo "[02_prepare] LAQ OpenX cache present — skipping."
fi

echo "[02_prepare] done."
