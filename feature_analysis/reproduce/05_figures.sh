#!/usr/bin/env bash
# Reproduce step 05 — render all paper figures.
#
# Each figure script is run independently. Scripts that depend on missing
# runs (e.g. CALVIN full-validation) skip gracefully and print a
# "[figX] no runs available — skipping" line.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p outputs/figures

FIGURES=(
  # Track A — primary (LIBERO-100 test)
  figures/figA_manifold.py
  figures/figA_manifold_tsne.py
  figures/figB_pred_vs_gt.py
  figures/figB_pred_vs_gt_v2.py
  figures/figC_error_vs_magnitude.py
  figures/figD_3d_manifold.py
  figures/figE_summary_metrics.py
  figures/figE2_summary_extended.py
  figures/figF_mlp_hidden.py
  figures/figG_quant_collapse.py
  # Track A — CALVIN companion panels
  figures/figA2_manifold_calvin.py
  figures/figC2_error_vs_magnitude_calvin.py
  # Track B — libero3 grouped-probe report + collapse / manifold panels
  figures/figX_grouped_probe_report.py
  figures/figX5_quant_collapse_libero3.py
  figures/figX6_3d_manifold_libero3.py
)

for f in "${FIGURES[@]}"; do
  echo "==== ${f} ===="
  if ! python "${f}"; then
    echo "[05_figures] ${f} failed (continuing)" >&2
  fi
done

echo
echo "[05_figures] all figures rendered → outputs/figures/"
