"""Figure: Concat (Depth+RGB) feature quality over training steps — NeurIPS-style.

Reads results from probe_libero10_steps_concat.py and produces a 2-panel figure:
  Left  — Ridge R² (test) vs. training step
  Right — Ridge Spearman ρ (test) vs. training step

One solid line per Model+RGB concat; dashed line = RGB-only baseline.

Usage:
    conda run -n lapa python3 figures/fig_steps_line_concat.py [--results PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fig_utils import apply_style, step_num as _step_num

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_RESULTS = _REPO_ROOT / "outputs" / "probe_libero10_steps_concat" / "results_latest.json"
_FIG_DIR = _REPO_ROOT / "outputs" / "figures"
_FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Model colours/markers — Wong 2011 colourblind palette
# ---------------------------------------------------------------------------
MODEL_CONCAT_STYLES: dict[str, dict] = {
    "z_depth_feature_pred_model1__rgb":   {"color": "#E69F00", "marker": "o",  "label": "Model 1 + RGB"},
    "z_depth_feature_pred_model2__rgb":   {"color": "#56B4E9", "marker": "s",  "label": "Model 2 + RGB"},
    "z_depth_feature_pred_model3__rgb":   {"color": "#009E73", "marker": "^",  "label": "Model 3 + RGB"},
    "z_depth_feature_pred_model4__rgb":   {"color": "#0072B2", "marker": "D",  "label": "Model 4 + RGB"},
    "z_depth_feature_pred_model5__rgb":   {"color": "#D55E00", "marker": "v",  "label": "Model 5 + RGB"},
    "z_depth_feature_pred_model6_1__rgb": {"color": "#CC79A7", "marker": "P",  "label": "Model 6.1 + RGB"},
    "z_depth_feature_pred_model7_1__rgb": {"color": "#000000", "marker": "X",  "label": "Model 7.1 + RGB"},
    "z_depth_feature_pred_model8_1__rgb": {"color": "#F0E442", "marker": "h",  "label": "Model 8.1 + RGB"},
    "z_depth_feature_pred_model8_2__rgb": {"color": "#332288", "marker": "p",  "label": "Model 8.2 + RGB"},
}
RGB_ONLY_KEY   = "rgb_only"
RGB_ONLY_STYLE = {"color": "#888888", "linestyle": "--", "label": "RGB only (baseline)"}

MODEL_ORDER = [
    "z_depth_feature_pred_model1__rgb",
    "z_depth_feature_pred_model2__rgb",
    "z_depth_feature_pred_model3__rgb",
    "z_depth_feature_pred_model4__rgb",
    "z_depth_feature_pred_model5__rgb",
    "z_depth_feature_pred_model6_1__rgb",
    "z_depth_feature_pred_model7_1__rgb",
    "z_depth_feature_pred_model8_1__rgb",
    "z_depth_feature_pred_model8_2__rgb",
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_results(path: Path) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    with open(path) as f:
        raw: dict = json.load(f)

    step_names = sorted(raw.keys(), key=_step_num)
    steps = np.array([_step_num(s) for s in step_names])

    all_keys: set[str] = set()
    for step_data in raw.values():
        all_keys.update(step_data.keys())

    metrics: dict[str, dict[str, list]] = {}
    for key in all_keys:
        metrics[key] = {"ridge_r2": [], "ridge_rho": []}

    for step_name in step_names:
        step_data = raw[step_name]
        for key in all_keys:
            entry = step_data.get(key)
            if entry is None:
                metrics[key]["ridge_r2"].append(np.nan)
                metrics[key]["ridge_rho"].append(np.nan)
            else:
                ridge = entry.get("ridge", {})
                metrics[key]["ridge_r2"].append(ridge.get("r2_test", np.nan))
                metrics[key]["ridge_rho"].append(ridge.get("spearman_test", np.nan))

    return steps, {k: {m: np.array(v, dtype=float) for m, v in vd.items()} for k, vd in metrics.items()}


# ---------------------------------------------------------------------------
# Panel helper
# ---------------------------------------------------------------------------
def _plot_panel(ax, step_ks: np.ndarray, metrics: dict, metric_key: str) -> None:
    # RGB-only dashed baseline
    if RGB_ONLY_KEY in metrics:
        rgb_vals = metrics[RGB_ONLY_KEY][metric_key]
        valid = ~np.isnan(rgb_vals)
        if valid.any():
            rgb_mean = float(np.nanmean(rgb_vals))
            ax.axhline(
                rgb_mean,
                color=RGB_ONLY_STYLE["color"],
                linestyle=RGB_ONLY_STYLE["linestyle"],
                linewidth=1.1,
                label=RGB_ONLY_STYLE["label"],
                zorder=1,
            )
            rgb_std = float(np.nanstd(rgb_vals))
            if rgb_std > 1e-4:
                ax.fill_between(
                    [step_ks[0], step_ks[-1]],
                    rgb_mean - rgb_std, rgb_mean + rgb_std,
                    color=RGB_ONLY_STYLE["color"], alpha=0.12, zorder=0,
                )

    # Concat model lines
    for key in MODEL_ORDER:
        if key not in metrics:
            continue
        vals = metrics[key][metric_key]
        style = MODEL_CONCAT_STYLES[key]
        valid = ~np.isnan(vals)
        if not valid.any():
            continue
        ax.plot(
            step_ks[valid], vals[valid],
            color=style["color"],
            marker=style["marker"],
            label=style["label"],
            linewidth=1.6,
            markersize=5.0,
            zorder=2,
        )

    ax.set_xticks(step_ks)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x)}k"))
    ax.grid(True, axis="y", alpha=0.2, linewidth=0.5, zorder=0)
    ax.grid(True, axis="x", alpha=0.1, linewidth=0.5, zorder=0)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(max(0.0, ymin - 0.02), min(1.0, ymax + 0.04))


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def make_figure(steps: np.ndarray, metrics: dict, out_stem: str) -> None:
    apply_style()

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=False)
    step_ks = steps / 1_000

    ax0 = axes[0]
    ax0.set_title(r"Ridge Regression  $R^2_\mathrm{test}$  (Depth + RGB)", pad=5)
    ax0.set_xlabel("Training Steps")
    ax0.set_ylabel(r"$R^2$")
    _plot_panel(ax0, step_ks, metrics, "ridge_r2")

    ax1 = axes[1]
    ax1.set_title(r"Ridge Regression  Spearman $\rho_\mathrm{test}$  (Depth + RGB)", pad=5)
    ax1.set_xlabel("Training Steps")
    ax1.set_ylabel(r"Spearman $\rho$")
    _plot_panel(ax1, step_ks, metrics, "ridge_rho")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.22),
        frameon=False,
        fontsize=7.5,
        handlelength=2.0,
        columnspacing=1.2,
    )

    fig.tight_layout()

    out_png = _FIG_DIR / f"{out_stem}.png"
    out_pdf = _FIG_DIR / f"{out_stem}.pdf"
    fig.savefig(out_png)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"[figure] saved → {out_png}", flush=True)
    print(f"[figure] saved → {out_pdf}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results",  type=Path, default=_DEFAULT_RESULTS)
    parser.add_argument("--out-stem", type=str,  default="fig_steps_line_concat")
    args = parser.parse_args()

    if not args.results.exists():
        print(f"[error] results not found: {args.results}", flush=True)
        raise SystemExit(1)

    steps, metrics = load_results(args.results)
    print(f"[load] {len(steps)} steps: {list(steps // 1000)}k", flush=True)
    make_figure(steps, metrics, args.out_stem)


if __name__ == "__main__":
    main()
