"""Figure: Geometric feature quality over training steps — NeurIPS-style line diagram.

Reads the results JSON produced by ``scripts/probe_libero10_steps.py`` and
produces a two-panel publication-quality figure:

  Left  — Ridge R² (test) vs. training step
  Right — MLP Spearman ρ (test) vs. training step

One line per model; RGB input shown as a dashed horizontal reference baseline.

Usage:
    conda run -n lapa python3 figures/fig_steps_line.py [--results PATH]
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
_DEFAULT_RESULTS = _REPO_ROOT / "outputs" / "probe_libero10_steps" / "results_latest.json"
_FIG_DIR = _REPO_ROOT / "outputs" / "figures"
_FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Model colours and markers — colourblind-safe (Wong 2011 + IBM)
# ---------------------------------------------------------------------------
MODEL_STYLES: dict[str, dict] = {
    "z_depth_feature_pred_model1":   {"color": "#E69F00", "marker": "o",  "label": "Model 1"},
    "z_depth_feature_pred_model2":   {"color": "#56B4E9", "marker": "s",  "label": "Model 2"},
    "z_depth_feature_pred_model3":   {"color": "#009E73", "marker": "^",  "label": "Model 3"},
    "z_depth_feature_pred_model4":   {"color": "#0072B2", "marker": "D",  "label": "Model 4"},
    "z_depth_feature_pred_model5":   {"color": "#D55E00", "marker": "v",  "label": "Model 5"},
    "z_depth_feature_pred_model6_1": {"color": "#CC79A7", "marker": "P",  "label": "Model 6.1"},
    "z_depth_feature_pred_model7_1": {"color": "#000000", "marker": "X",  "label": "Model 7.1"},
    "z_depth_feature_pred_model8_1": {"color": "#F0E442", "marker": "h",  "label": "Model 8.1"},
    "z_depth_feature_pred_model8_2": {"color": "#332288", "marker": "p",  "label": "Model 8.2"},
}
RGB_KEY  = "z_rgb_feature_input"
RGB_STYLE = {"color": "#888888", "linestyle": "--", "label": "RGB input (baseline)"}

MODEL_ORDER = [
    "z_depth_feature_pred_model1",
    "z_depth_feature_pred_model2",
    "z_depth_feature_pred_model3",
    "z_depth_feature_pred_model4",
    "z_depth_feature_pred_model5",
    "z_depth_feature_pred_model6_1",
    "z_depth_feature_pred_model7_1",
    "z_depth_feature_pred_model8_1",
    "z_depth_feature_pred_model8_2",
]


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------


def load_results(path: Path) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Return (steps_array, metrics_dict).

    metrics_dict[feat_key]["ridge_r2"] = array over steps.
    """
    with open(path) as f:
        raw: dict = json.load(f)

    step_names = sorted(raw.keys(), key=_step_num)
    steps = np.array([_step_num(s) for s in step_names])

    all_keys = set()
    for step_data in raw.values():
        all_keys.update(step_data.keys())

    metrics: dict[str, dict[str, list]] = {}
    for key in all_keys:
        metrics[key] = {"ridge_r2": [], "ridge_rho": [], "mlp_r2": [], "mlp_rho": []}

    for step_name in step_names:
        step_data = raw[step_name]
        for key in all_keys:
            entry = step_data.get(key)
            if entry is None:
                metrics[key]["ridge_r2"].append(np.nan)
                metrics[key]["ridge_rho"].append(np.nan)
                metrics[key]["mlp_r2"].append(np.nan)
                metrics[key]["mlp_rho"].append(np.nan)
            else:
                ridge = entry.get("ridge", {})
                mlp   = entry.get("mlp", {})
                metrics[key]["ridge_r2"].append(ridge.get("r2_test",        np.nan))
                metrics[key]["ridge_rho"].append(ridge.get("spearman_test", np.nan))
                metrics[key]["mlp_r2"].append(mlp.get("r2_test",            np.nan))
                metrics[key]["mlp_rho"].append(mlp.get("spearman_test",     np.nan))

    return steps, {k: {m: np.array(v, dtype=float) for m, v in vd.items()} for k, vd in metrics.items()}


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def make_figure(
    steps: np.ndarray,
    metrics: dict,
    has_mlp: bool,
    out_stem: str = "fig_steps_line",
) -> None:

    apply_style()

    # Always use 2 panels: Ridge R² + either MLP ρ (preferred) or Ridge ρ
    fig_w = 7.0   # NeurIPS two-column width = 7 in
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, 3.2), sharey=False)

    step_ks = steps / 1_000            # display in thousands

    # ---- Panel 0: Ridge R² ------------------------------------------------
    ax0 = axes[0]
    ax0.set_title(r"Ridge Regression  $R^2_\mathrm{test}$", pad=5)
    ax0.set_xlabel("Training Steps")
    ax0.set_ylabel(r"$R^2$")
    _plot_panel(ax0, step_ks, metrics, "ridge_r2")

    # ---- Panel 1: Spearman ρ (MLP if available, else Ridge) ---------------
    ax1 = axes[1]
    if has_mlp:
        ax1.set_title(r"MLP  Spearman $\rho_\mathrm{test}$", pad=5)
        ax1.set_ylabel(r"Spearman $\rho$")
        _plot_panel(ax1, step_ks, metrics, "mlp_rho")
    else:
        ax1.set_title(r"Ridge Regression  Spearman $\rho_\mathrm{test}$", pad=5)
        ax1.set_ylabel(r"Spearman $\rho$")
        _plot_panel(ax1, step_ks, metrics, "ridge_rho")
    ax1.set_xlabel("Training Steps")

    # shared legend below figure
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


def _plot_panel(ax, step_ks: np.ndarray, metrics: dict, metric_key: str) -> None:
    """Draw model lines and RGB baseline onto ax."""

    # RGB horizontal dashed baseline
    if RGB_KEY in metrics:
        rgb_vals = metrics[RGB_KEY][metric_key]
        valid = ~np.isnan(rgb_vals)
        if valid.any():
            rgb_mean = float(np.nanmean(rgb_vals))
            ax.axhline(
                rgb_mean,
                color=RGB_STYLE["color"],
                linestyle=RGB_STYLE["linestyle"],
                linewidth=1.1,
                label=RGB_STYLE["label"],
                zorder=1,
            )
            # shade ±std if there is variance (should be near-zero)
            rgb_std = float(np.nanstd(rgb_vals))
            if rgb_std > 1e-4:
                ax.fill_between(
                    [step_ks[0], step_ks[-1]],
                    rgb_mean - rgb_std, rgb_mean + rgb_std,
                    color=RGB_STYLE["color"], alpha=0.12, zorder=0,
                )

    # Model lines
    for key in MODEL_ORDER:
        if key not in metrics:
            continue
        vals = metrics[key][metric_key]
        style = MODEL_STYLES[key]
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
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results",  type=Path, default=_DEFAULT_RESULTS,
                        help="Path to results_latest.json from probe_libero10_steps.py")
    parser.add_argument("--out-stem", type=str, default="fig_steps_line",
                        help="Output filename stem (no extension)")
    args = parser.parse_args()

    if not args.results.exists():
        print(f"[error] results file not found: {args.results}", file=sys.stderr)
        sys.exit(1)

    steps, metrics = load_results(args.results)
    print(f"[load] {len(steps)} steps: {[s//1000 for s in steps]}k", flush=True)

    has_mlp = any(
        not np.all(np.isnan(m["mlp_rho"]))
        for m in metrics.values()
    )
    print(f"[info] MLP results present: {has_mlp}", flush=True)

    make_figure(steps, metrics, has_mlp=has_mlp, out_stem=args.out_stem)


if __name__ == "__main__":
    main()
