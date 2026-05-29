"""Shared NeurIPS-style figure utilities for probe plotting scripts."""
from __future__ import annotations

import matplotlib.pyplot as plt


def apply_style() -> None:
    """Apply NeurIPS-compatible rcParams to the current matplotlib session."""
    plt.rcParams.update({
        "font.family":         "DejaVu Sans",
        "font.size":           9,
        "axes.titlesize":      10,
        "axes.labelsize":      9,
        "xtick.labelsize":     8,
        "ytick.labelsize":     8,
        "legend.fontsize":     7.5,
        "axes.linewidth":      0.75,
        "axes.spines.top":     False,
        "axes.spines.right":   False,
        "xtick.direction":     "out",
        "ytick.direction":     "out",
        "xtick.major.size":    3.5,
        "ytick.major.size":    3.5,
        "lines.linewidth":     1.6,
        "lines.markersize":    5.0,
        "legend.frameon":      False,
        "legend.handlelength": 1.8,
        "figure.dpi":          150,
        "savefig.dpi":         300,
        "savefig.bbox":        "tight",
        "pdf.fonttype":        42,
        "ps.fonttype":         42,
    })


def step_num(name: str) -> int:
    """Convert '5k' → 5000, '65k' → 65000."""
    return int(name.replace("k", "")) * 1000
