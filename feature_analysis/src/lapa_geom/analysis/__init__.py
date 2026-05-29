"""Public surface for the analysis subpackage (Pass 5 + Pass 6)."""

from .base import VALID_TARGETS, AlignedData, align_features_metrics, extract_target
from .linear_probe import LinearProbeAnalyzer
from .mi import MIAnalyzer
from .mlp_probe import MLPProbeAnalyzer, run_probe_bundle
from .reporting import (
    best_per_target,
    flatten_results,
    group_by_analysis,
    group_by_model,
    paper_summary_table,
    save_paper_table,
)
from .rsa import RSAAnalyzer
from .runner import AnalysisRunner
from .schemas import (
    AnalysisResults,
    MIResult,
    ProbeBundle,
    ProbeResult,
    RSAResult,
    SpearmanResult,
    SummaryRow,
    UMAPResult,
)
from .spearman import SpearmanAnalyzer
from .umap_vis import UMAPAnalyzer

__all__ = [
    # alignment
    "align_features_metrics",
    "extract_target",
    "AlignedData",
    "VALID_TARGETS",
    # schemas
    "SpearmanResult",
    "ProbeResult",
    "ProbeBundle",
    "MIResult",
    "RSAResult",
    "UMAPResult",
    "AnalysisResults",
    "SummaryRow",
    # analysers
    "SpearmanAnalyzer",
    "LinearProbeAnalyzer",
    "MLPProbeAnalyzer",
    "run_probe_bundle",
    "MIAnalyzer",
    "RSAAnalyzer",
    "UMAPAnalyzer",
    # runner
    "AnalysisRunner",
    # reporting
    "flatten_results",
    "group_by_model",
    "group_by_analysis",
    "best_per_target",
    "paper_summary_table",
    "save_paper_table",
]
