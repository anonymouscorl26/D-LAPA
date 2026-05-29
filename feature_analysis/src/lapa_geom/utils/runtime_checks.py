"""Runtime availability checks for the LAPA model dependency.

This module provides fast, side-effect-free helpers that detect whether the
LAPA runtime is ready to use before attempting expensive model loading.

All functions are safe to call in any environment.  They never trigger model
weight loading and never make network requests.

Public API
----------
is_lapa_runtime_available() -> bool
require_lapa_runtime() -> None
validate_lapa_checkpoint_dir(path) -> CheckpointValidation
summarize_lapa_runtime(path=None) -> str

Typical usage
-------------
>>> from lapa_geom.utils.runtime_checks import (
...     is_lapa_runtime_available,
...     validate_lapa_checkpoint_dir,
...     summarize_lapa_runtime,
... )
>>> print(summarize_lapa_runtime("/data/checkpoints/LAPA-7B-openx"))
LAPA runtime:  AVAILABLE
Checkpoint:    VALID  (/data/checkpoints/LAPA-7B-openx)
  tokenizer.model  OK
  vqgan/           OK
  params/          OK
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Expected checkpoint layout
# ---------------------------------------------------------------------------

#: Relative paths that must exist inside a valid LAPA checkpoint directory.
#: These correspond to the three artefacts published on Hugging Face:
#: https://huggingface.co/latent-action-pretraining/LAPA-7B-openx
REQUIRED_CHECKPOINT_ENTRIES: tuple[str, ...] = (
    "tokenizer.model",
    "vqgan",
    "params",
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class CheckpointValidation:
    """Result of validating a single checkpoint directory.

    Attributes:
        path:     The directory that was inspected.
        is_valid: True when all required entries are present.
        present:  Mapping from entry name → True/False.
        missing:  List of entries that were not found.
        message:  Human-readable summary for display or logging.
    """

    path: Path
    is_valid: bool
    present: dict[str, bool] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    message: str = ""

    def __str__(self) -> str:
        return self.message


# ---------------------------------------------------------------------------
# Runtime availability
# ---------------------------------------------------------------------------


def is_lapa_runtime_available() -> bool:
    """Return True if ``latent_pretraining`` can be imported.

    This check is fast — it performs only a top-level import attempt and does
    not initialise any JAX devices or load model weights.

    Returns:
        True if ``latent_pretraining`` is importable, False otherwise.
    """
    try:
        import latent_pretraining  # noqa: F401
        return True
    except ImportError:
        return False


def require_lapa_runtime() -> None:
    """Raise ``NotImplementedError`` with an actionable message if the runtime is absent.

    This is a convenience wrapper for call sites that should fail loudly rather
    than return a boolean.

    Raises:
        NotImplementedError: If ``latent_pretraining`` cannot be imported.
    """
    if not is_lapa_runtime_available():
        raise NotImplementedError(
            "The LAPA runtime ('latent_pretraining' package) is not installed.\n"
            "\n"
            "The latent_pretraining package is vendored as a git submodule.\n"
            "Initialise it with:\n"
            "  git submodule update --init\n"
            "\n"
            "Then install the remaining LAPA runtime dependencies with uv (recommended):\n"
            "  uv sync --extra lapa-runtime\n"
            "\n"
            "Or with pip (bare environments without uv):\n"
            "  pip install git+https://github.com/lhao499/tux.git\n"
            "  pip install 'jax[cuda12]==0.4.23' \\\n"
            "    --find-links https://storage.googleapis.com/jax-releases/jax_cuda_releases.html\n"
            "  pip install -r requirements-lapa.txt\n"
            "\n"
            "Then verify with:\n"
            "  lapa-geom check-runtime"
        )


# ---------------------------------------------------------------------------
# Checkpoint validation
# ---------------------------------------------------------------------------


def validate_lapa_checkpoint_dir(path: Path | str) -> CheckpointValidation:
    """Validate that a directory contains the required LAPA checkpoint files.

    Checks for the presence of ``tokenizer.model``, ``vqgan/``, and ``params/``
    inside ``path``.  Does not read file contents or load any weights.

    Args:
        path: Path to the directory to inspect.

    Returns:
        A :class:`CheckpointValidation` with ``is_valid=True`` when all
        required entries are present.
    """
    path = Path(path)

    if not path.exists():
        return CheckpointValidation(
            path=path,
            is_valid=False,
            present={e: False for e in REQUIRED_CHECKPOINT_ENTRIES},
            missing=list(REQUIRED_CHECKPOINT_ENTRIES),
            message=(
                f"Checkpoint directory does not exist: {path!s}\n"
                "Download from:\n"
                "  https://huggingface.co/latent-action-pretraining/LAPA-7B-openx"
            ),
        )

    if not path.is_dir():
        return CheckpointValidation(
            path=path,
            is_valid=False,
            present={e: False for e in REQUIRED_CHECKPOINT_ENTRIES},
            missing=list(REQUIRED_CHECKPOINT_ENTRIES),
            message=(
                f"Checkpoint path exists but is not a directory: {path!s}\n"
                "The checkpoint must be a directory containing "
                "tokenizer.model, vqgan/, and params/."
            ),
        )

    present: dict[str, bool] = {}
    missing: list[str] = []
    for entry in REQUIRED_CHECKPOINT_ENTRIES:
        exists = (path / entry).exists()
        present[entry] = exists
        if not exists:
            missing.append(entry)

    is_valid = len(missing) == 0

    if is_valid:
        lines = [
            f"Checkpoint VALID: {path!s}",
            *(f"  {entry}  OK" for entry in REQUIRED_CHECKPOINT_ENTRIES),
        ]
    else:
        lines = [
            f"Checkpoint INVALID: {path!s}",
            f"  Missing entries ({len(missing)}/{len(REQUIRED_CHECKPOINT_ENTRIES)}):",
            *(f"  ✗ {e}" for e in missing),
            *(f"  ✓ {e}" for e in REQUIRED_CHECKPOINT_ENTRIES if present.get(e)),
            "",
            "Download missing files from:",
            "  https://huggingface.co/latent-action-pretraining/LAPA-7B-openx",
        ]

    return CheckpointValidation(
        path=path,
        is_valid=is_valid,
        present=present,
        missing=missing,
        message="\n".join(lines),
    )


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def summarize_lapa_runtime(checkpoint_path: Optional[Path | str] = None) -> str:
    """Return a concise human-readable summary of LAPA runtime readiness.

    Args:
        checkpoint_path: Optional path to a checkpoint directory.
                         When None, checkpoint status is omitted.

    Returns:
        A multi-line string suitable for printing to a terminal.

    Example output (runtime available, valid checkpoint)::

        LAPA runtime:  AVAILABLE  (latent_pretraining importable)
        Checkpoint:    VALID  (/data/checkpoints/LAPA-7B-openx)
          tokenizer.model  OK
          vqgan/           OK
          params/          OK

    Example output (runtime missing, no checkpoint)::

        LAPA runtime:  MISSING
          Install: git clone https://github.com/LatentActionPretraining/LAPA.git
                   pip install -r requirements-lapa.txt && pip install -e ./LAPA
    """
    lines: list[str] = []

    runtime_ok = is_lapa_runtime_available()
    if runtime_ok:
        lines.append("LAPA runtime:  AVAILABLE  (latent_pretraining importable)")
    else:
        lines.append("LAPA runtime:  MISSING")
        lines.append(
            "  Install: git clone https://github.com/LatentActionPretraining/LAPA.git"
        )
        lines.append(
            "           pip install -r requirements-lapa.txt && pip install -e ./LAPA"
        )

    if checkpoint_path is not None:
        cv = validate_lapa_checkpoint_dir(checkpoint_path)
        prefix = "VALID" if cv.is_valid else "INVALID"
        lines.append(f"Checkpoint:    {prefix}  ({cv.path!s})")
        for entry in REQUIRED_CHECKPOINT_ENTRIES:
            status = "OK" if cv.present.get(entry, False) else "MISSING"
            lines.append(f"  {entry:<20} {status}")
        if cv.missing:
            lines.append("")
            lines.append(
                "  Download missing files from: "
                "https://huggingface.co/latent-action-pretraining/LAPA-7B-openx"
            )

    return "\n".join(lines)
