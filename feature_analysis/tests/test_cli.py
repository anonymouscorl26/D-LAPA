"""Tests for the lapa-geom CLI commands.

Covers:
  - check-runtime --help
  - check-runtime without LAPA installed (expected in CI)
  - check-runtime with a mocked valid/invalid checkpoint directory
  - check-runtime exit codes
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from lapa_geom.cli import app

runner = CliRunner()


# ---------------------------------------------------------------------------
# check-runtime: --help
# ---------------------------------------------------------------------------


def test_check_runtime_help_exits_zero() -> None:
    result = runner.invoke(app, ["check-runtime", "--help"])
    assert result.exit_code == 0
    assert "check-runtime" in result.output.lower() or "runtime" in result.output.lower()


def test_check_runtime_help_mentions_checkpoint_option() -> None:
    result = runner.invoke(app, ["check-runtime", "--help"])
    assert result.exit_code == 0
    assert "checkpoint" in result.output.lower()


# ---------------------------------------------------------------------------
# check-runtime: runtime missing (CI state — latent_pretraining not installed)
# ---------------------------------------------------------------------------


def test_check_runtime_exits_nonzero_when_runtime_missing() -> None:
    """When the LAPA runtime is unavailable, check-runtime must exit non-zero."""
    with patch(
        "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
        return_value=False,
    ):
        result = runner.invoke(app, ["check-runtime"])
    assert result.exit_code != 0


def test_check_runtime_output_mentions_missing_when_unavailable() -> None:
    with patch(
        "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
        return_value=False,
    ):
        result = runner.invoke(app, ["check-runtime"])
    assert "MISSING" in result.output


def test_check_runtime_output_is_non_empty() -> None:
    result = runner.invoke(app, ["check-runtime"])
    assert len(result.output.strip()) > 0


# ---------------------------------------------------------------------------
# check-runtime: runtime available, no checkpoint
# ---------------------------------------------------------------------------


def test_check_runtime_exits_zero_when_runtime_available_no_checkpoint() -> None:
    with patch(
        "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
        return_value=True,
    ):
        result = runner.invoke(app, ["check-runtime"])
    assert result.exit_code == 0


def test_check_runtime_output_mentions_available() -> None:
    with patch(
        "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
        return_value=True,
    ):
        result = runner.invoke(app, ["check-runtime"])
    assert "AVAILABLE" in result.output


# ---------------------------------------------------------------------------
# check-runtime: with checkpoint directory (mocked)
# ---------------------------------------------------------------------------


def test_check_runtime_with_valid_checkpoint_dir_exits_zero(tmp_path: Path) -> None:
    """check-runtime with a fully populated checkpoint dir should exit 0."""
    (tmp_path / "tokenizer.model").write_bytes(b"\x00")
    (tmp_path / "vqgan").mkdir()
    (tmp_path / "params").mkdir()

    with patch(
        "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
        return_value=True,
    ):
        result = runner.invoke(app, ["check-runtime", "--checkpoint-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output


def test_check_runtime_with_valid_checkpoint_shows_valid(tmp_path: Path) -> None:
    (tmp_path / "tokenizer.model").write_bytes(b"\x00")
    (tmp_path / "vqgan").mkdir()
    (tmp_path / "params").mkdir()

    with patch(
        "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
        return_value=True,
    ):
        result = runner.invoke(app, ["check-runtime", "--checkpoint-dir", str(tmp_path)])
    assert "VALID" in result.output


def test_check_runtime_with_invalid_checkpoint_exits_nonzero(tmp_path: Path) -> None:
    """check-runtime with a checkpoint missing files must exit non-zero."""
    # Only tokenizer.model is present; vqgan/ and params/ are absent
    (tmp_path / "tokenizer.model").write_bytes(b"\x00")

    with patch(
        "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
        return_value=True,
    ):
        result = runner.invoke(app, ["check-runtime", "--checkpoint-dir", str(tmp_path)])
    assert result.exit_code != 0


def test_check_runtime_with_invalid_checkpoint_shows_invalid(tmp_path: Path) -> None:
    with patch(
        "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
        return_value=True,
    ):
        result = runner.invoke(app, ["check-runtime", "--checkpoint-dir", str(tmp_path)])
    # Should mention either INVALID or MISSING
    assert "INVALID" in result.output or "MISSING" in result.output


def test_check_runtime_with_nonexistent_checkpoint_exits_nonzero(tmp_path: Path) -> None:
    with patch(
        "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
        return_value=True,
    ):
        result = runner.invoke(
            app,
            ["check-runtime", "--checkpoint-dir", str(tmp_path / "does_not_exist")],
        )
    assert result.exit_code != 0


def test_check_runtime_runtime_missing_and_invalid_checkpoint_exits_nonzero(
    tmp_path: Path,
) -> None:
    """Both checks must fail — exit code must be non-zero."""
    with patch(
        "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
        return_value=False,
    ):
        result = runner.invoke(
            app,
            ["check-runtime", "--checkpoint-dir", str(tmp_path)],
        )
    assert result.exit_code != 0
    assert "MISSING" in result.output
