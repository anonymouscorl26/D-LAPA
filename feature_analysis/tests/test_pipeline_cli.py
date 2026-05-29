"""Tests for CLI ablation flags (Pass 8).

Covers:
  - --ablation-mode appears in `lapa-geom run --help`
  - --depth-encoding appears in `lapa-geom run --help`
  - Invalid --ablation-mode exits non-zero
  - Invalid --depth-encoding exits non-zero
"""

from __future__ import annotations

from typer.testing import CliRunner

from lapa_geom.cli import app

runner = CliRunner()


def test_ablation_mode_in_help() -> None:
    result = runner.invoke(app, ["run", "--help"])
    assert "--ablation-mode" in result.output


def test_depth_encoding_in_help() -> None:
    result = runner.invoke(app, ["run", "--help"])
    assert "--depth-encoding" in result.output


def test_invalid_ablation_mode_exits_nonzero(tmp_path) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            str(tmp_path),
            "--ablation-mode",
            "totally_invalid_mode",
        ],
    )
    assert result.exit_code != 0


def test_invalid_depth_encoding_exits_nonzero(tmp_path) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            str(tmp_path),
            "--depth-encoding",
            "not_a_valid_encoding",
        ],
    )
    assert result.exit_code != 0
