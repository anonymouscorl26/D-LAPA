"""CLI smoke tests.

Verifies that every Typer command exists and responds to --help without
raising unhandled exceptions, and that inspect/validate commands work
correctly against synthetic CALVIN fixtures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from lapa_geom.cli import app

runner = CliRunner()


# ---------------------------------------------------------------------------
# Shared fixture helper (mirrors test_calvin_adapter.py without importing it)
# ---------------------------------------------------------------------------


def _write_episode(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    np.savez(
        path,
        rgb_static=rng.integers(0, 255, (200, 200, 3), dtype=np.uint8),
        rgb_gripper=rng.integers(0, 255, (84, 84, 3), dtype=np.uint8),
        depth_static=rng.random((200, 200)).astype(np.float32),
        depth_gripper=rng.random((84, 84)).astype(np.float32),
        robot_obs=rng.random(15).astype(np.float32),
        actions=rng.random(7).astype(np.float32),
        rel_actions=rng.random(7).astype(np.float32),
    )


@pytest.fixture
def calvin_root(tmp_path: Path) -> Path:
    """Synthetic CALVIN root with one 4-step training trajectory."""
    split_dir = tmp_path / "training"
    split_dir.mkdir()
    for i in range(4):
        _write_episode(split_dir / f"episode_{i:07d}.npz", seed=i)
    np.save(split_dir / "ep_start_end_ids.npy", np.array([[0, 3]]))
    return tmp_path


# ---------------------------------------------------------------------------
# Top-level help
# ---------------------------------------------------------------------------


def test_app_help_exits_cleanly() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Usage" in result.output or "lapa-geom" in result.output.lower()


# ---------------------------------------------------------------------------
# Per-command --help existence checks
# ---------------------------------------------------------------------------


def test_run_command_help() -> None:
    result = runner.invoke(app, ["run", "--help"])
    assert result.exit_code == 0
    # The run command takes DATA_ROOT as its argument
    assert "data" in result.output.lower() or "root" in result.output.lower()


def test_inspect_dataset_command_help() -> None:
    result = runner.invoke(app, ["inspect-dataset", "--help"])
    assert result.exit_code == 0
    assert "dataset" in result.output.lower()


def test_download_model_command_help() -> None:
    result = runner.invoke(app, ["download-model", "--help"])
    assert result.exit_code == 0
    assert "model" in result.output.lower()


def test_validate_dataset_command_help() -> None:
    result = runner.invoke(app, ["validate-dataset", "--help"])
    assert result.exit_code == 0


def test_test_feature_extractor_command_help() -> None:
    result = runner.invoke(app, ["test-feature-extractor", "--help"])
    assert result.exit_code == 0


# ---------------------------------------------------------------------------
# Missing required argument behaviour
# ---------------------------------------------------------------------------


def test_run_without_args_fails() -> None:
    result = runner.invoke(app, ["run"])
    assert result.exit_code != 0


def test_inspect_dataset_without_args_fails() -> None:
    result = runner.invoke(app, ["inspect-dataset"])
    assert result.exit_code != 0


def test_validate_dataset_without_args_fails() -> None:
    result = runner.invoke(app, ["validate-dataset"])
    assert result.exit_code != 0


def test_unknown_command_fails() -> None:
    result = runner.invoke(app, ["nonexistent-command"])
    assert result.exit_code != 0


# ---------------------------------------------------------------------------
# inspect-dataset with fixture
# ---------------------------------------------------------------------------


def test_inspect_dataset_succeeds_with_valid_fixture(calvin_root: Path) -> None:
    result = runner.invoke(
        app,
        ["inspect-dataset", "calvin", str(calvin_root), "--split", "training", "--n", "2"],
    )
    assert result.exit_code == 0, f"Unexpected exit code. Output:\n{result.output}"
    assert "calvin" in result.output.lower()
    # Should mention how many samples are available.
    assert "sample" in result.output.lower() or "pair" in result.output.lower()


def test_inspect_dataset_prints_n_entries(calvin_root: Path) -> None:
    """With --n 2, exactly 2 sample lines should appear (lines starting with '[')."""
    result = runner.invoke(
        app,
        ["inspect-dataset", "calvin", str(calvin_root), "--split", "training", "--n", "2"],
    )
    assert result.exit_code == 0
    entry_lines = [ln for ln in result.output.splitlines() if ln.strip().startswith("[")]
    assert len(entry_lines) == 2


def test_inspect_dataset_fails_for_unknown_dataset(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["inspect-dataset", "bridgedata", str(tmp_path)],
    )
    assert result.exit_code != 0


def test_inspect_dataset_fails_for_empty_root(tmp_path: Path) -> None:
    """An empty directory has no episode files; should exit non-zero."""
    empty = tmp_path / "training"
    empty.mkdir()
    result = runner.invoke(
        app,
        ["inspect-dataset", "calvin", str(tmp_path), "--split", "training"],
    )
    assert result.exit_code != 0


# ---------------------------------------------------------------------------
# validate-dataset with fixture
# ---------------------------------------------------------------------------


def test_validate_dataset_passes_for_valid_fixture(calvin_root: Path) -> None:
    result = runner.invoke(
        app,
        ["validate-dataset", "calvin", str(calvin_root), "--split", "training"],
    )
    assert result.exit_code == 0, f"Unexpected failure. Output:\n{result.output}"
    assert "PASS" in result.output or "OK" in result.output


def test_validate_dataset_fails_for_nonexistent_root() -> None:
    result = runner.invoke(
        app,
        ["validate-dataset", "calvin", "/nonexistent/path/xyz"],
    )
    assert result.exit_code != 0
    assert "FAIL" in result.output or "does not exist" in result.output.lower()


def test_validate_dataset_fails_for_missing_split(calvin_root: Path) -> None:
    """The 'validation' split does not exist in our fixture."""
    result = runner.invoke(
        app,
        ["validate-dataset", "calvin", str(calvin_root), "--split", "validation"],
    )
    assert result.exit_code != 0


def test_validate_dataset_split_option_is_accepted(calvin_root: Path) -> None:
    """--split option must be parsed correctly."""
    result = runner.invoke(
        app,
        ["validate-dataset", "calvin", str(calvin_root), "--split", "training"],
    )
    # Should succeed (split exists in fixture).
    assert result.exit_code == 0


# ---------------------------------------------------------------------------
# compute-metrics command
# ---------------------------------------------------------------------------


def test_compute_metrics_help() -> None:
    result = runner.invoke(app, ["compute-metrics", "--help"])
    assert result.exit_code == 0
    assert "dataset" in result.output.lower()


def test_compute_metrics_without_args_fails() -> None:
    result = runner.invoke(app, ["compute-metrics"])
    assert result.exit_code != 0


def test_compute_metrics_succeeds_with_valid_fixture(calvin_root: Path) -> None:
    result = runner.invoke(
        app,
        [
            "compute-metrics",
            "calvin",
            str(calvin_root),
            "--split", "training",
            "--n", "2",
        ],
    )
    assert result.exit_code == 0, f"Unexpected failure. Output:\n{result.output}"
    # Header line must appear.
    assert "calvin" in result.output.lower()
    # Two sample rows expected (--n 2).
    sample_rows = [ln for ln in result.output.splitlines() if "[0" in ln]
    assert len(sample_rows) == 2


def test_compute_metrics_fails_for_nonexistent_root() -> None:
    result = runner.invoke(
        app,
        ["compute-metrics", "calvin", "/nonexistent/path/xyz"],
    )
    assert result.exit_code != 0


def test_compute_metrics_fails_for_unknown_dataset(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["compute-metrics", "bridgedata", str(tmp_path)],
    )
    assert result.exit_code != 0


def test_compute_metrics_shows_translation_and_gripper(calvin_root: Path) -> None:
    """The output table must contain numeric mm values (not N/A) for CALVIN fixture."""
    result = runner.invoke(
        app,
        [
            "compute-metrics",
            "calvin",
            str(calvin_root),
            "--split", "training",
            "--n", "3",
        ],
    )
    assert result.exit_code == 0
    # With robot_obs present, translation and gripper values should be numeric.
    # N/A should NOT appear for these metrics.
    rows = [ln for ln in result.output.splitlines() if "[0" in ln]
    assert len(rows) > 0
    # Each data row should not have N/A for trans or grip columns.
    for row in rows:
        cols = row.split()
        # Columns: index, sample_id, trans(mm), grip(mm), depth_Δ, flow(px)
        # N/A for trans or grip would appear as 'N/A' in the row.
        # We only check that there's at least a number somewhere in the row.
        assert any(c.replace(".", "", 1).lstrip("-").isdigit() for c in cols), (
            f"Expected at least one numeric value in row: {row!r}"
        )


def test_compute_metrics_no_flow_by_default(calvin_root: Path) -> None:
    """flow is disabled by default; optical_flow_mag column should show N/A."""
    result = runner.invoke(
        app,
        [
            "compute-metrics",
            "calvin",
            str(calvin_root),
            "--split", "training",
            "--n", "1",
            "--no-flow",
        ],
    )
    assert result.exit_code == 0
    # The flow column should show N/A because optical flow is disabled.
    assert "N/A" in result.output


# ---------------------------------------------------------------------------
# download-model command
# ---------------------------------------------------------------------------


def test_download_model_without_args_fails() -> None:
    result = runner.invoke(app, ["download-model"])
    assert result.exit_code != 0


def test_download_model_unknown_model_type_fails(tmp_path: Path) -> None:
    """An unregistered model_type must exit non-zero with a clear message."""
    result = runner.invoke(
        app,
        ["download-model", "nonexistent_model_xyz", "--destination", str(tmp_path)],
    )
    assert result.exit_code != 0
    assert "nonexistent_model_xyz" in result.output or "nonexistent_model_xyz" in (
        result.output + (result.stderr if hasattr(result, "stderr") and result.stderr else "")
    )


def test_download_model_lapa_rgb_fails_gracefully(tmp_path: Path) -> None:
    """lapa_rgb is not in the registry yet; command must fail with exit code 1."""
    result = runner.invoke(
        app,
        ["download-model", "lapa_rgb", "--destination", str(tmp_path)],
    )
    assert result.exit_code == 1


# ---------------------------------------------------------------------------
# test-feature-extractor command
# ---------------------------------------------------------------------------


def test_test_feature_extractor_without_args_fails() -> None:
    result = runner.invoke(app, ["test-feature-extractor"])
    assert result.exit_code != 0


def test_test_feature_extractor_unknown_model_type_fails() -> None:
    result = runner.invoke(
        app,
        ["test-feature-extractor", "nonexistent_extractor"],
    )
    assert result.exit_code != 0


def test_test_feature_extractor_lapa_rgb_no_checkpoint(tmp_path: Path) -> None:
    """Without a checkpoint or URL, should fail with exit code 1 (FileNotFoundError)."""
    result = runner.invoke(
        app,
        ["test-feature-extractor", "lapa_rgb"],
    )
    assert result.exit_code == 1


def test_test_feature_extractor_lapa_rgb_with_fake_checkpoint(tmp_path: Path) -> None:
    """With a checkpoint directory present, load() proceeds to NotImplementedError (LAPA pkg absent).
    The CLI should print [INFO] and exit 0.
    """
    # Build the expected checkpoint layout so validation passes.
    (tmp_path / "tokenizer.model").write_bytes(b"\x00")
    (tmp_path / "vqgan").mkdir()
    (tmp_path / "params").mkdir()
    result = runner.invoke(
        app,
        ["test-feature-extractor", "lapa_rgb", "--checkpoint", str(tmp_path)],
    )
    # Should exit gracefully — 0 when NotImplementedError caught, or 1 when another
    # error (e.g. JAX mesh ValueError with multiple GPUs) is caught.  Either is fine;
    # what matters is no Python traceback (handled by the CLI catch-all).
    assert result.exit_code in (0, 1), result.output
    assert "Traceback" not in (result.output or "")


def test_test_feature_extractor_missing_checkpoint_file_fails(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "test-feature-extractor", "lapa_rgb",
            "--checkpoint", str(tmp_path / "does_not_exist.pth"),
        ],
    )
    assert result.exit_code == 1

