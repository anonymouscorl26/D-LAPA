"""Smoke test: `lapa-geom probe-libero3 --help` exits 0 and is registered."""
from __future__ import annotations

import subprocess
import sys


def test_probe_libero3_help_works() -> None:
    """The probe-libero3 subcommand must be registered and respond to --help."""
    result = subprocess.run(
        [sys.executable, "-m", "lapa_geom.cli", "probe-libero3", "--help"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, (
        f"probe-libero3 --help failed (rc={result.returncode}):\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )
    assert "probe-libero3" in result.stdout
    assert "--data-dir" in result.stdout
    assert "--ridge-only" in result.stdout
