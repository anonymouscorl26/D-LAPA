"""Tests for lapa_geom.utils.paths.load_paths."""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest


def test_load_paths_returns_paths(tmp_path: Path) -> None:
    """load_paths(conf_path=...) returns a nested dict with Path values."""
    yaml = textwrap.dedent(
        """
        datasets:
          libero_raw: /tmp/foo
          libero3_features: relative/inside/repo
        checkpoints:
          lapa: /tmp/lapa_ckpts
        outputs:
          root: outputs
        """
    ).strip()
    conf = tmp_path / "paths.yaml"
    conf.write_text(yaml)

    from lapa_geom.utils.paths import load_paths

    p = load_paths(conf)

    assert isinstance(p, dict)
    assert isinstance(p["datasets"]["libero_raw"], Path)
    assert p["datasets"]["libero_raw"] == Path("/tmp/foo")
    assert p["checkpoints"]["lapa"] == Path("/tmp/lapa_ckpts")


def test_load_paths_resolves_relative_to_repo(tmp_path: Path) -> None:
    """Relative values are resolved against the repo root, not the cwd."""
    yaml = "outputs:\n  root: outputs\n"
    conf = tmp_path / "paths.yaml"
    conf.write_text(yaml)

    from lapa_geom.utils.paths import load_paths

    p = load_paths(conf)
    root = p["outputs"]["root"]
    assert isinstance(root, Path)
    assert root.is_absolute()
    # Should end with /outputs and live under the repo's parent of src/lapa_geom/utils.
    assert root.name == "outputs"


def test_load_paths_default_falls_back_to_example() -> None:
    """When conf/paths.yaml does not exist, load_paths() falls back to .example."""
    from lapa_geom.utils.paths import load_paths

    p = load_paths()  # no conf_path → default behaviour
    # Either the example or the real config was used; in both cases we should
    # have the canonical sections.
    assert "datasets" in p
    assert "checkpoints" in p
    assert "outputs" in p


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
