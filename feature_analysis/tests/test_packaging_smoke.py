"""Packaging smoke tests (Pass 4).

Validates that pyproject.toml is present, parseable, and consistent with
the installed package metadata.

Uses Python 3.11+'s built-in `tomllib`; falls back to `tomli` for 3.10.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Locate the project root (parent of this tests/ directory).
_TESTS_DIR = Path(__file__).parent
_PROJECT_ROOT = _TESTS_DIR.parent
_PYPROJECT_PATH = _PROJECT_ROOT / "pyproject.toml"


# ---------------------------------------------------------------------------
# tomllib / tomli compatibility
# ---------------------------------------------------------------------------


def _load_toml(path: Path) -> dict:
    if sys.version_info >= (3, 11):
        import tomllib  # built-in

        with open(path, "rb") as fh:
            return tomllib.load(fh)
    else:
        try:
            import tomli  # pip install tomli

            with open(path, "rb") as fh:
                return tomli.load(fh)
        except ImportError:
            pytest.skip("tomli not installed (Python < 3.11); skipping TOML tests.")


# ---------------------------------------------------------------------------
# pyproject.toml existence and parseability
# ---------------------------------------------------------------------------


class TestPyprojectToml:
    def test_pyproject_toml_exists(self) -> None:
        assert _PYPROJECT_PATH.exists(), f"pyproject.toml not found at {_PYPROJECT_PATH}"

    def test_pyproject_toml_is_parseable(self) -> None:
        data = _load_toml(_PYPROJECT_PATH)
        assert isinstance(data, dict)

    def test_project_section_present(self) -> None:
        data = _load_toml(_PYPROJECT_PATH)
        assert "project" in data, "pyproject.toml must have a [project] section"

    def test_project_name(self) -> None:
        data = _load_toml(_PYPROJECT_PATH)
        assert data["project"]["name"] == "lapa-geo-correlation"

    def test_project_version_matches_package(self) -> None:
        data = _load_toml(_PYPROJECT_PATH)
        toml_version = data["project"]["version"]
        from lapa_geom import __version__

        assert toml_version == __version__, (
            f"pyproject.toml version {toml_version!r} does not match "
            f"lapa_geom.__version__ {__version__!r}"
        )

    def test_requires_python_field(self) -> None:
        data = _load_toml(_PYPROJECT_PATH)
        assert "requires-python" in data["project"]

    def test_requires_python_is_310_or_higher(self) -> None:
        data = _load_toml(_PYPROJECT_PATH)
        req = data["project"]["requires-python"]
        # Must mention 3.10 in some form.
        assert "3.10" in req or "3.11" in req or "3.12" in req, (
            f"requires-python={req!r} does not target Python 3.10+"
        )

    def test_entry_point_present(self) -> None:
        data = _load_toml(_PYPROJECT_PATH)
        scripts = data.get("project", {}).get("scripts", {})
        assert "lapa-geom" in scripts, (
            "pyproject.toml must define the 'lapa-geom' entry point under [project.scripts]"
        )

    def test_entry_point_points_to_correct_module(self) -> None:
        data = _load_toml(_PYPROJECT_PATH)
        ep = data["project"]["scripts"]["lapa-geom"]
        assert "lapa_geom.cli" in ep, (
            f"Entry point {ep!r} must point to 'lapa_geom.cli'"
        )

    def test_entry_point_references_app(self) -> None:
        data = _load_toml(_PYPROJECT_PATH)
        ep = data["project"]["scripts"]["lapa-geom"]
        assert "app" in ep, f"Entry point {ep!r} must reference ':app'"

    def test_build_system_present(self) -> None:
        data = _load_toml(_PYPROJECT_PATH)
        assert "build-system" in data

    def test_dependencies_present(self) -> None:
        data = _load_toml(_PYPROJECT_PATH)
        deps = data["project"].get("dependencies", [])
        assert len(deps) > 0, "project.dependencies must not be empty"

    def test_pydantic_in_dependencies(self) -> None:
        data = _load_toml(_PYPROJECT_PATH)
        deps = " ".join(data["project"].get("dependencies", []))
        assert "pydantic" in deps.lower()

    def test_numpy_in_dependencies(self) -> None:
        data = _load_toml(_PYPROJECT_PATH)
        deps = " ".join(data["project"].get("dependencies", []))
        assert "numpy" in deps.lower()


# ---------------------------------------------------------------------------
# Import smoke test
# ---------------------------------------------------------------------------


class TestPackageImports:
    def test_lapa_geom_importable(self) -> None:
        import lapa_geom  # noqa: F401

    def test_version_string_is_semver_like(self) -> None:
        from lapa_geom import __version__

        parts = __version__.split(".")
        assert len(parts) == 3, f"__version__={__version__!r} is not semver (X.Y.Z)"
        assert all(p.isdigit() for p in parts), (
            f"__version__={__version__!r}: all parts must be digits"
        )

    def test_cli_app_importable(self) -> None:
        from lapa_geom.cli import app  # noqa: F401

    def test_features_package_importable(self) -> None:
        from lapa_geom.features import (  # noqa: F401
            BaseFeatureExtractor,
            FeatureVector,
            FusedFeatureExtractor,
            LapaDepthExtractor,
            LapaRgbExtractor,
        )

    def test_data_package_importable(self) -> None:
        from lapa_geom.data import (  # noqa: F401
            BaseDatasetAdapter,
            CalvinAdapter,
            FramePairSample,
        )

    def test_metrics_importable(self) -> None:
        from lapa_geom.metrics.gt_computer import GroundTruthComputer  # noqa: F401
