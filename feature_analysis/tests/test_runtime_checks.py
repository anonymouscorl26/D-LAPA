"""Unit tests for src/lapa_geom/utils/runtime_checks.py.

These tests never import the real LAPA runtime and never require a real
checkpoint.  They run in all environments (CI included).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from lapa_geom.utils.runtime_checks import (
    REQUIRED_CHECKPOINT_ENTRIES,
    CheckpointValidation,
    is_lapa_runtime_available,
    require_lapa_runtime,
    summarize_lapa_runtime,
    validate_lapa_checkpoint_dir,
)


# ---------------------------------------------------------------------------
# is_lapa_runtime_available
# ---------------------------------------------------------------------------


class TestIsLapaRuntimeAvailable:
    def test_returns_false_when_import_fails(self) -> None:
        with patch.dict("sys.modules", {"latent_pretraining": None}):
            result = is_lapa_runtime_available()
        assert result is False

    def test_returns_true_when_import_succeeds(self) -> None:
        import types

        fake_module = types.ModuleType("latent_pretraining")
        with patch.dict("sys.modules", {"latent_pretraining": fake_module}):
            result = is_lapa_runtime_available()
        assert result is True

    def test_returns_bool(self) -> None:
        result = is_lapa_runtime_available()
        assert isinstance(result, bool)


# ---------------------------------------------------------------------------
# require_lapa_runtime
# ---------------------------------------------------------------------------


class TestRequireLapaRuntime:
    def test_raises_not_implemented_when_unavailable(self) -> None:
        with patch(
            "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
            return_value=False,
        ):
            with pytest.raises(NotImplementedError) as exc_info:
                require_lapa_runtime()
        msg = str(exc_info.value)
        # Must be actionable: tell the user what to do
        assert "git submodule" in msg
        assert "LAPA" in msg
        assert "latent_pretraining" in msg

    def test_does_not_raise_when_available(self) -> None:
        with patch(
            "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
            return_value=True,
        ):
            require_lapa_runtime()  # must not raise

    def test_error_mentions_requirements_file(self) -> None:
        with patch(
            "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
            return_value=False,
        ):
            with pytest.raises(NotImplementedError) as exc_info:
                require_lapa_runtime()
        assert "requirements-lapa.txt" in str(exc_info.value)

    def test_error_mentions_check_runtime_command(self) -> None:
        with patch(
            "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
            return_value=False,
        ):
            with pytest.raises(NotImplementedError) as exc_info:
                require_lapa_runtime()
        assert "check-runtime" in str(exc_info.value)


# ---------------------------------------------------------------------------
# validate_lapa_checkpoint_dir
# ---------------------------------------------------------------------------


class TestValidateLapaCheckpointDir:
    def test_nonexistent_path_is_invalid(self, tmp_path: Path) -> None:
        result = validate_lapa_checkpoint_dir(tmp_path / "does_not_exist")
        assert isinstance(result, CheckpointValidation)
        assert result.is_valid is False
        assert len(result.missing) == len(REQUIRED_CHECKPOINT_ENTRIES)

    def test_nonexistent_message_mentions_huggingface(self, tmp_path: Path) -> None:
        result = validate_lapa_checkpoint_dir(tmp_path / "does_not_exist")
        assert "huggingface" in result.message.lower()

    def test_file_instead_of_directory_is_invalid(self, tmp_path: Path) -> None:
        not_a_dir = tmp_path / "file.bin"
        not_a_dir.write_bytes(b"\x00")
        result = validate_lapa_checkpoint_dir(not_a_dir)
        assert result.is_valid is False
        assert "not a directory" in result.message.lower()

    def test_empty_directory_is_invalid(self, tmp_path: Path) -> None:
        result = validate_lapa_checkpoint_dir(tmp_path)
        assert result.is_valid is False
        assert set(result.missing) == set(REQUIRED_CHECKPOINT_ENTRIES)

    def test_partial_checkpoint_reports_missing_entries(self, tmp_path: Path) -> None:
        # Create only tokenizer.model
        (tmp_path / "tokenizer.model").write_bytes(b"\x00")
        result = validate_lapa_checkpoint_dir(tmp_path)
        assert result.is_valid is False
        assert "tokenizer.model" not in result.missing
        assert "vqgan" in result.missing
        assert "params" in result.missing

    def test_valid_checkpoint_directory(self, tmp_path: Path) -> None:
        # Create all required entries (files or dirs are both accepted by .exists())
        (tmp_path / "tokenizer.model").write_bytes(b"\x00")
        (tmp_path / "vqgan").mkdir()
        (tmp_path / "params").mkdir()
        result = validate_lapa_checkpoint_dir(tmp_path)
        assert result.is_valid is True
        assert result.missing == []
        assert all(result.present.values())

    def test_valid_message_mentions_ok(self, tmp_path: Path) -> None:
        (tmp_path / "tokenizer.model").write_bytes(b"\x00")
        (tmp_path / "vqgan").mkdir()
        (tmp_path / "params").mkdir()
        result = validate_lapa_checkpoint_dir(tmp_path)
        assert "OK" in result.message or "VALID" in result.message.upper()

    def test_str_path_accepted(self, tmp_path: Path) -> None:
        result = validate_lapa_checkpoint_dir(str(tmp_path))
        assert isinstance(result, CheckpointValidation)

    def test_path_attribute_is_path_object(self, tmp_path: Path) -> None:
        result = validate_lapa_checkpoint_dir(tmp_path)
        assert isinstance(result.path, Path)

    def test_present_dict_covers_all_entries(self, tmp_path: Path) -> None:
        result = validate_lapa_checkpoint_dir(tmp_path)
        assert set(result.present.keys()) == set(REQUIRED_CHECKPOINT_ENTRIES)


# ---------------------------------------------------------------------------
# summarize_lapa_runtime
# ---------------------------------------------------------------------------


class TestSummarizeLapaRuntime:
    def test_returns_string(self) -> None:
        result = summarize_lapa_runtime()
        assert isinstance(result, str)

    def test_missing_runtime_string_contains_missing(self) -> None:
        with patch(
            "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
            return_value=False,
        ):
            result = summarize_lapa_runtime()
        assert "MISSING" in result

    def test_available_runtime_string_contains_available(self) -> None:
        with patch(
            "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
            return_value=True,
        ):
            result = summarize_lapa_runtime()
        assert "AVAILABLE" in result

    def test_checkpoint_path_included_in_output(self, tmp_path: Path) -> None:
        result = summarize_lapa_runtime(checkpoint_path=tmp_path)
        assert str(tmp_path) in result

    def test_valid_checkpoint_shows_ok(self, tmp_path: Path) -> None:
        (tmp_path / "tokenizer.model").write_bytes(b"\x00")
        (tmp_path / "vqgan").mkdir()
        (tmp_path / "params").mkdir()
        result = summarize_lapa_runtime(checkpoint_path=tmp_path)
        assert "VALID" in result
        assert "OK" in result

    def test_invalid_checkpoint_shows_invalid(self, tmp_path: Path) -> None:
        result = summarize_lapa_runtime(checkpoint_path=tmp_path)
        assert "INVALID" in result

    def test_no_checkpoint_omits_checkpoint_line(self) -> None:
        with patch(
            "lapa_geom.utils.runtime_checks.is_lapa_runtime_available",
            return_value=False,
        ):
            result = summarize_lapa_runtime(checkpoint_path=None)
        assert "Checkpoint" not in result
