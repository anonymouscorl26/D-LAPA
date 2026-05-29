"""Tests for src/lapa_geom/utils/download.py (Pass 4).

Covers:
  - resolve_checkpoint: local path passthrough, explicit URL, registry fallback, errors
  - download_model: unknown model_type raises FileNotFoundError
  - _download_url: mocked network download, directory creation
"""

from __future__ import annotations

import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from lapa_geom.utils.download import download_model, resolve_checkpoint


# ---------------------------------------------------------------------------
# resolve_checkpoint — local path passthrough
# ---------------------------------------------------------------------------


class TestResolveCheckpointLocal:
    def test_existing_local_path_returned_directly(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "model.pth"
        ckpt.write_bytes(b"weights")
        result = resolve_checkpoint(
            checkpoint_path=ckpt,
            checkpoint_url=None,
            cache_dir=tmp_path / "cache",
            model_type="lapa_rgb",
        )
        assert result == ckpt

    def test_missing_local_path_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="checkpoint"):
            resolve_checkpoint(
                checkpoint_path=tmp_path / "nonexistent.pth",
                checkpoint_url=None,
                cache_dir=tmp_path / "cache",
                model_type="lapa_rgb",
            )

    def test_local_path_takes_priority_over_url(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "model.pth"
        ckpt.write_bytes(b"weights")
        result = resolve_checkpoint(
            checkpoint_path=ckpt,
            checkpoint_url="https://example.com/model.pth",
            cache_dir=tmp_path / "cache",
            model_type="lapa_rgb",
        )
        assert result == ckpt  # no download attempted


# ---------------------------------------------------------------------------
# resolve_checkpoint — no checkpoint available
# ---------------------------------------------------------------------------


class TestResolveCheckpointNoSource:
    def test_no_path_no_url_no_registry_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="model_type"):
            resolve_checkpoint(
                checkpoint_path=None,
                checkpoint_url=None,
                cache_dir=tmp_path,
                model_type="lapa_rgb",  # not in registry
            )

    def test_error_message_mentions_unknown_type(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="lapa_rgb"):
            resolve_checkpoint(
                checkpoint_path=None,
                checkpoint_url=None,
                cache_dir=tmp_path,
                model_type="lapa_rgb",
            )


# ---------------------------------------------------------------------------
# resolve_checkpoint — explicit URL (mocked download)
# ---------------------------------------------------------------------------


class TestResolveCheckpointUrl:
    def test_explicit_url_downloads_to_cache(self, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        dest_file = cache / "model.pth"

        def fake_retrieve(url: str, filename: str) -> None:
            Path(filename).write_bytes(b"downloaded")

        with patch("lapa_geom.utils.download.urllib.request.urlretrieve", side_effect=fake_retrieve):
            result = resolve_checkpoint(
                checkpoint_path=None,
                checkpoint_url="https://example.com/model.pth",
                cache_dir=cache,
                model_type="lapa_rgb",
            )

        assert result == dest_file
        assert dest_file.read_bytes() == b"downloaded"

    def test_explicit_url_creates_cache_dir(self, tmp_path: Path) -> None:
        cache = tmp_path / "deep" / "nested" / "cache"

        def fake_retrieve(url: str, filename: str) -> None:
            Path(filename).write_bytes(b"ok")

        with patch("lapa_geom.utils.download.urllib.request.urlretrieve", side_effect=fake_retrieve):
            resolve_checkpoint(
                checkpoint_path=None,
                checkpoint_url="https://example.com/lapa_rgb.pth",
                cache_dir=cache,
                model_type="lapa_rgb",
            )

        assert cache.exists()

    def test_url_skips_download_if_file_already_cached(self, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        cache.mkdir()
        cached = cache / "model.pth"
        cached.write_bytes(b"already here")

        with patch(
            "lapa_geom.utils.download.urllib.request.urlretrieve"
        ) as mock_retrieve:
            result = resolve_checkpoint(
                checkpoint_path=None,
                checkpoint_url="https://example.com/model.pth",
                cache_dir=cache,
                model_type="lapa_rgb",
            )
            mock_retrieve.assert_not_called()

        assert result == cached

    def test_url_network_error_raises_runtime_error(self, tmp_path: Path) -> None:
        def fail_retrieve(url: str, filename: str) -> None:
            raise urllib.error.URLError("network unreachable")

        with patch(
            "lapa_geom.utils.download.urllib.request.urlretrieve", side_effect=fail_retrieve
        ):
            with pytest.raises(RuntimeError, match="Failed to download"):
                resolve_checkpoint(
                    checkpoint_path=None,
                    checkpoint_url="https://example.com/model.pth",
                    cache_dir=tmp_path / "cache",
                    model_type="lapa_rgb",
                )

    def test_url_network_error_cleans_up_partial_file(self, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        cache.mkdir()
        dest = cache / "model.pth"

        def fail_after_creating(url: str, filename: str) -> None:
            Path(filename).write_bytes(b"partial")
            raise urllib.error.URLError("disconnected mid-transfer")

        with patch(
            "lapa_geom.utils.download.urllib.request.urlretrieve",
            side_effect=fail_after_creating,
        ):
            with pytest.raises(RuntimeError):
                resolve_checkpoint(
                    checkpoint_path=None,
                    checkpoint_url="https://example.com/model.pth",
                    cache_dir=cache,
                    model_type="lapa_rgb",
                )

        assert not dest.exists()


# ---------------------------------------------------------------------------
# download_model — public API
# ---------------------------------------------------------------------------


class TestDownloadModel:
    def test_unknown_model_type_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="lapa_rgb"):
            download_model(model_type="lapa_rgb", destination=tmp_path)

    def test_unknown_model_type_error_mentions_known_types(self, tmp_path: Path) -> None:
        try:
            download_model(model_type="nonexistent_model", destination=tmp_path)
        except FileNotFoundError as exc:
            assert "nonexistent_model" in str(exc)

    def test_registered_model_downloads(self, tmp_path: Path) -> None:
        fake_url = "https://example.com/fake_model.pth"

        def fake_retrieve(url: str, filename: str) -> None:
            Path(filename).write_bytes(b"ckpt")

        with patch("lapa_geom.utils.download._MODEL_REGISTRY", {"test_model": fake_url}):
            with patch(
                "lapa_geom.utils.download.urllib.request.urlretrieve",
                side_effect=fake_retrieve,
            ):
                result = download_model(model_type="test_model", destination=tmp_path)

        assert result.name == "fake_model.pth"
        assert result.read_bytes() == b"ckpt"
