"""Model checkpoint download utilities.

Public API:
    resolve_checkpoint(checkpoint_path, checkpoint_url, cache_dir, model_type) -> Path
    download_model(model_type, destination) -> Path
"""

from __future__ import annotations

import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

# Maps model_type identifiers to their canonical download URLs.
# Add entries here once LAPA checkpoints are published.
_MODEL_REGISTRY: dict[str, str] = {
    # "lapa_rgb":   "https://example.com/checkpoints/lapa_rgb.pth",
    # "lapa_depth": "https://example.com/checkpoints/lapa_depth.pth",
}


def resolve_checkpoint(
    *,
    checkpoint_path: Optional[Path],
    checkpoint_url: Optional[str],
    cache_dir: Path,
    model_type: str,
) -> Path:
    """Return the local path to a checkpoint file, downloading if needed.

    Resolution order:
      1. If ``checkpoint_path`` is set and exists on disk, return it.
      2. If ``checkpoint_url`` is set, download to ``cache_dir`` and return the path.
      3. If ``model_type`` is in the built-in registry, download to ``cache_dir``.
      4. Otherwise raise FileNotFoundError.

    Args:
        checkpoint_path: Explicit local path (optional).
        checkpoint_url:  Explicit download URL (optional).
        cache_dir:       Directory to cache downloaded files.
        model_type:      Canonical model identifier used for registry lookup and
                         as the cache filename stem.

    Returns:
        Path to the checkpoint file.

    Raises:
        FileNotFoundError: If ``checkpoint_path`` is set but not found, or no URL
                           is available and the model is not in the registry.
        RuntimeError:      If download fails (network error, HTTP error, etc.).
    """
    # 1. Explicit local path.
    if checkpoint_path is not None:
        p = Path(checkpoint_path)
        if not p.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at {p!s}. "
                "Provide a valid checkpoint_path or set checkpoint_url."
            )
        return p

    # 2. Explicit URL.
    url = checkpoint_url

    # 3. Registry fallback.
    if url is None:
        url = _MODEL_REGISTRY.get(model_type)

    if url is None:
        raise FileNotFoundError(
            f"No checkpoint found for model_type={model_type!r}. "
            "Set FeatureConfig.checkpoint_path to an existing file, "
            "or set checkpoint_url to a download URL. "
            f"Known model types: {sorted(_MODEL_REGISTRY.keys()) or ['(none yet)']}"
        )

    return _download_url(url=url, cache_dir=cache_dir, model_type=model_type)


def _download_url(url: str, cache_dir: Path, model_type: str) -> Path:
    """Stream ``url`` to ``cache_dir/<filename>`` and return the path.

    Args:
        url:        HTTP(S) URL to download.
        cache_dir:  Destination directory (created if absent).
        model_type: Used to derive a fallback filename when the URL has no
                    meaningful basename.

    Returns:
        Path to the downloaded file.

    Raises:
        RuntimeError: On any network or HTTP error.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    filename = Path(url).name or f"{model_type}.pth"
    dest = cache_dir / filename

    if dest.exists():
        return dest

    try:
        urllib.request.urlretrieve(url, dest)  # noqa: S310 — URL is from trusted registry/config
    except urllib.error.URLError as exc:
        # Clean up partial downloads.
        if dest.exists():
            dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download checkpoint for model_type={model_type!r} from {url!r}: {exc}"
        ) from exc

    return dest


def download_model(model_type: str, destination: Path) -> Path:
    """Download a model checkpoint to a local directory using the built-in registry.

    Args:
        model_type:  Canonical model identifier, e.g. ``'lapa_rgb'``.
        destination: Local directory where the checkpoint will be saved.

    Returns:
        Path to the downloaded checkpoint file within ``destination``.

    Raises:
        FileNotFoundError: If ``model_type`` is not in the registry.
        RuntimeError:      If the download fails.
    """
    if model_type not in _MODEL_REGISTRY:
        raise FileNotFoundError(
            f"Unknown model_type={model_type!r}. "
            f"Known types: {sorted(_MODEL_REGISTRY.keys()) or ['(none yet — add to _MODEL_REGISTRY)']}"
        )
    url = _MODEL_REGISTRY[model_type]
    return _download_url(url=url, cache_dir=destination, model_type=model_type)

