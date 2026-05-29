"""Extract VQGAN codebook embeddings (8192, 64) from the LAPA checkpoint.

Output:
    outputs/_vqgan_codebook_embeddings.npy   shape=(8192, 64) dtype=float32

The VQGAN checkpoint is a pickled JAX param tree at
``lapa_checkpoints/vqgan``; the codebook lives at
``params['quantize']['embeddings']`` (see vendor LAPA `latent_pretraining/vqgan.py`).
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from lapa_geom.utils.paths import load_paths  # noqa: E402

_PATHS = load_paths()
VQGAN_CKPT = Path(_PATHS["checkpoints"]["lapa"]) / "vqgan"
OUT_PATH   = Path(_PATHS["outputs"]["root"]) / "_vqgan_codebook_embeddings.npy"


def main() -> None:
    with open(VQGAN_CKPT, "rb") as f:
        params = pickle.load(f)
    emb = np.asarray(params["quantize"]["embeddings"], dtype=np.float32)
    assert emb.shape == (8192, 64), f"unexpected codebook shape: {emb.shape}"
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUT_PATH, emb)
    print(f"saved {emb.shape} {emb.dtype} to {OUT_PATH}")


if __name__ == "__main__":
    main()
