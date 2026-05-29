#!/usr/bin/env python3
"""Reproduce the libero3 feature shards consumed by Track B.

This script is **documentation as code**. It does *not* re-implement the LAPA
inference loop — it just prints the exact upstream command that produced the
``feature_model{1..6}`` / ``z_depth_indices`` / ``z_depth_feature`` ``.pt``
shards that figX1..X6 (Track B) consume.

The authoritative invocation is the one shipped with the LAPA repo at::

    /home/linhkastner/lapa/LAPA/gen_z_rgb_train.sh
    /home/linhkastner/lapa/LAPA/gen_z_rgb_train_4x3090.sh    # multi-GPU variant

Both call ``latent_pretraining.inference_update_jsonl_train`` with the same
positional flags. The Track B shards in ``datasets.libero3_features`` were
produced by running this command for each libero shard (shard0..shard3) and
post-processing the resulting jsonl into per-step feature tensors.

Why a separate script? Because the upstream LAPA loop runs under JAX with a
1×1×1×1 mesh and expects a very specific path layout on the ssv2 dataset
side; reusing it verbatim is far less error-prone than rewriting it here.
"""
from __future__ import annotations

import shlex
import sys
import textwrap
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from lapa_geom.utils.paths import load_paths  # noqa: E402

_PATHS = load_paths()
LAPA_CKPT = Path(_PATHS["checkpoints"]["lapa"])
LAPA_SRC = Path(_PATHS["checkpoints"]["lapa_src"])

CMD_TEMPLATE = """\
# Step 1 — emit per-frame z_rgb codes and continuous features into a jsonl
# shard. Run on a single GPU (multi-GPU variant at gen_z_rgb_train_4x3090.sh).
cd {lapa_src} && \\
CUDA_VISIBLE_DEVICES={gpu} python -m latent_pretraining.inference_update_jsonl_train \\
    --dataset_root      {dataset_root} \\
    --frames_dirname    frames_train \\
    --labels_dirname    labels \\
    --folder_list       {dataset_root}/shards/train_folders_shard{shard}.txt \\
    --unshuffled_jsonl  {out_jsonl} \\
    --mesh_dim          1,1,1,1 \\
    --vqgan_checkpoint  {lapa_ckpt}/vqgan \\
    --vocab_file        {lapa_ckpt}/tokenizer.model \\
    --load_checkpoint   params::{lapa_ckpt}/streaming_params_22485_ssv2

# Step 2 — convert the jsonl shards into per-video .pt feature tensors. See
# scripts/build_pretrained_lapa_cache.py + the libero3 conversion script that
# was shipped on the LAPA side; the resulting .pt files live under
#   {libero3_features}
# and contain the keys:
#   z_rgb_indices, z_rgb_features    (LAPA RGB post-VQ / pre-VQ)
#   z_depth_indices, z_depth_feature (LAQ depth post-VQ / pre-VQ)
#   feature_model1..feature_model6   (intermediate MLP hidden states)
"""


def main() -> None:
    print(textwrap.dedent(__doc__).strip())
    print()
    print("Resolved paths from conf/paths.yaml:")
    for k in ("lapa", "lapa_src"):
        print(f"  checkpoints.{k:<10} = {_PATHS['checkpoints'][k]}")
    print(f"  datasets.libero3_features = {_PATHS['datasets']['libero3_features']}")
    print()
    cmd = CMD_TEMPLATE.format(
        lapa_src=shlex.quote(str(LAPA_SRC)),
        lapa_ckpt=shlex.quote(str(LAPA_CKPT)),
        dataset_root="/path/to/ssv2",
        out_jsonl="/path/to/z_rgb_train_shard0.jsonl",
        libero3_features=_PATHS["datasets"]["libero3_features"],
        shard=0,
        gpu=0,
    )
    print(cmd)


if __name__ == "__main__":
    main()
