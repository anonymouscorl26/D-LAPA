"""Reproducibility seed utilities.

Sets Python stdlib random and NumPy seeds.
A placeholder comment marks where a PyTorch seed call should be added once
torch is imported by this codebase.
"""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int) -> None:
    """Set seeds for Python random and NumPy RNGs.

    Args:
        seed: Integer seed value.  Use RuntimeConfig.seed for consistency.

    Note:
        Add ``torch.manual_seed(seed)`` here once PyTorch is in scope.
        [PLACEHOLDER] torch seed – deferred until torch dependency is added.
    """
    random.seed(seed)
    np.random.seed(seed)
