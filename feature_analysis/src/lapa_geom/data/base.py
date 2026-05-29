"""Abstract base class for all dataset adapters.

Contract:
  - Every adapter wraps one dataset and exposes an iterator of FramePairSample.
  - No dataset-specific type leaks beyond the adapter boundary.
  - Adding a new dataset (e.g. BridgeData) requires only a new subclass here;
    no other module changes are needed.

Adapter guarantees that ALL subclasses must honour:
  1. ``__iter__`` yields only FramePairSample objects.
  2. Frame pairs never cross trajectory boundaries.
  3. The ``dataset_name`` property matches ``DatasetConfig.name``.
  4. ``validate()`` is side-effect-free and returns a bool.

Optional capability – ``__len__``:
  Subclasses that know their sample count upfront (e.g. index-based adapters)
  should override ``__len__``.  Streaming adapters that cannot determine the
  count without iterating may leave it unimplemented; callers must check with
  ``hasattr(adapter, '__len__')`` or catch ``NotImplementedError``.

Config-driven behaviour (documented here for all subclasses):
  - ``config.split``       – which dataset split to load.
  - ``config.max_samples`` – cap on total yielded samples (``None`` = no cap).
  - ``config.stride``      – step between consecutive pair start-frames; 1 = all
                             overlapping pairs, 2 = every other pair, etc.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

from .sample import FramePairSample
from ..config import DatasetConfig


class BaseDatasetAdapter(ABC):
    """Abstract adapter that normalises a raw dataset into FramePairSample objects."""

    def __init__(self, config: DatasetConfig) -> None:
        """Initialise the adapter with a DatasetConfig.

        Args:
            config: Dataset-specific configuration including root path, split,
                    max_samples, and stride.
        """
        self.config = config

    def __len__(self) -> int:
        """Return the total number of consecutive frame-pair samples.

        The default implementation raises ``NotImplementedError``.
        Subclasses with pre-built indices (like CalvinAdapter) should override
        this to return the actual count.

        Raises:
            NotImplementedError: If the adapter does not support len().
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support len(). "
            "Override __len__ if the sample count is known upfront."
        )

    @abstractmethod
    def __iter__(self) -> Iterator[FramePairSample]:
        """Yield consecutive (t, t+1) FramePairSample objects.

        Frame pairs MUST be drawn from within a single trajectory; the adapter
        MUST NOT yield pairs that cross trajectory boundaries.

        Ordering: samples should be yielded in trajectory order, then timestep
        order within each trajectory.

        Raises:
            ValueError:          If a malformed sample file is encountered.
            NotImplementedError: Until implemented in the concrete subclass.
        """
        ...

    @abstractmethod
    def validate(self) -> bool:
        """Check that the dataset root exists and has the expected structure.

        Must be side-effect-free (no state mutation, no file writes).

        Returns:
            True if the dataset root is accessible and structurally valid.
        """
        ...

    @property
    @abstractmethod
    def dataset_name(self) -> str:
        """Return the canonical name for this dataset, e.g. ``'calvin'``."""
        ...
