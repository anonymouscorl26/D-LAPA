# Contributing

This document explains how to extend the codebase: adding a new dataset
adapter, a new feature extractor, or a new analysis method.

The core principle is: **extend through the existing interfaces**.  Each
extension point has a narrow contract.  If you follow it, the rest of the
pipeline (caching, manifests, CLI, tests) works without modification.

---

## Development setup

```bash
git clone <repo-url>
cd lapa-geo-correlation
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the test suite:

```bash
PYTHONPATH=src python3 -m pytest tests/ -v
```

All 617 tests should pass.  Do not submit a PR that breaks tests.

---

## Adding a new dataset adapter

### 1. Implement `BaseDatasetAdapter`

Create `src/lapa_geom/data/my_dataset_adapter.py`:

```python
from __future__ import annotations
from lapa_geom.data.base import BaseDatasetAdapter
from lapa_geom.data.sample import FramePairSample
from lapa_geom.config import DatasetConfig


class MyDatasetAdapter(BaseDatasetAdapter):

    def __init__(self, config: DatasetConfig) -> None:
        super().__init__(config)
        # Parse your dataset index here (do NOT load pixel data yet)

    def __len__(self) -> int:
        return len(self._index)

    def __iter__(self):
        for entry in self._index:
            yield self._load_sample(entry)

    def validate(self) -> bool:
        # Return True if the dataset root is valid for config.split
        return (self.config.root / "expected_dir").exists()

    def _load_sample(self, entry) -> FramePairSample:
        # Load pixels and robot obs for one frame pair
        return FramePairSample(
            rgb_t=...,      # (H, W, 3) uint8
            rgb_t1=...,     # (H, W, 3) uint8
            depth_t=None,   # or (H, W) float32
            depth_t1=None,
            robot_obs_t=None,
            robot_obs_t1=None,
            trajectory_id=...,
            timestep=...,
            dataset_name=self.config.name,
            sample_id=f"{self.config.name}_{entry['id']}",
        )
```

**Key invariants to maintain:**
- `rgb_t` and `rgb_t1` must be `uint8` with identical shapes.
- `depth_t` and `depth_t1` must both be present or both `None`.
- `robot_obs_t` and `robot_obs_t1` must both be present or both `None`.
- `sample_id` must be unique within a run.

### 2. Register the adapter in the pipeline

In `src/lapa_geom/pipeline/run_pipeline.py`, add to `_default_adapter_factory`:

```python
def _default_adapter_factory(config: DatasetConfig) -> BaseDatasetAdapter:
    match config.name:
        case "calvin":
            from lapa_geom.data.calvin_adapter import CalvinAdapter
            return CalvinAdapter(config)
        case "my_dataset":               # ← add this
            from lapa_geom.data.my_dataset_adapter import MyDatasetAdapter
            return MyDatasetAdapter(config)
        case _:
            raise ValueError(f"Unknown dataset: {config.name!r}")
```

### 3. Register the adapter in the CLI

In `src/lapa_geom/cli.py`, add to the `_build_adapter` helper:

```python
def _build_adapter(dataset: str, root: str, split: str) -> BaseDatasetAdapter:
    ...
    # The factory lookup is the same as run_pipeline — just pass config.name
```

### 4. Write tests

Add a test file `tests/test_my_dataset.py`.  Use synthetic fixtures (fake
directory trees, mocked file reads).  Do not commit real dataset files.

---

## Adding a new feature extractor

### 1. Implement `BaseFeatureExtractor`

Create `src/lapa_geom/features/my_extractor.py`:

```python
from __future__ import annotations
from lapa_geom.features.base import BaseFeatureExtractor, FeatureVector
from lapa_geom.data.sample import FramePairSample
from lapa_geom.config import FeatureConfig


class MyExtractor(BaseFeatureExtractor):

    MODEL_TYPE = "my_model"

    def __init__(self, config: FeatureConfig) -> None:
        super().__init__(config)
        self._model = None

    def load(self) -> None:
        # Load model weights here.
        # Raise FileNotFoundError if checkpoint is missing.
        # Raise NotImplementedError if the backing package is not installed.
        # Do NOT raise anything else — other exceptions indicate bugs.
        import my_model_package          # ImportError if not installed
        self._model = my_model_package.load(self.config.checkpoint_path)

    def extract(self, sample: FramePairSample) -> FeatureVector:
        if self._model is None:
            raise RuntimeError("MyExtractor.extract() called before load()")
        features = self._model.forward(sample.rgb_t, sample.rgb_t1)  # np array
        return FeatureVector(
            features=features.astype("float32"),
            embed_mode=self.config.embed_mode,
            seq_mode=self.config.seq_mode,
            sample_id=sample.sample_id,
            dataset_name=sample.dataset_name,
            model_type=self.MODEL_TYPE,
        )

    @property
    def feature_dim(self) -> int:
        return 512  # replace with actual dim

    @property
    def model_type(self) -> str:
        return self.MODEL_TYPE

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
```

### 2. Register in the pipeline factory

In `src/lapa_geom/pipeline/run_pipeline.py`:

```python
def _default_rgb_extractor_factory(config: FeatureConfig) -> BaseFeatureExtractor:
    match config.model_type:
        case "lapa_rgb":
            from lapa_geom.features.lapa_rgb_extractor import LapaRgbExtractor
            return LapaRgbExtractor(config)
        case "my_model":                # ← add this
            from lapa_geom.features.my_extractor import MyExtractor
            return MyExtractor(config)
        case _:
            raise ValueError(f"Unknown model type: {config.model_type!r}")
```

### 3. Update the cache key (if needed)

The features cache key already includes `model_type`.  If your extractor
introduces new config fields that should invalidate the cache when changed,
update `make_features_cache_key()` in `src/lapa_geom/pipeline/cache.py`.

### 4. Write tests

At minimum, test:
- Construction with a valid `FeatureConfig`.
- `load()` raises `FileNotFoundError` (no checkpoint) or `NotImplementedError`
  (package missing) — not a crash.
- `extract()` raises `RuntimeError` when called before `load()`.
- `extract()` returns a `FeatureVector` with correct shape and metadata when
  the model is loaded.

---

## Adding a new analysis method

### 1. Write the analyser

Create `src/lapa_geom/analysis/my_analysis.py`:

```python
from __future__ import annotations
import numpy as np
from lapa_geom.analysis.schemas import MyAnalysisResult   # see step 2


class MyAnalyzer:

    def compute(
        self,
        X: np.ndarray,       # (n_samples, feature_dim)
        y: np.ndarray,       # (n_samples,)
        *,
        target_name: str = "",
        model_type: str = "",
        **kwargs,
    ) -> MyAnalysisResult:
        ...
        return MyAnalysisResult(
            my_score=float(result),
            target_name=target_name,
            model_type=model_type,
        )
```

### 2. Add a result schema

In `src/lapa_geom/analysis/schemas.py`:

```python
class MyAnalysisResult(BaseModel):
    my_score: float
    target_name: str = ""
    model_type: str = ""
```

Also add `my_analysis: Optional[MyAnalysisResult] = None` to `AnalysisResults`.

### 3. Register in `AnalysisRunner`

In `src/lapa_geom/analysis/runner.py`, add a branch to `AnalysisRunner.run()`:

```python
if "my_analysis" in analyses:
    from lapa_geom.analysis.my_analysis import MyAnalyzer
    result = MyAnalyzer().compute(X, y, target_name=target, model_type=cfg.model_type)
    analysis_results.my_analysis = result
```

### 4. Add a CLI key

If you want the new analysis accessible via `--analyses my_analysis`, verify
that the string `"my_analysis"` is passed through from the CLI flags and
matches the key you registered in `AnalysisRunner`.  No other CLI changes are
needed.

### 5. Write tests

Add tests in `tests/test_my_analysis.py`.  Use synthetic `np.ndarray` data —
no dataset loading needed.

---

## Code style

- `from __future__ import annotations` at the top of every new file.
- Pydantic v2 for all data schemas (`BaseModel`, `field_validator`, `model_validator`).
- No implicit `None` returns from functions that are supposed to return a value.
- Raise `NotImplementedError` (not `RuntimeError`) for unimplemented model
  forward passes.  Raise `RuntimeError` for "called in wrong order" bugs.
- Tests use `pytest`.  No pytest plugins beyond `pytest-mock` are assumed.
- Do not add optional dependencies to `pyproject.toml` without discussion —
  `umap-learn` and `scikit-learn` are already listed in the dev extras.

---

## Running a subset of tests

```bash
# All tests
PYTHONPATH=src python3 -m pytest tests/ -v

# One file
PYTHONPATH=src python3 -m pytest tests/test_datasets.py -v

# One test by name
PYTHONPATH=src python3 -m pytest tests/ -k "test_calvin_adapter" -v
```

---

## Pull request checklist

- [ ] `PYTHONPATH=src python3 -m pytest tests/ -v` passes (617+ tests green)
- [ ] New extension registered in the appropriate factory function
- [ ] New schema fields added to `AnalysisResults` or `RunManifest` if applicable
- [ ] Cache key updated if new config fields affect correctness of cached results
- [ ] Tests written for the new component (minimum: construction, failure modes, happy path)
- [ ] No new hard dependencies added without updating `pyproject.toml`
