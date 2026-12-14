"""Checks on the real m-eurosat download; skipped when it is not present."""

import numpy as np
import pytest

geobench = pytest.importorskip("geobench")
from geobench.config import GEO_BENCH_DIR  # noqa: E402

from benchmarking.data import sample_to_rgb  # noqa: E402

TASK_DIR = GEO_BENCH_DIR / "classification_v1.0" / "m-eurosat"
pytestmark = pytest.mark.skipif(not TASK_DIR.is_dir(), reason=f"m-eurosat not downloaded at {TASK_DIR}")


@pytest.fixture(scope="module")
def task():
    tasks = geobench.task_iterator(benchmark_name="classification_v1.0")
    return next(t for t in tasks if t.dataset_name == "m-eurosat")


@pytest.mark.filterwarnings("ignore:m-eurosat in the published")
def test_split_sizes(task):
    sizes = {s: len(task.get_dataset(split=s)) for s in ("train", "valid", "test")}
    assert sizes == {"train": 2000, "valid": 1000, "test": 1000}


@pytest.mark.filterwarnings("ignore:m-eurosat in the published")
def test_ten_classes_and_rgb_sample(task):
    ds = task.get_dataset(split="train")
    labels = {int(ds[i].label) for i in range(len(ds))}
    assert labels == set(range(10))
    rgb = sample_to_rgb(ds[0])
    assert rgb.shape == (3, 64, 64)
    assert np.isfinite(rgb).all() and rgb.max() > 0
