import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from benchmarking.features import cached_extract, extract_split, load_features, load_or_compute_stats

ROOT = Path(__file__).resolve().parents[2]


class TinyImages(Dataset):
    """5 random 3x32x32 images with labels 0..4, as GeoBenchRGB would return them."""

    def __init__(self, n=5):
        g = torch.Generator().manual_seed(0)
        self.x = torch.rand(n, 3, 32, 32, generator=g)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], i


def test_extract_split_shapes_and_dtypes(tiny_backbone):
    feats = extract_split(tiny_backbone, TinyImages(), batch_size=2, device="cpu")
    assert feats["cls"].shape == (5, 384) and feats["cls"].dtype == np.float32
    assert feats["patch_mean"].shape == (5, 384) and feats["patch_mean"].dtype == np.float32
    np.testing.assert_array_equal(feats["labels"], np.arange(5))
    assert feats["labels"].dtype == np.int64


def test_extract_split_is_deterministic_and_batch_size_independent(tiny_backbone):
    a = extract_split(tiny_backbone, TinyImages(), batch_size=2, device="cpu")
    b = extract_split(tiny_backbone, TinyImages(), batch_size=5, device="cpu")
    np.testing.assert_allclose(a["cls"], b["cls"], atol=1e-5)
    np.testing.assert_allclose(a["patch_mean"], b["patch_mean"], atol=1e-5)


def test_cached_extract_writes_npz_then_reuses_it(tiny_backbone, tmp_path):
    path = tmp_path / "m-fake" / "train.npz"
    calls = []

    def get_model():
        calls.append(1)
        return tiny_backbone

    first = cached_extract(path, get_model, TinyImages(), batch_size=2, device="cpu")
    assert path.is_file() and len(calls) == 1
    assert set(load_features(path)) == {"cls", "patch_mean", "labels"}

    second = cached_extract(path, get_model, TinyImages(), batch_size=2, device="cpu")
    assert len(calls) == 1  # model not built again
    np.testing.assert_array_equal(first["cls"], second["cls"])


def test_load_or_compute_stats_caches_json(tmp_path):
    path = tmp_path / "stats.json"
    calls = []

    def images():
        calls.append(1)
        return [np.stack([np.full((2, 2), float(v + c)) for c in range(3)]) for v in range(101)]

    lo, hi = load_or_compute_stats(path, images)
    lo2, hi2 = load_or_compute_stats(path, images)
    assert len(calls) == 1
    np.testing.assert_allclose(lo, lo2)
    np.testing.assert_allclose(hi, hi2)
    saved = json.loads(path.read_text())
    assert set(saved) >= {"lo", "hi", "low_percentile", "high_percentile"}


def test_extract_features_cli_help():
    out = subprocess.run(
        [sys.executable, "benchmarking/scripts/extract_features.py", "--help"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    for flag in ("--task", "--weights", "--device", "--batch-size", "--out"):
        assert flag in out.stdout


def test_extract_features_main_end_to_end_on_fake_task(tmp_path, monkeypatch):
    import importlib.util

    from benchmarking.tests.test_data import FakeGeobenchDataset, make_s2_sample

    spec = importlib.util.spec_from_file_location("extract_features", ROOT / "benchmarking" / "scripts" / "extract_features.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    sizes = {"train": 4, "valid": 2, "test": 3}

    class FakeTask:
        dataset_name = "m-fake"

        def get_dataset(self, split):
            return FakeGeobenchDataset(
                [make_s2_sample(label=i % 2, values=list(range(i, i + 13))) for i in range(sizes[split])]
            )

    monkeypatch.setattr(script, "find_task", lambda *a: FakeTask())
    script.main(["--task", "m-fake", "--model", "dinov3_vits16", "--device", "cpu",
                 "--size", "32", "--batch-size", "2", "--out", str(tmp_path)])

    assert (tmp_path / "m-fake" / "stats.json").is_file()
    for split, n in sizes.items():
        feats = load_features(tmp_path / "m-fake" / "dinov3_vits16-random" / f"{split}.npz")
        assert feats["cls"].shape == (n, 384)
        np.testing.assert_array_equal(feats["labels"], np.arange(n) % 2)
