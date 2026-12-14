import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from benchmarking.data import SAT_MEAN, SAT_STD
from finetuning.data import EXTRA_BANDS, RGB_BANDS, S2_BANDS, MMEarthS2, load_or_compute_rgb_stats

ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = ROOT / "data" / "mmearth" / "data_100k_v001"

N, SIZE = 6, 16
L2A_ROWS, L1C_ROWS = [0, 2, 3, 5], [1, 4]
LO, HI = np.zeros(3, dtype=np.float32), np.full(3, 1000, dtype=np.float32)


def raw_value(row: int, band: int) -> int:
    """Each band of each fake sample is one constant, so a wrong band order shows up as a wrong value."""
    return 100 * (band + 1) + row


@pytest.fixture
def fake_dir(tmp_path):
    """A tiny dataset folder laid out like MMEarth: one h5 file and the three JSON files."""
    s2 = np.zeros((N, 13, SIZE, SIZE), dtype=np.uint16)
    for row in range(N):
        for band in range(13):
            s2[row, band] = raw_value(row, band)
    s2[0, :, 0, 0] = 0  # one no-data pixel in row 0
    with h5py.File(tmp_path / "data_fake.h5", "w") as f:
        f.create_dataset("sentinel2", data=s2)
        f.create_dataset("metadata", data=np.array([[f"t{row}".encode()] for row in range(N)]))

    tile_info = {f"t{row}": {"S2_type": "l2a" if row in L2A_ROWS else "l1c"} for row in range(N)}
    band_stats = {
        "sentinel2_l2a": {"mean": [10.0 * b for b in range(13)], "std": [2.0] * 13},
        "sentinel2_l1c": {"mean": [20.0 * b for b in range(13)], "std": [4.0] * 13},
    }
    splits = {"train": [5, 0, 1, 2, 3], "val": [4], "test": []}
    (tmp_path / "data_fake_tile_info.json").write_text(json.dumps(tile_info))
    (tmp_path / "data_fake_band_stats.json").write_text(json.dumps(band_stats))
    (tmp_path / "data_fake_splits.json").write_text(json.dumps(splits))
    return tmp_path


def test_band_lists():
    assert RGB_BANDS == ("B4", "B3", "B2")
    assert EXTRA_BANDS == ("B1", "B5", "B6", "B7", "B8A", "B8", "B9", "B11", "B12")
    assert S2_BANDS.index("B8A") < S2_BANDS.index("B8") and len(S2_BANDS) == 13


def test_train_split_keeps_only_l2a_rows_in_split_order(fake_dir):
    ds = MMEarthS2(fake_dir, LO, HI, split="train")
    assert ds.rows == [5, 0, 2, 3]  # row 1 is L1C
    assert len(ds) == 4


def test_s2_type_l1c_and_val_split(fake_dir):
    assert MMEarthS2(fake_dir, LO, HI, split="train", s2_type="l1c").rows == [1]
    assert MMEarthS2(fake_dir, LO, HI, split="val", s2_type="l1c").rows == [4]
    assert len(MMEarthS2(fake_dir, LO, HI, split="val")) == 0


def test_sample_is_rgb_then_extra_bands(fake_dir):
    ds = MMEarthS2(fake_dir, LO, HI, split="train")
    x = ds[2]  # row 2
    assert x.shape == (12, SIZE, SIZE) and x.dtype == torch.float32

    # RGB = B4, B3, B2: percentile stretch with lo=0, hi=1000, then SAT mean/std.
    for c, band in enumerate(RGB_BANDS):
        unit = raw_value(2, S2_BANDS.index(band)) / 1000
        expected = (unit - SAT_MEAN[c]) / SAT_STD[c]
        assert torch.allclose(x[c], torch.full((SIZE, SIZE), expected), atol=1e-5)

    # Extra bands: z-score with the L2A band stats (mean 10*b, std 2).
    for c, band in enumerate(EXTRA_BANDS, start=3):
        b = S2_BANDS.index(band)
        expected = (raw_value(2, b) - 10.0 * b) / 2.0
        assert torch.allclose(x[c], torch.full((SIZE, SIZE), expected), atol=1e-4)


def test_l1c_samples_use_l1c_stats(fake_dir):
    x = MMEarthS2(fake_dir, LO, HI, split="train", s2_type="l1c")[0]  # row 1
    b = S2_BANDS.index("B12")
    assert torch.allclose(x[-1], torch.full((SIZE, SIZE), (raw_value(1, b) - 20.0 * b) / 4.0), atol=1e-4)


def test_rgb_matches_benchmark_preprocessing(fake_dir):
    from benchmarking.data import scale_to_unit

    ds = MMEarthS2(fake_dir, LO, HI, split="train")
    raw_rgb = ds.raw_s2(2)[[S2_BANDS.index(b) for b in RGB_BANDS]]
    unit = torch.from_numpy(scale_to_unit(raw_rgb, LO, HI))
    expected = (unit - torch.tensor(SAT_MEAN).view(3, 1, 1)) / torch.tensor(SAT_STD).view(3, 1, 1)
    assert torch.allclose(ds[2][:3], expected, atol=1e-6)


def test_no_data_pixels_are_zero_in_extra_bands(fake_dir):
    ds = MMEarthS2(fake_dir, LO, HI, split="train")
    x = ds[1]  # row 0, which has a no-data pixel at (0, 0)
    assert torch.all(x[3:, 0, 0] == 0)
    assert torch.all(x[3:, 1, 1] != 0)


def test_works_with_dataloader_workers(fake_dir):
    ds = MMEarthS2(fake_dir, LO, HI, split="train")
    batches = list(DataLoader(ds, batch_size=2, num_workers=2))
    assert [b.shape for b in batches] == [(2, 12, SIZE, SIZE)] * 2
    assert torch.equal(batches[0][0], ds[0])


def test_rgb_stats_are_computed_once_and_cached(fake_dir):
    lo, hi = load_or_compute_rgb_stats(fake_dir, max_samples=3)
    assert lo.shape == hi.shape == (3,) and np.all(hi > lo)
    # Raw R (B4) values are 400 + row, B (B2) values are 200 + row.
    assert 400 <= lo[0] <= hi[0] <= 406 and 200 <= lo[2] <= hi[2] <= 206

    cache = fake_dir / "rgb_percentiles_l2a.json"
    assert cache.is_file()
    cache.write_text(json.dumps({"lo": [1, 2, 3], "hi": [4, 5, 6]}))
    lo2, hi2 = load_or_compute_rgb_stats(fake_dir, max_samples=3)
    assert lo2.tolist() == [1, 2, 3] and hi2.tolist() == [4, 5, 6]  # read from the cache, not recomputed


@pytest.mark.skipif(not (REAL_DIR / "data_100k_v001.h5").is_file(), reason="MMEarth100k is not downloaded")
def test_real_mmearth_sample(tmp_path):
    lo, hi = load_or_compute_rgb_stats(REAL_DIR, max_samples=200)
    ds = MMEarthS2(REAL_DIR, lo, hi, split="train")
    raw = ds.raw_s2(0)
    print(f"\nL2A train samples: {len(ds)}; raw shape {raw.shape}, dtype {raw.dtype}, "
          f"min {raw.min()}, max {raw.max()}; RGB lo {lo}, hi {hi}")
    x = ds[0]
    assert x.shape == (12, 128, 128) and torch.isfinite(x).all()
    assert len(ds) > 20_000
