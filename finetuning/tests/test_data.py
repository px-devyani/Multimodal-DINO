import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from benchmarking.data import IMAGENET_MEAN, IMAGENET_STD, SAT_MEAN, SAT_STD
from finetuning.data import (
    EXTRA_BANDS,
    RGB_BANDS,
    S2_BANDS,
    MMEarthS2,
    holdout_mask,
    load_or_find_saturated_rows,
    rgb_to_unit,
    saturated_fraction,
    select_rows,
)

ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = ROOT / "data" / "mmearth" / "data_100k_v001"

N, SIZE = 6, 16
L2A_ROWS, L1C_ROWS = [0, 2, 3, 5], [1, 4]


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

    # All tiles are in one 10-degree cell, so the default 5% hold-out takes no cell here.
    tile_info = {
        f"t{row}": {"S2_type": "l2a" if row in L2A_ROWS else "l1c", "lat": 12.5, "lon": 77.5} for row in range(N)
    }
    band_stats = {
        "sentinel2_l2a": {"mean": [10.0 * b for b in range(13)], "std": [2.0] * 13},
        "sentinel2_l1c": {"mean": [20.0 * b for b in range(13)], "std": [4.0] * 13},
    }
    splits = {"train": [5, 0, 1, 2, 3], "val": [4], "test": []}
    (tmp_path / "data_fake_tile_info.json").write_text(json.dumps(tile_info))
    (tmp_path / "data_fake_band_stats.json").write_text(json.dumps(band_stats))
    (tmp_path / "data_fake_splits.json").write_text(json.dumps(splits))
    return tmp_path


def test_extra_band_stats_are_in_extra_band_order(fake_dir):
    from finetuning.data import extra_band_stats

    # The fake statistics have mean 10 x (storage index) for L2A and 20 x for L1C.
    # EXTRA_BANDS B1 B5 B6 B7 B8A B8 B9 B11 B12 are stored at 0 4 5 6 7 8 9 11 12.
    mean, std = extra_band_stats(fake_dir)
    assert mean.tolist() == [0, 40, 50, 60, 70, 80, 90, 110, 120] and std.tolist() == [2.0] * 9
    assert mean.dtype == np.float32

    mean, std = extra_band_stats(fake_dir, s2_type="l1c")
    assert mean.tolist() == [0, 80, 100, 120, 140, 160, 180, 220, 240] and std.tolist() == [4.0] * 9


def test_band_lists():
    assert RGB_BANDS == ("B4", "B3", "B2")
    assert EXTRA_BANDS == ("B1", "B5", "B6", "B7", "B8A", "B8", "B9", "B11", "B12")
    assert S2_BANDS.index("B8A") < S2_BANDS.index("B8") and len(S2_BANDS) == 13


def test_train_split_keeps_only_l2a_rows_in_split_order(fake_dir):
    ds = MMEarthS2(fake_dir, split="train")
    assert ds.rows == [5, 0, 2, 3]  # row 1 is L1C
    assert len(ds) == 4


def test_s2_type_l1c_and_val_split(fake_dir):
    assert MMEarthS2(fake_dir, split="train", s2_type="l1c").rows == [1]
    assert MMEarthS2(fake_dir, split="val", s2_type="l1c").rows == [4]
    assert len(MMEarthS2(fake_dir, split="val")) == 0


def test_sample_is_rgb_then_extra_bands(fake_dir):
    ds = MMEarthS2(fake_dir, split="train")
    x = ds[2]  # row 2
    assert x.shape == (12, SIZE, SIZE) and x.dtype == torch.float32

    # RGB = B4, B3, B2: reflectance / 10,000 x 3.5, then SAT mean/std.
    for c, band in enumerate(RGB_BANDS):
        unit = raw_value(2, S2_BANDS.index(band)) / 10_000 * 3.5
        expected = (unit - SAT_MEAN[c]) / SAT_STD[c]
        assert torch.allclose(x[c], torch.full((SIZE, SIZE), expected), atol=1e-5)

    # Extra bands: z-score with the L2A band stats (mean 10*b, std 2).
    for c, band in enumerate(EXTRA_BANDS, start=3):
        b = S2_BANDS.index(band)
        expected = (raw_value(2, b) - 10.0 * b) / 2.0
        assert torch.allclose(x[c], torch.full((SIZE, SIZE), expected), atol=1e-4)


def test_imagenet_norm_changes_only_the_rgb_bands(fake_dir):
    x = MMEarthS2(fake_dir, split="train", norm="imagenet")[2]  # row 2
    for c, band in enumerate(RGB_BANDS):
        unit = raw_value(2, S2_BANDS.index(band)) / 10_000 * 3.5
        expected = (unit - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
        assert torch.allclose(x[c], torch.full((SIZE, SIZE), expected), atol=1e-5)

    default = MMEarthS2(fake_dir, split="train")[2]
    assert torch.equal(x[3:], default[3:]) and not torch.equal(x[:3], default[:3])
    assert torch.equal(MMEarthS2(fake_dir, split="train", norm="sat")[2], default)


def test_l1c_samples_use_l1c_stats(fake_dir):
    x = MMEarthS2(fake_dir, split="train", s2_type="l1c")[0]  # row 1
    b = S2_BANDS.index("B12")
    assert torch.allclose(x[-1], torch.full((SIZE, SIZE), (raw_value(1, b) - 20.0 * b) / 4.0), atol=1e-4)


def test_rgb_to_unit_is_a_fixed_scale_with_clipping():
    raw = np.array([0, 1000, 2000, 5000, 20000], dtype=np.float32)
    assert np.allclose(rgb_to_unit(raw), [0.0, 0.35, 0.7, 1.0, 1.0])  # reflectance / 10,000 x 3.5, clipped to 1


def test_no_data_pixels_are_zero_in_extra_bands(fake_dir):
    ds = MMEarthS2(fake_dir, split="train")
    x = ds[1]  # row 0, which has a no-data pixel at (0, 0)
    assert torch.all(x[3:, 0, 0] == 0)
    assert torch.all(x[3:, 1, 1] != 0)


def test_works_with_dataloader_workers(fake_dir):
    ds = MMEarthS2(fake_dir, split="train")
    batches = list(DataLoader(ds, batch_size=2, num_workers=2))
    assert [b.shape for b in batches] == [(2, 12, SIZE, SIZE)] * 2
    assert torch.equal(batches[0][0], ds[0])


@pytest.mark.skipif(not (REAL_DIR / "data_100k_v001.h5").is_file(), reason="MMEarth100k is not downloaded")
def test_real_mmearth_sample():
    ds = MMEarthS2(REAL_DIR, split="train")
    raw = ds.raw_s2(0)
    print(f"\nL2A train samples: {len(ds)}; raw shape {raw.shape}, dtype {raw.dtype}, min {raw.min()}, max {raw.max()}")
    x = ds[0]
    assert x.shape == (12, 128, 128) and torch.isfinite(x).all()
    assert len(ds) > 20_000
    assert not list(REAL_DIR.glob("rgb_percentiles*"))  # reading samples must not write into the data folder


# --- Hold-out validation set: whole 10-degree lat/lon cells ---


def test_holdout_mask_takes_whole_cells():
    # 40 cells (8 x 5), 5 points in each.
    lats = np.repeat(np.arange(8) * 10 + 5.0, 25)
    lons = np.tile(np.repeat(np.arange(5) * 10 - 20 + 5.0, 5), 8)
    mask = holdout_mask(lats, lons, fraction=0.25, seed=0)

    cells = {(lat // 10, lon // 10) for lat, lon in zip(lats, lons)}
    held = {(lat // 10, lon // 10) for lat, lon, m in zip(lats, lons, mask) if m}
    kept = {(lat // 10, lon // 10) for lat, lon, m in zip(lats, lons, mask) if not m}
    assert len(cells) == 40 and len(held) == 10  # 25% of the cells
    assert held.isdisjoint(kept)  # a cell is never split between train and hold-out
    assert mask.sum() == 50


def test_holdout_mask_is_deterministic_and_seeded():
    rng = np.random.default_rng(1)
    lats, lons = rng.uniform(-60, 70, 500), rng.uniform(-180, 180, 500)
    a = holdout_mask(lats, lons, fraction=0.2, seed=0)
    assert np.array_equal(a, holdout_mask(lats, lons, fraction=0.2, seed=0))
    assert not np.array_equal(a, holdout_mask(lats, lons, fraction=0.2, seed=1))
    assert not holdout_mask(lats, lons, fraction=0.0, seed=0).any()


def test_holdout_mask_handles_negative_coordinates():
    # -5 and +5 degrees are in different cells (floor, not truncation).
    mask = holdout_mask(np.array([-5.0, 5.0]), np.array([-5.0, 5.0]), fraction=0.5, seed=0)
    assert mask.sum() == 1


@pytest.fixture
def region_dir(tmp_path):
    """60 L2A tiles in 20 cells (3 per cell), so the default 5% hold-out is exactly one cell."""
    n = 60
    with h5py.File(tmp_path / "data_fake.h5", "w") as f:
        f.create_dataset("sentinel2", data=np.ones((n, 13, 2, 2), dtype=np.uint16))
        f.create_dataset("metadata", data=np.array([[f"t{row}".encode()] for row in range(n)]))
    tile_info = {
        f"t{row}": {"S2_type": "l2a", "lat": -40.0 + 10 * (row % 20 // 5) + 1, "lon": -100.0 + 10 * (row % 5) + 1}
        for row in range(n)
    }
    stats = {"sentinel2_l2a": {"mean": [0.0] * 13, "std": [1.0] * 13}}
    (tmp_path / "data_fake_tile_info.json").write_text(json.dumps(tile_info))
    (tmp_path / "data_fake_band_stats.json").write_text(json.dumps(stats))
    (tmp_path / "data_fake_splits.json").write_text(json.dumps({"train": list(range(n)), "val": [], "test": []}))
    return tmp_path


def test_train_and_holdout_are_disjoint_and_cover_everything(region_dir):
    train = select_rows(region_dir, "train", "l2a")
    holdout = select_rows(region_dir, "holdout", "l2a")

    assert len(holdout) == 3 and len(train) == 57  # one cell of 3 tiles
    assert set(train).isdisjoint(holdout)
    assert sorted(train + holdout) == list(range(60))
    assert len({row % 20 for row in holdout}) == 1  # all hold-out tiles are in the same cell
    assert holdout == select_rows(region_dir, "holdout", "l2a")  # same on every call


def test_dataset_holdout_split(region_dir):
    assert len(MMEarthS2(region_dir, split="holdout")) == 3
    assert len(MMEarthS2(region_dir, split="train")) == 57


# --- Saturated tiles: snow, ice or cloud that the fixed RGB scale turns almost entirely white ---


def test_saturated_fraction_needs_all_three_bands_at_the_limit():
    rgb = np.full((3, 4, 4), 500, dtype=np.uint16)
    assert saturated_fraction(rgb) == 0.0
    rgb[:, :2] = 9000  # top half white in R, G and B
    assert saturated_fraction(rgb) == 0.5
    rgb[0] = 9000  # red bright everywhere, but green and blue are not
    assert saturated_fraction(rgb) == 0.5


@pytest.fixture
def snowy_dir(tmp_path):
    """Four L2A tiles in one cell: fully white, 95% white, 50% white, and ordinary land."""
    s2 = np.full((4, 13, 10, 10), 800, dtype=np.uint16)
    s2[0] = 9000
    s2[1].reshape(13, -1)[:, :95] = 9000
    s2[2].reshape(13, -1)[:, :50] = 9000
    with h5py.File(tmp_path / "data_fake.h5", "w") as f:
        f.create_dataset("sentinel2", data=s2)
        f.create_dataset("metadata", data=np.array([[f"t{row}".encode()] for row in range(4)]))
    tile_info = {f"t{row}": {"S2_type": "l2a", "lat": 1.0, "lon": 1.0} for row in range(4)}
    stats = {"sentinel2_l2a": {"mean": [0.0] * 13, "std": [1.0] * 13}}
    (tmp_path / "data_fake_tile_info.json").write_text(json.dumps(tile_info))
    (tmp_path / "data_fake_band_stats.json").write_text(json.dumps(stats))
    (tmp_path / "data_fake_splits.json").write_text(json.dumps({"train": [3, 2, 1, 0], "val": [], "test": []}))
    return tmp_path


def test_dataset_drops_tiles_that_are_over_90_percent_saturated(snowy_dir):
    assert MMEarthS2(snowy_dir, split="train").rows == [3, 2]
    assert MMEarthS2(snowy_dir, split="train", drop_saturated=False).rows == [3, 2, 1, 0]


def test_saturated_rows_are_found_once_and_cached(snowy_dir):
    assert load_or_find_saturated_rows(snowy_dir, "l2a") == [0, 1]

    cache = snowy_dir / "saturated_rows_l2a.json"
    saved = json.loads(cache.read_text())
    assert saved["rows"] == [0, 1] and saved["threshold"] == 0.9 and saved["scanned"] == 4

    saved["rows"] = [3]
    cache.write_text(json.dumps(saved))
    assert load_or_find_saturated_rows(snowy_dir, "l2a") == [3]  # read from the cache, not rescanned

    saved["threshold"] = 0.5  # a cache made with other settings is not trusted
    cache.write_text(json.dumps(saved))
    assert load_or_find_saturated_rows(snowy_dir, "l2a") == [0, 1]
