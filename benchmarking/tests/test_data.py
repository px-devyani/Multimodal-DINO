import numpy as np
import pytest
import torch
from geobench.dataset import Band, Sample, sentinel2_13_bands

from benchmarking.data import (
    SAT_MEAN,
    SAT_STD,
    GeoBenchRGB,
    compute_percentile_stats,
    sample_to_rgb,
    scale_to_unit,
)


def make_s2_sample(label=3, size=8, values=None, name="s0"):
    """13-band Sentinel-2 sample in storage order; by default band k is filled with value k."""
    bands = []
    for k, info in enumerate(sentinel2_13_bands):
        v = k if values is None else values[k]
        data = np.full((size, size), v, dtype=np.int16)
        bands.append(Band(data=data, band_info=info, spatial_resolution=10))
    return Sample(bands=bands, label=label, sample_name=name)


class FakeGeobenchDataset:
    """Stands in for geobench's GeobenchDataset: indexable, returns Samples."""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


# --- band selection -------------------------------------------------------


def test_sample_to_rgb_picks_b04_b03_b02_in_rgb_order():
    rgb = sample_to_rgb(make_s2_sample())
    assert rgb.shape == (3, 8, 8)
    assert rgb.dtype == np.float32
    # storage index: B02 (blue)=1, B03 (green)=2, B04 (red)=3
    assert [rgb[c, 0, 0] for c in range(3)] == [3.0, 2.0, 1.0]


def test_rgb_indices_are_not_affected_by_eurosat_brick_kiln_band_bug():
    # geo-bench issues #28/#29: stored names are wrong only from index 5 on,
    # so selecting red/green/blue by name still hits storage indices 3/2/1.
    names = [b.name for b in sentinel2_13_bands]
    assert names[1:4] == ["02 - Blue", "03 - Green", "04 - Red"]


# --- scaling --------------------------------------------------------------


def test_compute_percentile_stats_per_band():
    # band c of image i is filled with value i*10 + c, for 101 images
    imgs = [np.stack([np.full((4, 4), i * 10.0 + c) for c in range(3)]) for i in range(101)]
    lo, hi = compute_percentile_stats(imgs, low=2, high=98)
    np.testing.assert_allclose(lo, [20, 21, 22])
    np.testing.assert_allclose(hi, [980, 981, 982])


def test_compute_percentile_stats_subsamples_pixels_reproducibly():
    rng = np.random.default_rng(0)
    imgs = [rng.normal(size=(3, 64, 64)).astype(np.float32) for _ in range(5)]
    a = compute_percentile_stats(imgs, max_pixels_per_image=100, seed=1)
    b = compute_percentile_stats(imgs, max_pixels_per_image=100, seed=1)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_scale_to_unit_clips_to_0_1():
    img = np.array([[[0.0, 5.0, 10.0, 20.0]]] * 3)  # (3, 1, 4)
    out = scale_to_unit(img, lo=np.array([5.0] * 3), hi=np.array([15.0] * 3))
    np.testing.assert_allclose(out[0, 0], [0.0, 0.0, 0.5, 1.0])


def test_scale_to_unit_handles_constant_band():
    img = np.ones((3, 2, 2))
    out = scale_to_unit(img, lo=np.ones(3), hi=np.ones(3))
    assert np.isfinite(out).all()


# --- dataset --------------------------------------------------------------


@pytest.fixture
def rgb_dataset():
    samples = [make_s2_sample(label=i, name=f"s{i}") for i in range(4)]
    return GeoBenchRGB(
        FakeGeobenchDataset(samples), lo=np.zeros(3), hi=np.full(3, 10.0), size=224
    )


def test_dataset_item_shape_dtype_and_label(rgb_dataset):
    assert len(rgb_dataset) == 4
    x, y = rgb_dataset[2]
    assert x.shape == (3, 224, 224)
    assert x.dtype == torch.float32
    assert y == 2 and isinstance(y, int)


def test_dataset_applies_sat_normalization():
    # an image whose scaled values equal SAT_MEAN must normalize to ~0
    lo, hi = np.zeros(3), np.ones(3) * 1000
    values = [0] * 13
    values[3], values[2], values[1] = (round(m * 1000) for m in SAT_MEAN)  # R, G, B
    ds = GeoBenchRGB(FakeGeobenchDataset([make_s2_sample(values=values)]), lo=lo, hi=hi, size=32)
    x, _ = ds[0]
    assert x.abs().max() < 1e-2 / min(SAT_STD)


def test_dataset_rejects_non_integer_label():
    sample = make_s2_sample(label=[0, 1, 0])  # multi-label (BigEarthNet) comes in Phase 6
    ds = GeoBenchRGB(FakeGeobenchDataset([sample]), lo=np.zeros(3), hi=np.ones(3), size=32)
    with pytest.raises(TypeError, match="label"):
        ds[0]
