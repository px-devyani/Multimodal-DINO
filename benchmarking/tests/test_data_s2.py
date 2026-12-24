import numpy as np
import pytest
import torch
from geobench.dataset import Band, Sample, sentinel2_13_bands

from benchmarking.data import IMAGENET_MEAN, IMAGENET_STD, SAT_MEAN, SAT_STD
from benchmarking.data_s2 import S2_LAYOUTS, GeoBenchS2, RGBOnly
from benchmarking.tests.test_data import FakeGeobenchDataset
from finetuning.data import EXTRA_BANDS, RGB_BANDS, rgb_to_unit

CHANNELS = RGB_BANDS + EXTRA_BANDS  # the 12 output channels, in order
NO_SCALING = (np.zeros(9), np.ones(9))  # mean 0 and std 1: the extra channels then show the stored values


def make_sample(values, label=3, size=8):
    """A sample whose stored channel k is filled with values[k]. The band names play no role."""
    info = sentinel2_13_bands[0]
    bands = [Band(data=np.full((size, size), v, dtype=np.float32), band_info=info, spatial_resolution=10) for v in values]
    return Sample(bands=bands, label=label, sample_name="s0")


def item(task, values, stats=NO_SCALING, size=8, **kwargs):
    dataset = GeoBenchS2(FakeGeobenchDataset([make_sample(values, **kwargs)]), task, *stats, size=size)
    return dataset[0]


def expected_rgb(raw_rgb):
    return (rgb_to_unit(np.asarray(raw_rgb, dtype=np.float32)) - np.asarray(SAT_MEAN)) / np.asarray(SAT_STD)


def test_channel_order_is_rgb_then_the_extra_bands():
    assert CHANNELS == ("B4", "B3", "B2", "B1", "B5", "B6", "B7", "B8A", "B8", "B9", "B11", "B12")


def test_eurosat_bands_come_from_their_real_storage_index():
    stored = [1000 + 100 * k for k in range(13)]  # channel k holds 1000 + 100 k
    x, label = item("m-eurosat", stored)

    assert x.shape == (12, 8, 8) and x.dtype == torch.float32 and label == 3
    # R, G, B are stored at 3, 2, 1.
    np.testing.assert_allclose(x[:3, 0, 0], expected_rgb([1300, 1200, 1100]), rtol=1e-5)
    # B1 B5 B6 B7 at 0 4 5 6; B8A is stored last (12); B8 at 7; B9 at 8; B11 and B12 at 10 and 11.
    assert x[3:, 0, 0].tolist() == [1000, 1400, 1500, 1600, 2200, 1700, 1800, 2000, 2100]
    assert 1900 not in x  # index 9 is B10 (cirrus) and is not used


def test_brick_kiln_has_no_b6_and_b9_and_skips_the_true_colour_channels():
    stored = [1000 + 100 * k for k in range(10)] + [255, 255, 255]
    x, _ = item("m-brick-kiln", stored)

    np.testing.assert_allclose(x[:3, 0, 0], expected_rgb([1300, 1200, 1100]), rtol=1e-5)
    # B1 B5 at 0 4; B6 missing; B7 at 5; B8A at 6; B8 at 7; B9 missing; B11 and B12 at 8 and 9.
    assert x[3:, 0, 0].tolist() == [1000, 1400, 0, 1500, 1600, 1700, 0, 1800, 1900]
    assert 255 not in x


def test_so2sat_skips_sentinel1_and_scales_reflectance_to_mmearths_unit():
    stored = [9.0] * 8 + [0.10 + 0.01 * k for k in range(10)]  # 8 Sentinel-1 channels, then B2 ... B12 in 0..1
    x, _ = item("m-so2sat", stored)

    np.testing.assert_allclose(x[:3, 0, 0], expected_rgb([1200, 1100, 1000]), rtol=1e-4)
    # B1 missing; B5 B6 B7 at 11 12 13; B8A at 15; B8 at 14; B9 missing; B11 and B12 at 16 and 17.
    np.testing.assert_allclose(x[3:, 0, 0], [0, 1300, 1400, 1500, 1700, 1600, 0, 1800, 1900], rtol=1e-4)


def test_extra_bands_are_z_scored_and_no_data_stays_zero():
    mean, std = np.arange(9) * 100.0, np.full(9, 50.0)
    stored = [1000 + 100 * k for k in range(13)]
    stored[4] = 0  # B5 has no data
    x, _ = item("m-eurosat", stored, stats=(mean, std))

    raw = np.array([1000, 0, 1500, 1600, 2200, 1700, 1800, 2000, 2100], dtype=np.float32)
    want = (raw - mean) / std
    want[1] = 0.0
    np.testing.assert_allclose(x[3:, 0, 0], want, rtol=1e-5)


def test_rgb_uses_the_fixed_finetuning_scale_and_saturates():
    stored = [0] * 13
    stored[3], stored[2], stored[1] = 10_000, 1_000, 0  # red far above the scale, green dark, blue black
    x, _ = item("m-eurosat", stored)

    unit = x[:3, 0, 0].numpy() * np.asarray(SAT_STD) + np.asarray(SAT_MEAN)
    np.testing.assert_allclose(unit, [1.0, 0.35, 0.0], atol=1e-6)


def test_images_are_resized():
    x, _ = item("m-eurosat", list(range(13)), size=32)
    assert x.shape == (12, 32, 32)


def test_unknown_tasks_and_non_integer_labels_are_rejected():
    with pytest.raises(ValueError, match="No Sentinel-2 band layout for task 'm-forestnet'"):
        GeoBenchS2(FakeGeobenchDataset([]), "m-forestnet", *NO_SCALING)
    with pytest.raises(TypeError, match="integer class label"):
        item("m-eurosat", list(range(13)), label=np.array([0, 1]))


def test_layouts_have_all_rgb_bands_and_only_known_bands():
    for task, (scale, index) in S2_LAYOUTS.items():
        assert set(RGB_BANDS) <= set(index), task
        assert set(index) <= set(CHANNELS), task
        assert len(set(index.values())) == len(index), task  # no storage channel used twice
        assert scale > 0


def test_rgb_only_gives_the_first_three_channels():
    full = GeoBenchS2(FakeGeobenchDataset([make_sample([1000 + 100 * k for k in range(13)])]), "m-eurosat", *NO_SCALING)
    x, label = RGBOnly(full)[0]

    assert len(RGBOnly(full)) == 1 and label == 3
    assert torch.equal(x, full[0][0][:3])


# ---- the real downloads: the layouts against what the channels hold ----


def real_band_means(task_name, n=30):
    geobench = pytest.importorskip("geobench")
    from geobench.config import GEO_BENCH_DIR

    if not (GEO_BENCH_DIR / "classification_v1.0" / task_name).is_dir():
        pytest.skip(f"{task_name} is not downloaded")
    task = next(t for t in geobench.task_iterator(benchmark_name="classification_v1.0") if t.dataset_name == task_name)
    raw = task.get_dataset(split="train")
    dataset = GeoBenchS2(raw, task_name, *NO_SCALING, size=16)
    picks = np.linspace(0, len(raw) - 1, n).astype(int)
    means = torch.stack([dataset[int(i)][0][3:] for i in picks]).mean(dim=(0, 2, 3))
    return dict(zip(EXTRA_BANDS, means.tolist()))


@pytest.mark.filterwarnings("ignore")
# m-bigearthnet, benv2 and treesatai are L2A, where B9 is as bright as B8A: they have their own real-data tests
# (below, and in test_data_gb2.py).
@pytest.mark.parametrize("task_name", sorted(set(S2_LAYOUTS) - {"m-bigearthnet", "benv2", "treesatai"}))
def test_real_bands_look_like_the_bands_they_are_named(task_name):
    mean = real_band_means(task_name)
    present = {band for band in EXTRA_BANDS if band in S2_LAYOUTS[task_name][1]}

    for band in EXTRA_BANDS:
        if band not in present:
            assert mean[band] == 0.0, band
        else:
            assert 300 < mean[band] < 6000, (band, mean[band])  # reflectance x 10,000, not 0..1 or 0..255
    # B8 and B8A are neighbouring near-infrared bands: always close. A wrong layout breaks this.
    assert 0.8 < mean["B8A"] / mean["B8"] < 1.25
    if "B9" in present:  # m-eurosat is L1C, where water vapour makes B9 much darker than B8A
        assert mean["B9"] < 0.6 * mean["B8A"]


# ---- m-bigearthnet: 12 bands in order, multi-label ----


def test_bigearthnet_stores_the_12_bands_in_order():
    stored = [1000 + 100 * k for k in range(12)]  # B1 ... B8, B8A, B9, B11, B12
    x, _ = item("m-bigearthnet", stored, label=np.array([0, 1, 1]))

    np.testing.assert_allclose(x[:3, 0, 0], expected_rgb([1300, 1200, 1100]), rtol=1e-5)
    # B1 B5 B6 B7 at 0 4 5 6; B8A at 8; B8 at 7; B9 at 9; B11 and B12 at 10 and 11.
    assert x[3:, 0, 0].tolist() == [1000, 1400, 1500, 1600, 1800, 1700, 1900, 2000, 2100]


def test_bigearthnet_labels_are_returned_as_a_0_1_vector():
    _, label = item("m-bigearthnet", list(range(12)), label=np.array([0, 1, 1, 0]))

    assert isinstance(label, torch.Tensor) and label.dtype == torch.int64
    assert label.tolist() == [0, 1, 1, 0]


def test_bigearthnet_rejects_a_single_class_label():
    with pytest.raises(TypeError, match="0/1 label vector"):
        item("m-bigearthnet", list(range(12)), label=3)


def test_multi_hot_labels_batch_to_one_row_per_sample_and_pass_through_rgb_only():
    samples = [make_sample(list(range(12)), label=np.array(v)) for v in ([1, 0, 0], [0, 1, 1])]
    dataset = RGBOnly(GeoBenchS2(FakeGeobenchDataset(samples), "m-bigearthnet", *NO_SCALING, size=8))

    x, y = next(iter(torch.utils.data.DataLoader(dataset, batch_size=2)))
    assert x.shape == (2, 3, 8, 8)
    assert y.tolist() == [[1, 0, 0], [0, 1, 1]]


@pytest.mark.filterwarnings("ignore")
def test_real_bigearthnet_bands_and_labels():
    mean = real_band_means("m-bigearthnet")

    for band in EXTRA_BANDS:  # all nine are stored
        assert 300 < mean[band] < 6000, (band, mean[band])  # reflectance x 10,000
    assert 0.8 < mean["B8A"] / mean["B8"] < 1.25
    assert 0.8 < mean["B9"] / mean["B8A"] < 1.25  # L2A: B9 is as bright as B8A (in L1C it is much darker)
    assert mean["B1"] < mean["B5"] < mean["B6"] < mean["B7"]  # vegetation: reflectance rises through the red edge


def test_rgb_mean_and_std_can_be_replaced_and_the_extra_bands_do_not_change():
    stored = [1000 + 100 * k for k in range(13)]
    sample = FakeGeobenchDataset([make_sample(stored)])
    default, _ = GeoBenchS2(sample, "m-eurosat", *NO_SCALING, size=8)[0]
    imagenet, _ = GeoBenchS2(sample, "m-eurosat", *NO_SCALING, size=8, rgb_mean=IMAGENET_MEAN, rgb_std=IMAGENET_STD)[0]

    raw_rgb = np.asarray([1300, 1200, 1100], dtype=np.float32)  # B4, B3, B2 at storage index 3, 2, 1
    want = (rgb_to_unit(raw_rgb) - np.asarray(IMAGENET_MEAN)) / np.asarray(IMAGENET_STD)
    np.testing.assert_allclose(imagenet[:3, 0, 0], want, rtol=1e-4)
    np.testing.assert_allclose(default[:3, 0, 0], expected_rgb(raw_rgb), rtol=1e-4)  # SAT stays the default
    assert torch.equal(imagenet[3:], default[3:])
