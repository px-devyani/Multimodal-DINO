import numpy as np
import pytest
import torch

from benchmarking.data_s2 import MULTILABEL_TASKS, S2_LAYOUTS
from benchmarking.panopticon import BAND_ORDER, S2_WAVELENGTHS_NM, GeoBenchS2Bands, task_bands
from benchmarking.tests.test_data import FakeGeobenchDataset
from benchmarking.tests.test_data_s2 import make_sample
from benchmarking.tests.test_probes import load_script


def no_scaling(task):
    """Mean 0 and std 1 for every band of the task: the channels then show the stored values."""
    n = len(task_bands(task))
    return np.zeros(n), np.ones(n)


def item(task, values, stats=None, size=8, **kwargs):
    mean, std = stats or no_scaling(task)
    dataset = GeoBenchS2Bands(FakeGeobenchDataset([make_sample(values, **kwargs)]), task, mean, std, size=size)
    return dataset[0]


def test_band_order_is_rgb_then_the_other_bands():
    assert BAND_ORDER == ("B4", "B3", "B2", "B1", "B5", "B6", "B7", "B8A", "B8", "B9", "B11", "B12")


def test_every_band_has_a_wavelength_and_they_follow_the_band_numbers():
    assert set(S2_WAVELENGTHS_NM) == set(BAND_ORDER)
    by_wavelength = sorted(S2_WAVELENGTHS_NM, key=S2_WAVELENGTHS_NM.get)
    assert by_wavelength == ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
    assert 400 < S2_WAVELENGTHS_NM["B1"] < 500 and 2100 < S2_WAVELENGTHS_NM["B12"] < 2300  # nanometres


def test_a_task_gets_only_the_bands_it_has():
    twelve = BAND_ORDER
    assert task_bands("m-eurosat") == twelve
    assert task_bands("m-bigearthnet") == twelve
    assert task_bands("benv2") == twelve
    assert task_bands("m-brick-kiln") == ("B4", "B3", "B2", "B1", "B5", "B7", "B8A", "B8", "B11", "B12")
    assert task_bands("m-so2sat") == ("B4", "B3", "B2", "B5", "B6", "B7", "B8A", "B8", "B11", "B12")


@pytest.mark.parametrize("task", sorted(S2_LAYOUTS))
def test_chn_ids_are_the_wavelengths_of_the_returned_channels(task):
    dataset = GeoBenchS2Bands(FakeGeobenchDataset([]), task, *no_scaling(task))

    assert dataset.chn_ids.dtype == torch.float32
    np.testing.assert_allclose(dataset.chn_ids, [S2_WAVELENGTHS_NM[b] for b in task_bands(task)], rtol=1e-6)


def test_eurosat_bands_come_from_their_real_storage_index():
    stored = [1000 + 100 * k for k in range(13)]  # channel k holds 1000 + 100 k
    x, label = item("m-eurosat", stored)

    assert x.shape == (12, 8, 8) and x.dtype == torch.float32 and label == 3
    # R G B at 3 2 1; B1 B5 B6 B7 at 0 4 5 6; B8A is stored last (12); B8 at 7; B9 at 8; B11 and B12 at 10 and 11.
    assert x[:, 0, 0].tolist() == [1300, 1200, 1100, 1000, 1400, 1500, 1600, 2200, 1700, 1800, 2000, 2100]
    assert 1900 not in x  # index 9 is B10 (cirrus) and is not used


def test_brick_kiln_has_ten_channels_and_skips_the_true_colour_channels():
    stored = [1000 + 100 * k for k in range(10)] + [255, 255, 255]
    x, _ = item("m-brick-kiln", stored)

    # No channel for the missing B6 and B9: B7 follows B5, B11 follows B8.
    assert x[:, 0, 0].tolist() == [1300, 1200, 1100, 1000, 1400, 1500, 1600, 1700, 1800, 1900]
    assert 255 not in x


def test_so2sat_skips_sentinel1_and_is_scaled_to_reflectance_times_10000():
    stored = [9.0] * 8 + [0.10 + 0.01 * k for k in range(10)]  # 8 Sentinel-1 channels, then B2 ... B12 in 0..1
    x, _ = item("m-so2sat", stored)

    # R G B at 10 9 8; B5 B6 B7 at 11 12 13; B8A at 15; B8 at 14; B11 and B12 at 16 and 17. No B1, no B9.
    np.testing.assert_allclose(
        x[:, 0, 0], [1200, 1100, 1000, 1300, 1400, 1500, 1700, 1600, 1800, 1900], rtol=1e-4
    )


def test_every_band_is_z_scored_and_no_data_becomes_zero():
    mean, std = np.arange(12) * 100.0, np.full(12, 50.0)
    stored = [1000 + 100 * k for k in range(13)]
    stored[4] = 0  # B5 has no data
    x, _ = item("m-eurosat", stored, stats=(mean, std))

    raw = np.array([1300, 1200, 1100, 1000, 0, 1500, 1600, 2200, 1700, 1800, 2000, 2100], dtype=np.float32)
    want = (raw - mean) / std
    want[4] = 0.0
    np.testing.assert_allclose(x[:, 0, 0], want, rtol=1e-5)


def test_images_are_resized_to_224_unless_another_size_is_given():
    samples = FakeGeobenchDataset([make_sample(list(range(13)))])
    assert GeoBenchS2Bands(samples, "m-eurosat", *no_scaling("m-eurosat"))[0][0].shape == (12, 224, 224)
    assert item("m-eurosat", list(range(13)), size=32)[0].shape == (12, 32, 32)


def test_multi_label_tasks_return_a_0_1_vector():
    _, label = item("m-bigearthnet", list(range(12)), label=np.array([0, 1, 1, 0]))

    assert isinstance(label, torch.Tensor) and label.dtype == torch.int64
    assert label.tolist() == [0, 1, 1, 0]


def test_wrong_tasks_labels_and_statistics_are_rejected():
    with pytest.raises(ValueError, match="No Sentinel-2 band layout for task 'm-nz-cattle'"):
        GeoBenchS2Bands(FakeGeobenchDataset([]), "m-nz-cattle", np.zeros(12), np.ones(12))
    with pytest.raises(ValueError, match="10 bands"):  # m-brick-kiln has 10 bands, not 12
        GeoBenchS2Bands(FakeGeobenchDataset([]), "m-brick-kiln", np.zeros(12), np.ones(12))
    with pytest.raises(TypeError, match="integer class label"):
        item("m-eurosat", list(range(13)), label=np.array([0, 1]))
    with pytest.raises(TypeError, match="0/1 label vector"):
        item("m-bigearthnet", list(range(12)), label=3)


# ---- band statistics ----


def test_band_stats_are_the_mean_and_std_of_each_band_over_all_pixels_and_tiles():
    from benchmarking.panopticon import compute_band_stats

    # Two m-so2sat tiles (stored in 0..1): every band is 0.1 in the first and 0.3 in the second.
    tiles = FakeGeobenchDataset([make_sample([9.0] * 8 + [v] * 10) for v in (0.1, 0.3)])
    mean, std = compute_band_stats(tiles, "m-so2sat")

    np.testing.assert_allclose(mean, [2000.0] * 10, rtol=1e-4)  # reflectance x 10,000
    np.testing.assert_allclose(std, [1000.0] * 10, rtol=1e-4)


def test_band_stats_are_cached_as_json_with_the_band_names(tmp_path):
    import json

    from benchmarking.panopticon import load_or_compute_band_stats

    path = tmp_path / "m-brick-kiln" / "panopticon_band_stats.json"
    calls = []

    def train_split():
        calls.append(1)
        return FakeGeobenchDataset([make_sample([1000 + 100 * k + d for k in range(13)]) for d in (0, 50)])

    mean, std = load_or_compute_band_stats(path, train_split, "m-brick-kiln")
    again = load_or_compute_band_stats(path, train_split, "m-brick-kiln")

    assert len(calls) == 1  # the second call read the file
    np.testing.assert_allclose(mean[:3], [1325, 1225, 1125])  # B4 B3 B2 at storage index 3 2 1
    np.testing.assert_allclose(std, [25.0] * 10)
    np.testing.assert_allclose(again[0], mean)
    np.testing.assert_allclose(again[1], std)
    assert json.loads(path.read_text())["bands"] == list(task_bands("m-brick-kiln"))


# ---- extraction ----


class FakePanopticon(torch.nn.Module):
    """Stands in for the hub model: 4 patch tokens and a CLS token of width 6, computed from the input."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def get_intermediate_layers(self, x, n=1, return_class_token=False):
        assert n == 1 and return_class_token
        self.seen.append(x)
        level = x["imgs"].mean(dim=(1, 2, 3))  # (B,)
        patch_tokens = level[:, None, None] + torch.arange(4.0)[None, :, None] + torch.zeros(1, 1, 6)
        cls_token = x["chn_ids"].sum(dim=1, keepdim=True) + torch.zeros(1, 6)
        return ((patch_tokens, cls_token),)


def test_panopticon_extract_returns_the_cls_token_and_the_mean_patch_token():
    from benchmarking.panopticon import panopticon_extract

    model = FakePanopticon()
    images = torch.stack([torch.full((3, 28, 28), v) for v in (1.0, 5.0)])
    feats = panopticon_extract(model, images, chn_ids=torch.tensor([665.0, 560.0, 493.0]))

    assert feats["cls"].shape == (2, 6) and feats["patch_mean"].shape == (2, 6)
    np.testing.assert_allclose(feats["cls"][:, 0], [1718.0, 1718.0])
    np.testing.assert_allclose(feats["patch_mean"][:, 0], [1.0 + 1.5, 5.0 + 1.5])  # the mean of the 4 tokens
    # Every image of the batch gets the same wavelengths.
    sent = model.seen[0]
    assert sent["imgs"] is images
    assert sent["chn_ids"].tolist() == [[665.0, 560.0, 493.0]] * 2


@pytest.mark.skipif(
    __import__("os").environ.get("PANOPTICON_NETWORK_TEST") != "1",
    reason="set PANOPTICON_NETWORK_TEST=1 to download Panopticon from GitHub",
)
def test_real_panopticon_gives_768_wide_features_for_any_number_of_bands():
    from benchmarking.panopticon import load_panopticon, panopticon_extract

    model = load_panopticon()
    for bands in (BAND_ORDER, task_bands("m-so2sat")):
        chn_ids = torch.tensor([S2_WAVELENGTHS_NM[b] for b in bands])
        feats = panopticon_extract(model, torch.randn(2, len(bands), 224, 224), chn_ids)
        assert feats["cls"].shape == (2, 768) and feats["patch_mean"].shape == (2, 768)
        assert torch.isfinite(feats["cls"]).all() and torch.isfinite(feats["patch_mean"]).all()


def test_panopticon_extract_gives_the_model_its_own_copy_of_the_wavelengths():
    from benchmarking.panopticon import panopticon_extract

    class Overwrites(FakePanopticon):  # the real model floor-divides the wavelengths it is given, in place
        def get_intermediate_layers(self, x, **kwargs):
            out = super().get_intermediate_layers(x, **kwargs)
            x["chn_ids"][:] = x["chn_ids"] // 10
            return out

    chn_ids = torch.tensor([665.0, 560.0, 493.0])
    model = Overwrites()
    first = panopticon_extract(model, torch.ones(2, 3, 28, 28), chn_ids)
    second = panopticon_extract(model, torch.ones(2, 3, 28, 28), chn_ids)

    assert chn_ids.tolist() == [665.0, 560.0, 493.0]
    assert torch.equal(first["cls"], second["cls"])  # the second batch saw the same wavelengths as the first


# ---- band subsets ----


@pytest.mark.parametrize("task", sorted(S2_LAYOUTS))
def test_rgb_and_nonrgb_split_the_bands_of_a_task(task):
    assert task_bands(task, "rgb") == ("B4", "B3", "B2")
    assert task_bands(task, "rgb") + task_bands(task, "nonrgb") == task_bands(task) == task_bands(task, "all")


def test_an_unknown_band_subset_is_rejected():
    with pytest.raises(ValueError, match="swir"):
        task_bands("m-eurosat", "swir")


@pytest.mark.parametrize("task", sorted(S2_LAYOUTS))
def test_a_subset_holds_the_same_channels_as_the_all_band_item(task):
    """Pixels, statistics and wavelengths of a subset are the all-band ones, cut out."""
    n = len(task_bands(task))
    stats = (100.0 + np.arange(n), 10.0 + np.arange(n))  # another mean and std for every band
    label = np.array([0, 1]) if task in MULTILABEL_TASKS else 3
    samples = FakeGeobenchDataset([make_sample([0.1 + 0.05 * k for k in range(18)], label=label)])
    whole, rgb, nonrgb = (GeoBenchS2Bands(samples, task, *stats, size=8, bands=b) for b in ("all", "rgb", "nonrgb"))

    assert torch.equal(rgb[0][0], whole[0][0][:3]) and torch.equal(nonrgb[0][0], whole[0][0][3:])
    assert torch.equal(rgb.chn_ids, whole.chn_ids[:3]) and torch.equal(nonrgb.chn_ids, whole.chn_ids[3:])


def test_the_feature_folder_names_the_bands_and_all_keeps_its_name():
    script = load_script("extract_features")
    base = ["--task", "m-eurosat", "--panopticon"]

    assert script.panopticon_tag(script.parse_args(base)) == "panopticon_vitb14-allbands"
    assert script.panopticon_tag(script.parse_args([*base, "--panopticon-bands", "all"])) == "panopticon_vitb14-allbands"
    assert script.panopticon_tag(script.parse_args([*base, "--panopticon-bands", "rgb"])) == "panopticon_vitb14-rgb"
    assert script.panopticon_tag(
        script.parse_args([*base, "--panopticon-bands", "nonrgb", "--size", "112"])) == "panopticon_vitb14-nonrgb-size112"
    with pytest.raises(SystemExit):  # only means something for Panopticon
        script.parse_args(["--task", "m-eurosat", "--fixed-rgb", "--panopticon-bands", "rgb"])


def test_the_script_cuts_a_subset_from_the_cached_all_band_statistics(tmp_path, monkeypatch):
    script = load_script("extract_features")
    tiles = FakeGeobenchDataset([make_sample([1000 + 100 * k + d for k in range(13)]) for d in (0, 50)])
    task = type("Task", (), {"get_dataset": lambda self, split: tiles})()
    model = FakePanopticon()
    monkeypatch.setattr(script, "find_task", lambda *a: task)
    monkeypatch.setattr(script, "load_panopticon", lambda device: model)
    common = ["--task", "m-eurosat", "--panopticon", "--out", str(tmp_path), "--device", "cpu", "--size", "28"]

    script.main(common)
    stats_file = tmp_path / "m-eurosat" / "panopticon_band_stats.json"
    before = stats_file.read_text()
    all_bands = model.seen[0]
    model.seen.clear()
    script.main([*common, "--panopticon-bands", "rgb"])

    assert stats_file.read_text() == before
    assert torch.equal(model.seen[0]["imgs"], all_bands["imgs"][:, :3])
    assert torch.equal(model.seen[0]["chn_ids"], all_bands["chn_ids"][:, :3])
    assert (tmp_path / "m-eurosat" / "panopticon_vitb14-rgb-size28" / "test.npz").is_file()


# ---- sensors other than Sentinel-2 ----


def test_forestnet_gets_the_landsat_8_bands_with_their_wavelengths():
    stored = [10, 20, 30, 40, 50, 60]  # stored as red, green, blue, near infrared, SWIR 1, SWIR 2
    x, label = item("m-forestnet", stored)

    assert x[:, 0, 0].tolist() == stored and label == 3
    chn_ids = GeoBenchS2Bands(FakeGeobenchDataset([]), "m-forestnet", *no_scaling("m-forestnet")).chn_ids
    np.testing.assert_allclose(chn_ids, [654.29, 560.99, 482.63, 864.61, 1608.75, 2203.50], rtol=1e-6)


def test_forestnet_band_subsets_split_rgb_from_the_three_infrared_bands():
    samples = FakeGeobenchDataset([make_sample([10, 20, 30, 40, 50, 60])])
    stats = (np.array([0.0, 0, 0, 40, 40, 40]), np.array([1.0, 1, 1, 10, 10, 10]))
    rgb = GeoBenchS2Bands(samples, "m-forestnet", *stats, size=8, bands="rgb")
    infrared = GeoBenchS2Bands(samples, "m-forestnet", *stats, size=8, bands="nonrgb")

    assert rgb[0][0][:, 0, 0].tolist() == [10, 20, 30]
    assert infrared[0][0][:, 0, 0].tolist() == [0, 1, 2]  # with their own mean and std
    assert (rgb.chn_ids < 700).all() and (infrared.chn_ids > 800).all()


def test_a_stored_0_is_a_dark_pixel_and_not_missing_in_8_bit_images():
    x, _ = item("m-forestnet", [10, 20, 0, 40, 50, 60], stats=(np.full(6, 30.0), np.full(6, 10.0)))

    assert x[2, 0, 0] == -3  # Sentinel-2's "no data" would have become 0


def test_an_rgb_only_task_has_no_set_without_rgb():
    x, _ = item("m-pv4ger", [10, 20, 30])

    assert x[:, 0, 0].tolist() == [10, 20, 30]
    assert task_bands("m-pv4ger", "rgb") == task_bands("m-pv4ger")
    with pytest.raises(ValueError, match="m-pv4ger has no bands besides RGB"):
        task_bands("m-pv4ger", "nonrgb")


def test_the_extract_script_takes_forestnet_and_only_the_rgb_of_pv4ger():
    script = load_script("extract_features")

    for bands in ("all", "rgb", "nonrgb"):
        assert script.parse_args(["--task", "m-forestnet", "--panopticon", "--panopticon-bands", bands]).panopticon
    assert script.parse_args(["--task", "m-pv4ger", "--panopticon", "--panopticon-bands", "rgb"]).panopticon
    with pytest.raises(SystemExit):
        script.parse_args(["--task", "m-pv4ger", "--panopticon", "--panopticon-bands", "nonrgb"])
    with pytest.raises(SystemExit):
        script.parse_args(["--task", "m-nz-cattle", "--panopticon"])  # not a classification task
