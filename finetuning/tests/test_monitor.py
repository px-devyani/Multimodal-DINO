import numpy as np
import pytest
import torch
from geobench.dataset import Band, Sample, sentinel2_13_bands

from benchmarking.data import IMAGENET_MEAN, IMAGENET_STD
from benchmarking.data_s2 import GeoBenchS2
from benchmarking.tests.test_data import FakeGeobenchDataset
import finetuning.monitor as monitor_module
from finetuning.monitor import Monitor, collect_features, effective_rank, erank_metrics, knn_accuracy, load_tiles, resize

STATS = (np.full(9, 1000.0), np.full(9, 500.0))


def test_effective_rank_is_the_dimension_when_all_directions_are_equally_used():
    z = torch.cat([torch.eye(16), -torch.eye(16)])  # mean 0, the same spread along every axis
    assert effective_rank(z) == pytest.approx(16.0, rel=1e-6)


def test_effective_rank_is_one_when_all_features_lie_on_a_line():
    z = torch.randn(200, 1) * torch.randn(1, 32)
    assert effective_rank(z) == pytest.approx(1.0, abs=1e-3)


def test_effective_rank_ignores_scale_and_a_shared_offset():
    z = torch.randn(300, 8, dtype=torch.float64)
    assert effective_rank(5 * z + 3) == pytest.approx(effective_rank(z), rel=1e-6)


def test_effective_rank_counts_a_weak_direction_only_partly():
    z = torch.cat([torch.eye(2), -torch.eye(2)]) * torch.tensor([1.0, 0.1])
    assert 1.0 < effective_rank(z) < 2.0


def test_effective_rank_of_identical_features_is_zero_not_rounding_noise():
    z = torch.randn(1, 64).repeat(500, 1) + 1e-9 * torch.randn(500, 64)
    assert effective_rank(z) == 0.0


def test_erank_percentage_is_100_when_all_directions_are_equally_used():
    z = torch.cat([torch.eye(16), -torch.eye(16)])
    assert erank_metrics("erank_x", z) == pytest.approx({"erank_x": 16.0, "erank_x_pct": 100.0}, rel=1e-6)


def test_erank_percentage_with_fewer_features_than_dimensions_is_of_n_minus_1():
    z = torch.eye(5, 64)  # 5 equidistant points: after centring they span 4 directions equally
    assert erank_metrics("e", z) == pytest.approx({"e": 4.0, "e_pct": 100.0}, rel=1e-4)


def test_knn_accuracy_on_separable_and_on_wrong_labels():
    x = torch.cat([torch.eye(2)[[0]].repeat(10, 1), torch.eye(2)[[1]].repeat(10, 1)])
    y = torch.tensor([0] * 10 + [1] * 10)
    assert knn_accuracy(x, y, x, y, k=5) == 1.0
    assert knn_accuracy(x, y, x, 1 - y, k=5) == 0.0


class FakeModel(torch.nn.Module):
    """CLS = the mean of each channel; patch token j of an image = j in every dimension."""

    def forward_features(self, x):
        patches = torch.arange(10.0)[None, :, None].expand(x.shape[0], 10, x.shape[1])
        return {"x_norm_clstoken": x.mean(dim=(2, 3)), "x_norm_patchtokens": patches}


def test_collect_features_keeps_order_and_draws_the_same_patches_each_time():
    x = torch.arange(5.0)[:, None, None, None].expand(5, 3, 4, 4)
    cls, patches = collect_features(FakeModel(), x, "cpu", batch_size=2, patches_per_tile=4)

    assert cls[:, 0].tolist() == [0, 1, 2, 3, 4]
    assert patches.shape == (5 * 4, 3)
    drawn = patches[:, 0].reshape(5, 4)
    assert all(len(set(row.tolist())) == 4 for row in drawn)  # no patch twice in one tile
    again = collect_features(FakeModel(), x, "cpu", batch_size=2, patches_per_tile=4)[1]
    assert torch.equal(patches, again)


def test_collect_features_uses_all_patches_of_a_small_tile_and_none_when_not_asked():
    x = torch.zeros(3, 3, 4, 4)
    assert collect_features(FakeModel(), x, "cpu", batch_size=2, patches_per_tile=16)[1].shape == (30, 3)
    assert collect_features(FakeModel(), x, "cpu", batch_size=2)[1] is None


def so2sat_sample(label):
    rng = np.random.default_rng(label)
    info = sentinel2_13_bands[0]
    data = (rng.random((18, 32, 32)) * (label + 1) / 3).astype(np.float32)  # brighter for a higher label
    bands = [Band(data=d, band_info=info, spatial_resolution=10) for d in data]
    return Sample(bands=bands, label=label, sample_name=f"s{label}")


def test_tiles_resized_later_equal_the_benchmarks_own_input():
    raw = FakeGeobenchDataset([so2sat_sample(0), so2sat_sample(1)])
    x, y = load_tiles(raw, "m-so2sat", *STATS, workers=0)
    assert x.shape == (2, 12, 32, 32) and y.tolist() == [0, 1]  # kept in memory at the stored size

    benchmark = GeoBenchS2(raw, "m-so2sat", *STATS, size=224)
    expected = torch.stack([benchmark[0][0], benchmark[1][0]])
    assert torch.allclose(resize(x, 224), expected, atol=1e-5)


def test_monitor_normalises_the_holdout_and_knn_tiles_as_in_training(monkeypatch):
    raw, holdout_norms = FakeGeobenchDataset([so2sat_sample(0), so2sat_sample(1)]), []

    class FakeTask:
        def get_dataset(self, split):
            return raw

    def fake_holdout(root, split, norm):
        holdout_norms.append(norm)
        return torch.rand(6, 12, 32, 32)

    monkeypatch.setattr(monitor_module, "MMEarthS2", fake_holdout)
    monkeypatch.setattr(monitor_module, "extra_band_stats", lambda root: STATS)
    monkeypatch.setattr(monitor_module, "find_knn_task", lambda name, folder: FakeTask())
    web = Monitor("root", "cpu", knn_dir="x", k=1, norm="imagenet")
    default = Monitor("root", "cpu", knn_dir="x", k=1)

    assert holdout_norms == ["imagenet", "sat"]
    expected = GeoBenchS2(raw, "m-so2sat", *STATS, size=32, rgb_mean=IMAGENET_MEAN, rgb_std=IMAGENET_STD)
    for x, _ in web.knn:  # train and valid
        assert torch.equal(x, torch.stack([expected[0][0], expected[1][0]]))
    assert torch.equal(default.knn[0][0], load_tiles(raw, "m-so2sat", *STATS, workers=0)[0])
    assert not torch.equal(default.knn[0][0], web.knn[0][0])


def test_monitor_takes_neighbours_from_train_and_scores_valid(monkeypatch):
    splits = {"train": (0, 1, 2), "valid": (2, 0, 1, 1)}

    class FakeTask:
        def get_dataset(self, split):
            return FakeGeobenchDataset([so2sat_sample(label) for label in splits[split]])  # no "test"

    monkeypatch.setattr(monitor_module, "MMEarthS2", lambda root, split, norm: torch.rand(6, 12, 32, 32))
    monkeypatch.setattr(monitor_module, "extra_band_stats", lambda root: STATS)
    monkeypatch.setattr(monitor_module, "find_knn_task", lambda name, folder: FakeTask())
    monitor = Monitor("root", "cpu", knn_dir="x", k=1)

    assert [len(x) for x, _ in monitor.knn] == [3, 4]
    result = monitor.measure(FakeModel())
    assert result["knn_val_acc"] == 1.0  # every valid tile has its twin in train
    eranks = {"erank_cls", "erank_patch", "erank_cls_knn"}
    assert set(result) == eranks | {f"{name}_pct" for name in eranks} | {"knn_val_acc"}
