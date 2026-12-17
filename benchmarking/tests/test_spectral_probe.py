import numpy as np
import pytest
import torch

from benchmarking.data import SAT_MEAN, SAT_STD
from benchmarking.spectral_probe import (
    TARGET_NAMES,
    patch_targets,
    residualise,
    rgb_stats_patch,
    rgb_stats_tile,
    ridge_r2,
    tile_targets,
    zero_extra_bands,
)
from finetuning.data import EXTRA_BANDS, RGB_GAIN, S2_REFLECTANCE_SCALE

MEAN = np.linspace(1000, 3000, 9).astype(np.float32)  # made-up band statistics
STD = np.linspace(1500, 2500, 9).astype(np.float32)


def make_input(red, extra, size=32):
    """A (1, 12, size, size) model input whose red reflectance is `red` and whose extra band k has
    reflectance extra[k], both constant over the tile, preprocessed as in finetuning.data."""
    x = torch.zeros(1, 12, size, size)
    x[0, 0] = (red * RGB_GAIN - SAT_MEAN[0]) / SAT_STD[0]
    for k, value in enumerate(extra):
        x[0, 3 + k] = float((value * S2_REFLECTANCE_SCALE - MEAN[k]) / STD[k])
    return x


def test_target_names_are_the_extra_bands_then_the_indices():
    assert TARGET_NAMES == EXTRA_BANDS + ("NDVI", "NDMI", "NBR")


def test_patch_targets_are_the_patch_means_of_the_extra_bands():
    x = torch.zeros(1, 12, 32, 32)
    x[0, 3, :16, :16] = 4.0  # B1, top-left patch
    x[0, 3, :16, 16:24] = 2.0  # B1, half of the top-right patch
    targets = patch_targets(x, MEAN, STD, patch=16)
    assert targets.shape == (1, 2, 2, len(TARGET_NAMES))
    assert targets[0, :, :, 0].tolist() == [[4.0, 1.0], [0.0, 0.0]]
    assert torch.all(targets[0, :, :, 1:9] == 0)


def test_indices_follow_their_formulas():
    extra = dict(zip(EXTRA_BANDS, [0.05, 0.10, 0.20, 0.25, 0.30, 0.40, 0.30, 0.20, 0.10]))
    x = make_input(red=0.10, extra=list(extra.values()))
    expected = {
        "NDVI": (extra["B8"] - 0.10) / (extra["B8"] + 0.10),
        "NDMI": (extra["B8A"] - extra["B11"]) / (extra["B8A"] + extra["B11"]),
        "NBR": (extra["B8A"] - extra["B12"]) / (extra["B8A"] + extra["B12"]),
    }
    tile = tile_targets(x, MEAN, STD)
    patch = patch_targets(x, MEAN, STD, patch=16)
    assert tile.shape == (1, len(TARGET_NAMES))
    for name, value in expected.items():
        k = TARGET_NAMES.index(name)
        assert tile[0, k].item() == pytest.approx(value, abs=1e-4)
        assert patch[0, 1, 1, k].item() == pytest.approx(value, abs=1e-4)


def test_tile_targets_are_the_tile_means_of_the_extra_bands():
    x = torch.zeros(2, 12, 32, 32)
    x[1, 5, :16] = 3.0  # half of the tile
    tile = tile_targets(x, MEAN, STD)
    assert tile[1, 2].item() == pytest.approx(1.5)
    assert tile[0, :9].abs().sum().item() == 0


def test_rgb_statistics_use_only_the_rgb_channels():
    x = torch.randn(2, 12, 32, 32)
    changed = x.clone()
    changed[:, 3:] += 5.0
    assert torch.equal(rgb_stats_tile(x), rgb_stats_tile(changed))
    assert torch.equal(rgb_stats_patch(x, patch=16), rgb_stats_patch(changed, patch=16))
    assert rgb_stats_tile(x).shape == (2, 6)  # mean and std of R, G, B
    assert rgb_stats_patch(x, patch=16).shape == (2, 2, 2, 3)
    assert rgb_stats_tile(x)[0, 0].item() == pytest.approx(x[0, 0].mean().item(), abs=1e-6)


def test_zero_extra_bands_leaves_rgb_and_the_original_alone():
    x = torch.randn(2, 12, 8, 8)
    before = x.clone()
    zeroed = zero_extra_bands(x)
    assert torch.equal(zeroed[:, :3], x[:, :3])
    assert torch.all(zeroed[:, 3:] == 0)
    assert torch.equal(x, before)


def test_residualise_removes_what_rgb_explains_linearly():
    rng = np.random.default_rng(0)
    rgb_train, rgb_test = rng.normal(size=(200, 3)), rng.normal(size=(50, 3))
    weights = np.array([[1.0], [-2.0], [0.5]])
    linear_train, linear_test = rgb_train @ weights + 3.0, rgb_test @ weights + 3.0
    residual, explained = residualise(rgb_train, linear_train, rgb_test, linear_test)
    assert np.abs(residual).max() < 1e-8
    assert explained[0] == pytest.approx(1.0)


def test_residualise_keeps_a_target_that_is_independent_of_rgb():
    rng = np.random.default_rng(1)
    rgb_train, rgb_test = rng.normal(size=(2000, 3)), rng.normal(size=(500, 3))
    y_train, y_test = rng.normal(size=(2000, 1)), rng.normal(size=(500, 1))
    residual, explained = residualise(rgb_train, y_train, rgb_test, y_test)
    assert np.corrcoef(residual[:, 0], y_test[:, 0])[0, 1] > 0.99
    assert abs(explained[0]) < 0.05


def _splits(make_y, seed=0, n=(400, 200, 200), dim=20):
    rng = np.random.default_rng(seed)
    out = []
    for size in n:
        x = rng.normal(size=(size, dim))
        out += [x, make_y(x, rng)]
    return out


def test_ridge_r2_is_one_for_a_linear_target():
    weights = np.random.default_rng(5).normal(size=(20, 2))
    result = ridge_r2(*_splits(lambda x, rng: x @ weights + 1.0))
    assert result["r2"].shape == (2,)
    assert np.all(result["r2"] > 0.99)


def test_ridge_r2_is_about_zero_for_noise():
    result = ridge_r2(*_splits(lambda x, rng: rng.normal(size=(len(x), 1))))
    assert abs(result["r2"][0]) < 0.1


def test_ridge_r2_picks_the_strength_per_target_on_validation():
    weights = np.random.default_rng(5).normal(size=(20, 1))
    make_y = lambda x, rng: np.concatenate([x @ weights, rng.normal(size=(len(x), 1))], axis=1)  # noqa: E731
    result = ridge_r2(*_splits(make_y), alphas=(1e-6, 1e3))
    assert result["alpha"].tolist() == [1e-6, 1e3]  # the linear target wants no shrinkage, the noise all of it
