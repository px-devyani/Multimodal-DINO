"""The description of a segmentation dataset: channels, labels, sizes."""

import dataclasses

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from benchmarking import segmentation as seg
from benchmarking.data import SAT_MEAN, SAT_STD
from benchmarking.dataset_specs import DATASETS, IGNORE, Channel, DatasetSpec
from benchmarking.tests.test_data import FakeGeobenchDataset
from benchmarking.tests.test_segmentation import TASK, make_tile
from finetuning.data import rgb_to_unit


def toy_spec(**changes) -> DatasetSpec:
    """Four optical channels, stored in the order NIR, R, G, B, and one radar channel."""
    fields = dict(
        channels=(Channel("R", 1, 665), Channel("G", 2, 560), Channel("B", 3, 490), Channel("NIR", 0, 865),
                  Channel("VV", 4, -1)),
        rgb=("R", "G", "B"), to_reflectance=1.0, tile=512, class_names=("water", "land"), label_values=(3, 1),
        ignored_labels=(-1,), indices={"NDVI": ("NIR", "R")}, place_of=lambda name: name,
    )
    return DatasetSpec(**{**fields, **changes})


@pytest.mark.parametrize("code", [0, -13, 0.665])
def test_a_channel_needs_a_wavelength_in_nm_or_a_radar_code(code):
    with pytest.raises(ValueError, match="B4"):
        Channel("B4", 0, code)


def test_every_description_is_complete():
    for name, spec in DATASETS.items():
        assert all(channel.code for channel in spec.channels), name
        assert set(spec.rgb) <= set(spec.names) and len(spec.rgb) == 3
        assert len(set(channel.index for channel in spec.channels)) == len(spec.channels)
        assert len(spec.class_names) == len(spec.label_values)


@pytest.mark.parametrize("changes", [{"rgb": ("R", "G", "X")}, {"label_values": (1,)}, {"indices": {"N": ("X", "R")}}])
def test_a_description_that_contradicts_itself_is_refused(changes):
    with pytest.raises(ValueError):
        toy_spec(**changes)


@pytest.mark.parametrize("tile, grid", [(256, 16), (512, 32), (128, 8), (320, 20), (500, 31)])
def test_both_models_get_the_same_grid_for_every_tile_size(tile, grid):
    spec = toy_spec(tile=tile)

    assert spec.grid == grid
    assert spec.dino_size == 16 * grid and spec.panopticon_size == 14 * grid


def test_channel_subsets_follow_the_description():
    spec = toy_spec()

    assert spec.select("all") == ("R", "G", "B", "NIR", "VV")
    assert spec.select("rgb") == spec.select("fixedrgb") == ("R", "G", "B")
    assert spec.select("nonrgb") == ("NIR", "VV")
    assert spec.codes(("VV", "R")) == [-1, 665]


def test_labels_become_classes_in_the_order_of_the_description():
    assert toy_spec().to_classes(np.array([[3, 1], [-1, 3]])).tolist() == [[0, 1], [IGNORE, 0]]
    with pytest.raises(ValueError, match="7"):  # a label nobody described must not vanish silently
        toy_spec().to_classes(np.array([[3, 7]]))


def test_crop_inputs_are_bit_identical_to_the_published_run():
    """The formulas of the run in docs/results/dino-panopticon-feature-diagnosis.md, written out."""
    rng = np.random.default_rng(0)
    stored, mask = rng.integers(0, 234, size=(13, 256, 256)), rng.integers(0, 10, size=(256, 256))
    tiles = FakeGeobenchDataset([make_tile(stored, mask)])
    mean, std = 1000 + 100 * np.arange(12.0), 500 + 10 * np.arange(12.0)
    order = [3, 2, 1, 0, 4, 5, 6, 8, 7, 9, 10, 11]  # B4 B3 B2 B1 B5 B6 B7 B8A B8 B9 B11 B12

    raw = np.stack([stored[k].astype(np.float32) * (10_000 / 255) for k in order])
    pan = (raw - mean.astype(np.float32)[:, None, None]) / std.astype(np.float32)[:, None, None]
    pan[raw == 0] = 0
    pan = F.interpolate(torch.from_numpy(pan)[None], size=(224, 224), mode="bilinear", antialias=True)[0]
    dino = (rgb_to_unit(raw[:3]) - np.float32(SAT_MEAN)[:, None, None]) / np.float32(SAT_STD)[:, None, None]
    dino = F.interpolate(torch.from_numpy(dino)[None], size=(256, 256), mode="bilinear", antialias=True)[0]

    spec = DATASETS[TASK]
    x, y, _ = seg.SegmentationTiles(tiles, TASK, mean, std, size=spec.panopticon_size)[0]
    z, _, _ = seg.SegmentationTiles(tiles, TASK, size=spec.dino_size, bands="fixedrgb")[0]
    assert torch.equal(x, pan) and torch.equal(z, dino)
    assert np.array_equal(y.numpy(), np.where(mask == 0, 255, mask - 1))


def test_patch_targets_of_a_512_tile_with_other_channels(monkeypatch):
    spec = dataclasses.replace(toy_spec(), channels=toy_spec().channels[:4])
    monkeypatch.setitem(DATASETS, "toy", spec)
    tiles = FakeGeobenchDataset([make_tile([np.full((512, 512), v) for v in (300, 100, 50, 20)], np.ones((512, 512)))])
    targets, names = seg.patch_targets(tiles, "toy", workers=0)

    assert targets.shape == (1, 32 * 32, 5) and names == ["R", "G", "B", "NIR", "NDVI"]
    np.testing.assert_allclose(targets[0, 0], [100, 50, 20, 300, 0.5])


def test_cashew_tiles_have_no_b8a_and_25_dates_per_place():
    """B8A is stored as a copy of B8, so it is left out. sample_<n>: 25 dates of one place follow each other."""
    spec = DATASETS["m-cashew-plant"]

    assert set(spec.names) == set(DATASETS[TASK].names) - {"B8A"}
    assert spec.storage_index("B9") == 9 and spec.storage_index("B12") == 11 and spec.to_reflectance == 1.0
    assert spec.place_of("sample_25") == spec.place_of("sample_49") != spec.place_of("sample_50")
    assert spec.to_classes(np.arange(7)).tolist() == [IGNORE, 0, 1, 2, 3, 4, 5]
