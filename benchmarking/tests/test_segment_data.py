"""What the three naming models get from a segment, on made-up tiles."""

import numpy as np
import pytest
import torch

from benchmarking import segment_data as data
from benchmarking.dataset_specs import DATASETS, IGNORE
from benchmarking.tests.test_data import FakeGeobenchDataset
from benchmarking.tests.test_segmentation import TASK, make_tile

BANDS = 12


def ground(*boxes, size=32, fill=0):
    """(size, size) with the value of each (top, left, bottom, right, value)."""
    out = np.full((size, size), fill)
    for top, left, bottom, right, value in boxes:
        out[top:bottom, left:right] = value
    return out


def table_of(segments, classes, places=None):
    places = np.array([f"p{i}" for i in range(len(segments))]) if places is None else places
    return data.segment_table(np.stack(segments).astype(np.uint16), np.stack(classes).astype(np.uint8), places, 9)


# ---- the crop of a segment, and which segments count ----


def test_the_crop_is_the_most_common_label_and_unlabelled_pixels_do_not_vote():
    # 10 rows of segment 1: 4 rows without a label, 4 rows of crop 5, 2 rows of crop 3
    segments = ground((0, 0, 10, 10, 1))
    classes = ground((4, 0, 8, 10, 5), (8, 0, 10, 10, 3), fill=IGNORE)
    table = table_of([segments], [classes])

    assert table["crop"].tolist() == [5] and table["area"].tolist() == [100]
    assert table["purity"][0] == pytest.approx(40 / 60)


def test_a_segment_counts_if_at_least_half_of_it_has_a_label():
    segments = ground((0, 0, 10, 10, 1), (0, 20, 10, 30, 2), (20, 0, 30, 10, 3))
    classes = ground((0, 0, 5, 10, 1), (0, 20, 4, 30, 1), fill=IGNORE)  # half, less than half, none

    assert table_of([segments], [classes])["number"].tolist() == [1]


def test_training_needs_80_percent_of_one_crop_and_scoring_does_not():
    segments = ground((0, 0, 10, 10, 1), (0, 20, 10, 30, 2))
    classes = ground((0, 0, 8, 10, 1), (8, 0, 10, 10, 2), (0, 20, 7, 30, 1), (7, 20, 10, 30, 2), fill=IGNORE)
    table = table_of([segments], [classes])

    assert table["number"].tolist() == [1, 2] and data.fit_for_training(table).tolist() == [True, False]


def test_each_segment_keeps_its_tile_and_place():
    one, none, two = ground((0, 0, 8, 8, 1)), ground(), ground((0, 0, 8, 8, 1), (8, 8, 20, 20, 2))
    table = table_of([one, none, two], [ground()] * 3, np.array(["a", "b", "c"]))

    assert table["tile"].tolist() == [0, 2, 2] and table["place"].tolist() == ["a", "c", "c"]


# ---- the three inputs ----


def test_mean_and_spread_match_a_hand_made_example():
    bands = np.zeros((2, 4, 4), dtype=np.float32)
    bands[0, 0, :2], bands[1, 0, :2] = (1, 3), (5, 5)
    bands[:, 1:] = 99  # outside
    mask = ground((0, 0, 1, 2, 1), size=4) == 1

    np.testing.assert_allclose(data.mean_and_spread(bands[:, mask]), [2, 5, 1, 0])


def test_a_small_segment_is_cut_out_in_its_own_size_with_0_outside_and_a_mask_channel():
    bands = np.random.default_rng(0).uniform(1, 2, (BANDS, 32, 32)).astype(np.float32)
    mask = ground((3, 20, 13, 30, 1), (3, 20, 5, 22, 0)) == 1  # not a rectangle
    crop = data.masked_crop(bands, mask, size=16)

    assert crop.shape == (BANDS + 1, 16, 16)
    inside = crop[-1] == 1
    assert set(np.unique(crop[-1])) == {0, 1} and inside.sum() == mask.sum()
    assert (crop[:, ~inside] == 0).all()
    np.testing.assert_allclose(crop[:-1, inside], bands[:, mask])  # same pixels in the same order


def test_a_segment_at_the_corner_of_the_tile_is_cut_out_whole():
    bands, mask = np.ones((BANDS, 32, 32), dtype=np.float32), ground((28, 0, 32, 20, 1)) == 1

    assert data.masked_crop(bands, mask, size=24)[-1].sum() == 80


def test_a_large_segment_is_shrunk_whole_and_the_outside_does_not_mix_in():
    bands = np.full((BANDS, 64, 64), 100.0, dtype=np.float32)
    mask = ground((1, 1, 64, 4, 1), (1, 1, 6, 60, 1), size=64) == 1  # an L, thinner than a cell of the crop
    bands[:, mask] = 7.0
    crop = data.masked_crop(bands, mask, size=16)

    inside = crop[-1] == 1
    assert inside[0].sum() >= 14 and inside[:, 0].sum() >= 15  # both arms, end to end
    np.testing.assert_allclose(crop[:-1, inside], 7.0)
    assert (crop[:-1, ~inside] == 0).all()


def pixel_store(*areas):
    """Pixel j of segment s has the value 1000 * s + j in both bands."""
    pixels = torch.cat([1000.0 * s + torch.arange(area) for s, area in enumerate(areas)])
    return pixels[:, None].repeat(1, 2), torch.tensor([0, *np.cumsum(areas)[:-1]]), torch.tensor(areas)


def test_drawn_pixels_belong_to_their_segment_and_none_comes_twice():
    pixels, starts, areas = pixel_store(5, 300, 40)
    drawn, padding = data.draw_pixels(pixels, starts, areas, torch.tensor([2, 1]), 32, torch.Generator().manual_seed(0))

    assert drawn.shape == (2, 32, 2) and not padding.any()
    for row, segment in zip(drawn[..., 0], (2, 1)):
        assert (row // 1000 == segment).all() and len(row.unique()) == 32


def test_a_segment_with_too_few_pixels_gives_all_of_them_and_marks_the_padding():
    pixels, starts, areas = pixel_store(5, 300)
    drawn, padding = data.draw_pixels(pixels, starts, areas, torch.tensor([0, 1]), 8, torch.Generator().manual_seed(0))

    assert padding.sum(1).tolist() == [3, 0]
    assert sorted(drawn[0, ~padding[0], 0].tolist()) == [0, 1, 2, 3, 4] and (drawn[0, padding[0]] == 0).all()


def test_the_draw_changes_from_time_to_time_but_not_with_the_same_seed():
    store, rows = pixel_store(300), torch.tensor([0])
    generator = torch.Generator().manual_seed(0)
    first, second = (data.draw_pixels(*store, rows, 32, generator)[0] for _ in range(2))
    again = data.draw_pixels(*store, rows, 32, torch.Generator().manual_seed(0))[0]

    assert torch.equal(first, again) and not torch.equal(first, second)


# ---- a whole split ----


@pytest.fixture
def split():
    """Two tiles with random bands; three segments, the last one half crop 1 and half crop 2."""
    rng = np.random.default_rng(0)
    tiles = [make_tile(rng.integers(1, 255, (13, 32, 32)), np.ones((32, 32)), name=f"p{i}_0") for i in range(2)]
    segments = np.stack([ground((0, 0, 10, 10, 1), (12, 0, 32, 32, 2)), ground((4, 4, 20, 20, 1))]).astype(np.uint16)
    classes = np.stack([ground(), ground((4, 4, 12, 20, 1), (12, 4, 20, 20, 2))]).astype(np.uint8)
    saved = {"segments": segments, "classes": classes, "places": np.array(["p0", "p1"]), "rows": np.arange(2)}
    return FakeGeobenchDataset(tiles), saved


def test_a_split_holds_the_same_segments_in_all_three_inputs(split):
    dataset, saved = split
    s = data.load_segment_inputs(dataset, saved, TASK, crop_size=32)

    assert len(s) == 3 and s.table["area"].tolist() == [100, 640, 256]
    assert s.stats.shape == (3, 24) and s.crops.shape == (3, 13, 32, 32) and s.pixels.shape == (996, 12)
    assert s.starts.tolist() == [0, 100, 740]
    for i in range(3):
        mine = s.pixels[s.starts[i] : s.starts[i] + s.table["area"][i]]
        np.testing.assert_allclose(s.stats[i, :12], mine.mean(0), atol=1e-3)
        np.testing.assert_allclose(s.crops[i, :12].sum((1, 2)) / s.crops[i, 12].sum(), mine.mean(0), atol=1e-3)


def test_bands_are_reflectance_from_0_to_1_in_the_order_of_the_dataset_description(split):
    dataset, saved = split
    s = data.load_segment_inputs(dataset, saved, TASK, crop_size=32)
    b11 = DATASETS[TASK].names.index("B11")

    stored = dataset[0].bands[DATASETS[TASK].storage_index("B11")].data[0, 0]
    assert s.pixels[0, b11] == pytest.approx(stored / 255, abs=1e-3)


def test_a_tile_is_read_from_the_row_it_came_from(split):
    dataset, saved = split
    only_second = {name: values[1:] for name, values in saved.items()}

    a, b = (data.load_segment_inputs(dataset, x, TASK, crop_size=32) for x in (saved, only_second))
    np.testing.assert_array_equal(a.pixels[740:], b.pixels)


def test_scaling_is_measured_on_the_pixels_of_training_segments_only(split):
    dataset, saved = split
    s = data.load_segment_inputs(dataset, saved, TASK, crop_size=32)
    mean, std = data.band_scaling(s)

    fit = s.pixels[:740].astype(np.float64)  # the third segment is half and half
    np.testing.assert_allclose(mean, fit.mean(0), rtol=1e-3)
    np.testing.assert_allclose(std, fit.std(0), rtol=1e-3)


def test_scaling_treats_the_three_inputs_alike_and_keeps_0_outside(split):
    dataset, saved = split
    raw = data.load_segment_inputs(dataset, saved, TASK, crop_size=32)
    mean, std = data.band_scaling(raw)
    s = data.scale(raw, mean, std)

    mine = s.pixels[:100]
    np.testing.assert_allclose(s.stats[0], np.concatenate([mine.mean(0), mine.std(0)]), atol=5e-3)
    inside = s.crops[0, 12] == 1
    np.testing.assert_allclose(np.sort(s.crops[0, 0][inside]), np.sort(mine[:, 0]), atol=5e-3)
    assert (s.crops[0][:, ~inside] == 0).all() and set(np.unique(s.crops[:, 12])) == {0, 1}
    assert raw.pixels.max() <= 1 and s.pixels.max() > 1  # the input is not changed


# ---- all dates of a place ----


@pytest.fixture
def dated():
    """Place a on dates 0, 1 and 3, given in another order, and place b on date 2. Each tile has its own segments."""
    rng = np.random.default_rng(0)
    names = ["a_3", "b_2", "a_0", "a_1"]
    tiles = [make_tile(rng.integers(1, 255, (13, 32, 32)), np.ones((32, 32)), name=name) for name in names]
    segments = np.stack([ground((0, 0, 10, 10, 1)), ground((5, 5, 20, 20, 1)),
                         ground((0, 0, 9, 9, 1), (12, 12, 32, 32, 2)), ground((2, 2, 12, 12, 1))]).astype(np.uint16)
    saved = {"segments": segments, "classes": np.zeros((4, 32, 32), dtype=np.uint8),
             "places": np.array(["a", "b", "a", "a"]), "rows": np.arange(4)}
    return FakeGeobenchDataset(tiles), saved


def test_a_segment_finds_the_tiles_of_its_place_in_the_order_of_time(dated):
    s = data.load_segment_dates(*dated, TASK)

    assert s.table["tile"].tolist() == [0, 1, 2, 2, 3]
    a, b = [2, 3, -1, 0, -1], [-1, -1, 1, -1, -1]
    assert s.dates.tolist() == [a, b, a, a, a]


def test_the_positions_of_a_segment_give_the_pixels_of_its_outline_on_each_date(dated):
    dataset, saved = dated
    s = data.load_segment_dates(dataset, saved, TASK)
    one = data.load_segment_inputs(dataset, saved, TASK, crop_size=32)

    for i, tile in enumerate(s.table["tile"]):
        mine = slice(s.starts[i], s.starts[i] + s.table["area"][i])
        np.testing.assert_array_equal(s.images[tile, s.positions[mine]], one.pixels[mine])
        outline = saved["segments"][tile] == s.table["number"][i]
        other = s.dates[i][s.dates[i] >= 0][0]
        stored = data.raw_bands(dataset[int(other)], TASK) / data.S2_REFLECTANCE_SCALE
        np.testing.assert_allclose(s.images[other, s.positions[mine]], stored[:, outline].T, atol=1e-3)


def test_pixels_without_data_are_marked(dated):
    dataset, saved = dated
    for band in dataset[2].bands:
        band.data[:5] = 0
    s = data.load_segment_dates(dataset, saved, TASK)

    empty = s.empty.reshape(4, 32, 32)
    assert empty[2, :5].all() and not empty[2, 5:].any() and not empty[[0, 1, 3]].any()


def test_dates_are_scaled_like_the_pixels_of_one_date(dated):
    dataset, saved = dated
    one, s = data.load_segment_inputs(dataset, saved, TASK, crop_size=32), data.load_segment_dates(dataset, saved, TASK)
    scaling = data.band_scaling(one)

    for a, b in zip(data.band_scaling(s), scaling):
        np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(data.scale_dates(s, *scaling).images[0, s.positions[:100]],
                               data.scale(one, *scaling).pixels[:100], atol=5e-3)
