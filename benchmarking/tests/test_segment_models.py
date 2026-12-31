"""The three small models that name a segment's crop, on made-up segments."""

import numpy as np
import pytest
import torch

from benchmarking import segment_models as models
from benchmarking.segment_data import SegmentInputs, masked_crop, mean_and_spread

BANDS, CROPS, SIZE = 12, 9, 16


def make_inputs(n=18, seed=0):
    """Segment i is a rectangle with crop i % 9; each crop has its own band values, plus a little noise."""
    rng = np.random.default_rng(seed)
    colours = np.random.default_rng(99).normal(size=(CROPS, BANDS))
    crop = np.arange(n) % CROPS
    stats, crops, pixels, areas = [], [], [], []
    for c in crop:
        mask = np.zeros((SIZE, SIZE), dtype=bool)
        mask[: rng.integers(6, SIZE), : rng.integers(6, SIZE)] = True
        bands = (colours[c][:, None, None] + rng.normal(0, 0.1, (BANDS, SIZE, SIZE))).astype(np.float32)
        stats.append(mean_and_spread(bands[:, mask]))
        crops.append(masked_crop(bands, mask, SIZE))
        pixels.append(bands[:, mask].T)
        areas.append(mask.sum())
    areas = np.array(areas)
    return SegmentInputs(
        {"crop": crop, "area": areas},
        np.stack(stats).astype(np.float32),
        np.stack(crops).astype(np.float16),
        np.concatenate(pixels).astype(np.float16),
        np.cumsum(areas) - areas,
    )


def fresh(kind):
    torch.manual_seed(0)
    return models.build_model(kind, BANDS, CROPS).eval()


@pytest.mark.parametrize("kind", models.KINDS)
def test_every_model_gives_one_score_per_crop(kind):
    inputs = make_inputs()

    scores = models.predict(fresh(kind), kind, inputs, np.arange(5))
    assert scores.shape == (5, CROPS) and np.isfinite(scores).all()


@pytest.mark.parametrize("kind", models.KINDS)
def test_every_model_learns_a_few_segments_by_heart(kind):
    inputs, rows = make_inputs(), np.arange(18)
    model = models.train(kind, inputs, rows, CROPS, lr=3e-3, epochs=60, seed=0, batch_size=9)

    assert (models.predict(model, kind, inputs, rows).argmax(1) == inputs.table["crop"]).all()


@pytest.mark.parametrize("kind", models.KINDS)
def test_the_same_seed_gives_the_same_model_and_another_seed_another_one(kind):
    inputs, rows = make_inputs(), np.arange(18)
    a, b, c = (
        models.predict(models.train(kind, inputs, rows, CROPS, lr=1e-3, epochs=2, seed=seed), kind, inputs, rows)
        for seed in (0, 0, 1)
    )

    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


@pytest.mark.parametrize("kind", models.KINDS)
def test_training_only_uses_the_given_segments(kind):
    inputs, spoiled, rows = make_inputs(), make_inputs(), np.arange(9)
    spoiled.table["crop"][9:] = 0
    spoiled.stats[9:], spoiled.crops[9:], spoiled.pixels[spoiled.starts[9] :] = 50, 50, 50

    a, b = (models.train(kind, x, rows, CROPS, lr=1e-3, epochs=2, seed=0) for x in (inputs, spoiled))
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


def test_the_mean_alone_does_not_see_the_spread():
    inputs, other = make_inputs(), make_inputs()
    other.stats[:, BANDS:] = 7
    rows = np.arange(18)

    def differs(kind):
        model = fresh(kind)
        return not np.array_equal(models.predict(model, kind, inputs, rows), models.predict(model, kind, other, rows))

    assert not differs("mean") and differs("stats")


# ---- B: masked CNN ----


def test_values_outside_the_segment_do_not_change_the_answer_of_the_cnn():
    crops = torch.from_numpy(make_inputs().crops).float()
    noisy = crops.clone()
    noisy[:, :BANDS] += 5 * (1 - crops[:, BANDS:])

    model = fresh("cnn")
    assert not torch.equal(crops, noisy) and torch.equal(model(crops), model(noisy))


def test_the_cnn_averages_inside_the_segment_only():
    maps = torch.tensor([[[[1.0, 3.0], [100.0, 100.0]]]])
    mask = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])

    assert models.masked_mean(maps, mask).tolist() == [[2.0]]


def test_flips_and_turns_keep_the_pixels_and_move_the_mask_along():
    crops = torch.from_numpy(make_inputs(200).crops).float()
    turned = models.flip_and_turn(crops, torch.Generator().manual_seed(0))

    assert turned.shape == crops.shape and not torch.equal(turned, crops)
    torch.testing.assert_close(turned.sum((2, 3)), crops.sum((2, 3)))
    assert (turned[:, :BANDS] * (1 - turned[:, BANDS:]) == 0).all()

    corner = torch.zeros(200, 1, 4, 4)
    corner[:, 0, 0, 1] = 1
    assert len({tuple(x.flatten().tolist()) for x in models.flip_and_turn(corner, torch.Generator().manual_seed(0))}) == 8


# ---- C: pixel transformer ----


@pytest.mark.parametrize("kind", ["transformer1", "transformer2"])
def test_the_order_of_the_pixels_does_not_change_the_answer(kind):
    pixels = torch.randn(3, 20, BANDS)
    padding = torch.zeros(3, 20, dtype=torch.bool)
    model = fresh(kind)

    shuffled = pixels[:, torch.randperm(20)]
    torch.testing.assert_close(model(pixels, padding), model(shuffled, padding), atol=1e-5, rtol=0)


@pytest.mark.parametrize("kind", ["transformer1", "transformer2"])
def test_padding_does_not_change_the_answer(kind):
    pixels = torch.randn(3, 20, BANDS)
    model = fresh(kind)
    padded = torch.cat([pixels, torch.full((3, 12, BANDS), 50.0)], dim=1)
    padding = torch.arange(32).expand(3, 32) >= 20

    without = model(pixels, torch.zeros(3, 20, dtype=torch.bool))
    torch.testing.assert_close(model(padded, padding), without, atol=1e-5, rtol=0)


def test_the_two_transformers_differ_by_one_layer():
    assert [len(fresh(kind).layers.layers) for kind in ("transformer1", "transformer2")] == [1, 2]
