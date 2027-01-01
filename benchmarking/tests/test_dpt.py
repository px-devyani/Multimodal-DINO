"""The DPT decoder on stored tokens, for one and for several dates of a place; tiny made-up tokens."""

import numpy as np
import pytest
import torch

from benchmarking import dpt
from benchmarking.dataset_specs import IGNORE

WIDTHS, CROPS, SIDE, DATES = (6, 6, 6, 6), 3, 4, 5


def decoder(n_dates, seed=0):
    torch.manual_seed(seed)
    return dpt.DPT(WIDTHS, CROPS, n_dates=n_dates, width=16).eval()


def batch(n=3, n_dates=DATES):
    return torch.randn(n, n_dates, SIDE, SIDE, sum(WIDTHS)), torch.ones(n, n_dates, dtype=torch.bool)


def test_one_score_per_crop_and_pixel_for_one_and_for_several_dates():
    for n_dates in (1, DATES):
        tokens, there = batch(n_dates=n_dates)
        assert decoder(n_dates)(tokens, there, 64).shape == (3, CROPS, 64, 64)


def test_with_one_date_and_no_marker_it_is_the_plain_decoder():
    plain, dated = decoder(1), decoder(DATES, seed=1)
    dated.load_state_dict(plain.state_dict(), strict=False)
    dated.time.data.zero_()
    tokens, there = batch()
    there[:] = False
    there[:, 2] = True

    want = plain(tokens[:, 2:3], there[:, 2:3], 32)
    torch.testing.assert_close(dated(tokens, there, 32), want, atol=1e-5, rtol=0)


def test_a_missing_date_does_not_change_the_answer_and_the_order_does():
    model = decoder(DATES)
    tokens, there = batch()
    there[0, 1:] = False
    there[1, 3] = False
    other = torch.where(there[..., None, None, None], tokens, 50.0)

    torch.testing.assert_close(model(other, there, 32), model(tokens, there, 32), atol=1e-5, rtol=0)
    assert not torch.allclose(model(tokens.flip(1), there.flip(1), 32), model(tokens, there, 32), atol=1e-3)


def test_tokens_are_scaled_with_the_mean_and_spread_of_the_training_tiles():
    tokens = np.random.default_rng(0).normal(3, 2, (50, SIDE, SIDE, sum(WIDTHS))).astype(np.float16)
    rows = np.arange(40)
    mean, std = dpt.token_scaling(tokens, rows, every=1)

    np.testing.assert_allclose(mean, tokens[:40].reshape(-1, 24).astype(float).mean(0), rtol=1e-4)
    np.testing.assert_allclose(std, tokens[:40].reshape(-1, 24).astype(float).std(0), rtol=1e-4)


def made_up(n, seed=0):
    """Crop 0 goes up over the dates and crop 1 down, left and right half of a tile differ; two dates are missing."""
    rng = np.random.default_rng(seed)
    tokens, dates, masks = [], np.full((n, DATES), -1), np.full((n, 32, 32), IGNORE, dtype=np.uint8)
    for i in range(n):
        crops = rng.integers(0, 2, 2)
        masks[i, :, 2:16], masks[i, :, 16:30] = crops  # the edges have no label
        rising = np.repeat(2 * crops - 1, SIDE // 2)[None, :, None]
        for date in np.sort(rng.permutation(DATES)[:3]):
            dates[i, date] = len(tokens)
            tokens.append((date - 2) * rising + rng.normal(0, 0.1, (SIDE, SIDE, sum(WIDTHS))))
    return np.stack(tokens).astype(np.float16), dates, masks


@pytest.fixture(scope="module")
def learned():
    tokens, dates, masks = made_up(48)
    options = dict(lr=3e-3, epochs=40, batch_size=8, width=16, n_layers=4)
    return [dpt.train(tokens, dates, masks, np.arange(40), CROPS, seed=seed, **options) for seed in (0, 0, 1)]


def test_it_learns_crops_that_only_differ_in_their_course_over_time(learned):
    tokens, dates, masks = made_up(20, seed=1)
    pred = dpt.predict(learned[0], tokens, dates, 32)

    assert pred.shape == masks.shape and pred.dtype == np.uint8
    assert (pred == masks)[masks != IGNORE].mean() > 0.95


def test_the_same_seed_gives_the_same_model(learned):
    a, b, c = (torch.cat([p.flatten() for p in model.parameters()]) for model in learned)

    assert torch.equal(a, b) and not torch.equal(a, c)


def test_training_only_uses_the_given_places(learned):
    tokens, dates, masks = made_up(48)
    masks[40:] = 2
    tokens[dates[40:][dates[40:] >= 0]] = 50
    options = dict(lr=3e-3, epochs=40, batch_size=8, width=16, n_layers=4)
    again = dpt.train(tokens, dates, masks, np.arange(40), CROPS, seed=0, **options)

    assert all(torch.equal(a, b) for a, b in zip(learned[0].parameters(), again.parameters()))


def test_one_date_trains_with_the_same_loop():
    tokens, _, masks = made_up(10)
    dates = np.arange(10)[:, None]
    model = dpt.train(tokens, dates, masks, np.arange(10), CROPS, lr=1e-3, epochs=1, seed=0, batch_size=4, width=16)

    assert not hasattr(model, "time") and dpt.predict(model, tokens, dates, 32).shape == (10, 32, 32)
