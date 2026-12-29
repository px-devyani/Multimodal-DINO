"""Edge labels, edge scores and the Sobel baseline, on made-up masks."""

import numpy as np
import pytest

from benchmarking import edges as ed
from benchmarking.dataset_specs import IGNORE


def two_fields(size=16, left=0, right=1):
    """(1, size, size) with one value in the left half and another in the right half."""
    mask = np.full((1, size, size), left, dtype=np.uint8)
    mask[:, :, size // 2:] = right
    return mask


def columns(edge):
    """The columns of a (1, H, W) map that are True from top to bottom; fails if a column is mixed."""
    assert (edge.all(axis=1) == edge.any(axis=1)).all()
    return np.flatnonzero(edge[0].all(axis=0)).tolist()


# --- labels -----------------------------------------------------------------


def test_edge_between_two_classes_is_one_pixel_on_each_side():
    edge, scored = ed.edge_labels(two_fields())
    assert columns(edge) == [7, 8]
    assert scored.all()


def test_edge_between_an_upper_and_a_lower_class():
    edge, _ = ed.edge_labels(two_fields().transpose(0, 2, 1))
    assert columns(edge.transpose(0, 2, 1)) == [7, 8]


def test_one_class_has_no_edge_not_even_at_the_tile_border():
    edge, scored = ed.edge_labels(np.full((2, 8, 8), 3, dtype=np.uint8))
    assert not edge.any() and scored.all()


def test_tiles_do_not_touch_each_other():
    mask = np.stack([np.zeros((8, 8), dtype=np.uint8), np.ones((8, 8), dtype=np.uint8)])
    assert not ed.edge_labels(mask)[0].any()


def test_border_to_unlabelled_ground_is_an_edge_and_the_rest_of_it_is_not_scored():
    edge, scored = ed.edge_labels(two_fields(right=IGNORE))
    assert columns(edge) == [7, 8]
    assert columns(scored) == list(range(9))  # the field, and the one unlabelled column on the edge


def test_edges_between_classes_leave_out_borders_to_unlabelled_ground():
    mask = two_fields(size=24)  # class 0 up to column 11, class 1 from column 12
    mask[:, :, 18:] = IGNORE
    edge, scored = ed.class_edge_labels(mask)
    assert columns(edge) == [11, 12]
    assert columns(scored) == list(range(17))  # column 17 touches the unlabelled ground


# --- average precision ------------------------------------------------------


def test_average_precision_of_perfect_and_of_constant_scores():
    edge, scored = ed.edge_labels(two_fields())
    assert ed.average_precision(edge.astype(np.float32), edge, scored) == pytest.approx(1.0)
    assert ed.average_precision(np.zeros(edge.shape), edge, scored) == pytest.approx(edge.mean())  # guessing


def test_average_precision_leaves_out_unscored_pixels():
    edge, scored = ed.edge_labels(two_fields(right=IGNORE))
    score = edge.astype(np.float32)
    score[~scored] = 2.0
    assert ed.average_precision(score, edge, scored) == pytest.approx(1.0)


def test_average_precision_of_many_pixels_does_not_depend_on_the_type_of_the_scores():
    rng = np.random.default_rng(0)
    edge = rng.random((4, 256, 256)) < 0.1
    score = np.round(0.3 * edge + 0.7 * rng.random(edge.shape), 2).astype(np.float16)  # more pixels than float16 can count
    scored = np.ones_like(edge)
    want = ed.average_precision(score.astype(np.float64), edge, scored)
    assert ed.average_precision(score, edge, scored) == pytest.approx(want, abs=1e-9)


def test_cells_take_the_highest_score_and_any_edge():
    edge = np.zeros((1, 8, 8), dtype=bool)
    edge[0, 5, 2] = True
    scored = np.ones_like(edge)
    scored[0, :4, 4:] = False
    score = np.zeros((1, 8, 8), dtype=np.float32)
    score[0, 1, 1] = 0.7

    cell_score, cell_edge, cell_scored = ed.to_cells(score, edge, scored, cell=4)
    np.testing.assert_allclose(cell_score[0], [[0.7, 0], [0, 0]])
    assert cell_edge[0].tolist() == [[False, False], [True, False]]
    assert cell_scored[0].tolist() == [[True, False], [True, True]]


def test_cells_ignore_the_scores_of_unscored_pixels():
    edge, scored = np.zeros((1, 4, 4), dtype=bool), np.ones((1, 4, 4), dtype=bool)
    scored[0, 0, 0] = False
    score = np.zeros((1, 4, 4), dtype=np.float32)
    score[0, 0, 0] = 0.9
    assert ed.to_cells(score, edge, scored, cell=4)[0].item() == 0


# --- thinning ---------------------------------------------------------------


@pytest.mark.parametrize("turn", [False, True])
def test_thinning_leaves_one_pixel_across_a_wide_edge(turn):
    score = np.zeros((1, 16, 16), dtype=np.float32)
    score[0, :, 5:10] = [0.2, 0.6, 0.9, 0.6, 0.2]
    thin = ed.thin(score.transpose(0, 2, 1)).transpose(0, 2, 1) if turn else ed.thin(score)
    assert columns(thin > 0) == [7]
    assert (thin[0, :, 7] == np.float32(0.9)).all()  # the score itself is kept


def test_thinning_keeps_one_of_two_equal_pixels():
    edge, _ = ed.edge_labels(two_fields())
    assert len(columns(ed.thin(edge.astype(np.float32)) > 0)) == 1


def test_thinning_a_diagonal_edge_leaves_a_connected_staircase():
    row, col = np.mgrid[:32, :32]
    score = np.exp(-((row - col) ** 2) / 8).astype(np.float32)[None]
    kept = ed.thin(score)[0] > 0
    assert kept[row == col].all()
    assert not kept[np.abs(row - col) > 1].any()
    assert kept.sum(axis=1).max() <= 2


def test_thinning_a_flat_map_leaves_nothing():
    assert not ed.thin(np.full((1, 8, 8), 0.5, dtype=np.float32)).any()


# --- F1 with a tolerance ----------------------------------------------------


def f1(predicted, edge, scored, tolerance):
    return ed.f1_scores(ed.match_counts(predicted, edge, scored, tolerance).sum(axis=0))


def test_perfect_edges_score_one():
    edge, scored = ed.edge_labels(two_fields())
    assert f1(edge, edge, scored, 0) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert f1(ed.thin(edge.astype(np.float32)) > 0, edge, scored, 1)["f1"] == 1.0


def test_edges_shifted_by_one_pixel_need_a_tolerance_of_one():
    edge, scored = ed.edge_labels(two_fields())
    shifted = np.roll(edge, 1, axis=2)
    assert f1(shifted, edge, scored, 0)["f1"] == pytest.approx(0.5)
    assert f1(shifted, edge, scored, 1)["f1"] == 1.0


def test_false_edges_cost_precision_and_missed_edges_cost_recall():
    edge, scored = ed.edge_labels(two_fields())
    extra, half = edge.copy(), edge.copy()
    extra[0, :, 1:3] = True
    half[0, 8:] = False
    assert f1(extra, edge, scored, 1) == {"precision": 0.5, "recall": 1.0, "f1": pytest.approx(2 / 3)}
    assert f1(half, edge, scored, 0) == {"precision": 1.0, "recall": 0.5, "f1": pytest.approx(2 / 3)}


def test_predicted_edges_on_unscored_ground_do_not_count():
    edge, scored = ed.edge_labels(two_fields(right=IGNORE))
    predicted = edge.copy()
    predicted[0, :, 12:] = True
    assert f1(predicted, edge, scored, 1)["precision"] == 1.0


def test_no_prediction_and_no_edge_do_not_divide_by_zero():
    edge, scored = ed.edge_labels(two_fields())
    nothing = np.zeros_like(edge)
    assert f1(nothing, edge, scored, 1) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert ed.match_counts(nothing, nothing, scored, 1).tolist() == [[0, 0, 0, 0]]


def test_best_threshold_drops_weak_false_edges():
    edge, scored = ed.edge_labels(two_fields())
    score = np.where(edge, 0.8, 0.0).astype(np.float32)
    score[0, :, 2] = 0.3
    assert 0.3 <= ed.best_threshold(ed.thin(score), edge, scored, tolerance=1) < 0.8


# --- Sobel baseline ---------------------------------------------------------


def test_sobel_finds_a_step_in_brightness():
    rgb = np.repeat(two_fields().astype(np.float32), 3, axis=0) * 0.5
    score = ed.sobel_edges(rgb)
    assert score.shape == (16, 16) and score.dtype == np.float32
    assert columns(score[None] > 0) == [7, 8]
    assert score.max() == pytest.approx(0.5)  # the height of the step


def test_sobel_finds_a_step_in_one_channel_only():
    rgb = np.zeros((3, 16, 16), dtype=np.float32)
    rgb[1] = two_fields()[0]
    assert columns(ed.sobel_edges(rgb)[None] > 0) == [7, 8]
