"""Edges between classes: labels made from a segmentation mask, scores for a predicted edge map, and a Sobel baseline.

Maps are (N, H, W), one per tile. A predicted map holds a score per pixel, higher where an edge is more likely.
"""

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score

from benchmarking.dataset_specs import IGNORE

THRESHOLDS = tuple(np.linspace(0.05, 0.95, 19).round(2))


# --- labels -----------------------------------------------------------------


def edge_labels(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(edge, scored), both boolean, from class numbers (N, H, W).

    A pixel is an edge if its left, right, upper or lower neighbour has another value, so an edge is 2 pixels wide.
    Unlabelled ground counts as another value, as in segmentation.boundary_band; the edge of the tile is no edge.
    Not scored: unlabelled pixels that are not on such an edge, because nothing is known about them.
    """
    edge = np.zeros(mask.shape, dtype=bool)
    down = mask[:, 1:] != mask[:, :-1]
    across = mask[:, :, 1:] != mask[:, :, :-1]
    edge[:, 1:] |= down
    edge[:, :-1] |= down
    edge[:, :, 1:] |= across
    edge[:, :, :-1] |= across
    return edge, (mask != IGNORE) | edge


def class_edge_labels(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """As edge_labels, but only edges between two labelled classes. Labelled pixels that touch unlabelled ground are not
    scored either: they are on an edge of another kind."""
    edge, _ = edge_labels(mask)
    to_unlabelled, _ = edge_labels(mask == IGNORE)
    scored = (mask != IGNORE) & ~to_unlabelled
    return edge & scored, scored


# --- average precision ------------------------------------------------------


def average_precision(score: np.ndarray, edge: np.ndarray, scored: np.ndarray) -> float:
    """0 to 1, over the scored pixels of all tiles. Guessing gives the share of edge pixels."""
    # scikit-learn counts pixels in the type of the scores; float16 overflows and float32 rounds.
    return float(average_precision_score(edge[scored], score[scored].astype(np.float64)))


def to_cells(score, edge, scored, cell: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The same three maps for cells of cell x cell pixels: the highest score, any edge, any scored pixel."""
    n, height, width = edge.shape

    def highest(x):
        return x.reshape(n, height // cell, cell, width // cell, cell).max(axis=(2, 4))

    # Scores are 0 or more, so an unscored pixel never sets the score of its cell.
    return highest(np.where(scored, score, 0)), highest(edge), highest(scored)


# --- F1 with a tolerance ----------------------------------------------------


def thin(score: np.ndarray) -> np.ndarray:
    """Keep the score where it is the highest across the edge, 0 elsewhere: an edge becomes one pixel wide, or a
    staircase of pixels that touch if it is diagonal.

    The direction across the edge is the one in which the smoothed map curves down most, rounded to 45 degrees.
    """
    out = np.zeros_like(score)
    for i, tile in enumerate(score):
        smooth = ndimage.gaussian_filter(tile.astype(np.float64), 1, mode="nearest")
        xx, yy, xy = (ndimage.gaussian_filter(tile.astype(np.float64), 1, order=order, mode="nearest")
                      for order in ((0, 2), (2, 0), (1, 1)))
        across = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2  # the first term is the direction along the edge
        step = np.round(across / (np.pi / 4)).astype(int) % 4
        down, right = np.array([0, 1, 1, 1])[step], np.array([1, 1, 0, -1])[step]

        padded = np.pad(smooth, 1, mode="edge")
        row, col = np.mgrid[1 : tile.shape[0] + 1, 1 : tile.shape[1] + 1]
        # Of two equal pixels side by side one is kept, hence > on one side and >= on the other.
        highest = (smooth > padded[row - down, col - right]) & (smooth >= padded[row + down, col + right])
        out[i] = np.where(highest, tile, 0)
    return out


def _near(where: np.ndarray, tolerance: int) -> np.ndarray:
    """(H, W) True within `tolerance` pixels, in a straight line, of a True pixel."""
    if not where.any():
        return np.zeros_like(where)
    return ndimage.distance_transform_edt(~where) <= tolerance


def match_counts(predicted: np.ndarray, edge: np.ndarray, scored: np.ndarray, tolerance: int) -> np.ndarray:
    """(N, 4) pixels per tile: predicted edges near a true one, all predicted edges, true edges near a predicted one,
    all true edges. Predicted edges on unscored ground are left out."""
    counts = np.zeros((len(edge), 4), dtype=np.int64)
    for i, (found, true, known) in enumerate(zip(predicted, edge, scored)):
        found = found & known
        counts[i] = ((found & _near(true, tolerance)).sum(), found.sum(),
                     (true & _near(found, tolerance)).sum(), true.sum())
    return counts


def f1_scores(counts: np.ndarray) -> dict[str, float]:
    """Precision, recall and F1, each 0 to 1, from counts summed over the tiles."""
    right, predicted, found, true = (float(n) for n in counts)
    precision, recall = right / max(predicted, 1), found / max(true, 1)
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-12)}


def best_threshold(thinned, edge, scored, tolerance: int, thresholds=THRESHOLDS) -> float:
    """The threshold with the highest F1 for a map from thin(); pixels above it are edges."""
    f1 = [f1_scores(match_counts(thinned > t, edge, scored, tolerance).sum(axis=0))["f1"] for t in thresholds]
    return float(thresholds[int(np.argmax(f1))])


# --- Sobel baseline ---------------------------------------------------------


def sobel_edges(rgb: np.ndarray) -> np.ndarray:
    """(H, W) float32: how steeply the image changes, for the channel of (C, H, W) in which it changes most.

    A straight step of height h scores h, so values in 0..1 give scores of about 0..1."""
    slopes = [np.hypot(ndimage.sobel(c, axis=0, mode="nearest"), ndimage.sobel(c, axis=1, mode="nearest")) for c in rgb]
    return (np.max(slopes, axis=0) / 4).astype(np.float32)
