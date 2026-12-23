"""What do two frozen models' features share, what is unique to each, and which classes does that help?

Everything here is linear and closed-form: ridge regression as the probe (from features to one-hot labels)
and as the map from one model's features to the other's. Nothing is fitted or chosen on the valid or test split.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from benchmarking.probes import micro_f1

RIDGE_ALPHAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)  # times the number of rows
HOLDOUT_SHARE = 0.2  # of train, to pick alpha
CROSS_FIT_FOLDS = 5


# --- ridge ------------------------------------------------------------------


@dataclass
class Ridge:
    x_mean: np.ndarray
    y_mean: np.ndarray
    weights: np.ndarray
    alpha: float
    # Predictions for the held-out part of train by the fit that did not see it, to pick a threshold on.
    holdout_scores: np.ndarray | None = None
    holdout_y: np.ndarray | None = None

    def predict(self, x) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.x_mean) @ self.weights + self.y_mean


def _solve(x, y, alphas) -> list[Ridge]:
    """One ridge fit per alpha on the same rows."""
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    centred = x - x_mean
    gram, xty = centred.T @ centred, centred.T @ (y - y_mean)
    fits = []
    for alpha in alphas:
        shifted = gram.copy()
        shifted[np.diag_indices_from(shifted)] += alpha * len(x)
        fits.append(Ridge(x_mean, y_mean, cho_solve(cho_factor(shifted, overwrite_a=True), xty), alpha))
    return fits


def fit_ridge(x, y, score: Callable, alphas=RIDGE_ALPHAS, seed: int = 0) -> Ridge:
    """Ridge from x (N, D) to y (N, T). alpha is the one with the highest score(prediction, y) on a random
    held-out share of these rows; the returned fit uses all of them."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    order = np.random.default_rng(seed).permutation(len(x))
    n_holdout = int(HOLDOUT_SHARE * len(x))
    holdout, rest = order[:n_holdout], order[n_holdout:]
    predictions = [fit.predict(x[holdout]) for fit in _solve(x[rest], y[rest], alphas)]
    best = int(np.argmax([score(p, y[holdout]) for p in predictions]))
    (model,) = _solve(x, y, [alphas[best]])
    model.holdout_scores, model.holdout_y = predictions[best], y[holdout]
    return model


def total_r2(prediction, y) -> float:
    """Share of the variance of y, summed over its columns, that the prediction explains."""
    return float(1 - ((y - prediction) ** 2).sum() / ((y - y.mean(axis=0)) ** 2).sum())


def unique_part(a: dict, b: dict, seed: int = 0) -> tuple[dict, dict]:
    """The part of model B's features that a linear map of model A's features does not predict.

    a, b: {"train" | "valid" | "test": (N, D)} for the same tiles. Returns (B minus its prediction per split,
    R² of the prediction on valid and test). The train part is cross-fitted: the map that predicts a tile has
    not seen it. In-sample residuals would be too small, and a probe trained on them would not transfer.
    """
    model = fit_ridge(a["train"], b["train"], total_r2, seed=seed)
    unique, r2 = {}, {}
    for split in ("valid", "test"):
        prediction = model.predict(a[split])
        unique[split] = b[split] - prediction
        r2[split] = total_r2(prediction, b[split])

    x, y = np.asarray(a["train"], dtype=np.float64), np.asarray(b["train"], dtype=np.float64)
    unique["train"] = np.empty_like(y)
    for fold in np.array_split(np.random.default_rng(seed).permutation(len(x)), CROSS_FIT_FOLDS):
        rest = np.setdiff1d(np.arange(len(x)), fold)
        (fit,) = _solve(x[rest], y[rest], [model.alpha])
        unique["train"][fold] = y[fold] - fit.predict(x[fold])
    return unique, r2


# --- scores -----------------------------------------------------------------
# Each metric takes scores (N, C), 0/1 labels y (N, C) and weights (B, N): how often each tile counts, in B
# resamples at once. A class without a positive tile in a resample gets NaN there.


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def class_f1(scores, y, weights) -> np.ndarray:
    """(B, C) F1 per class for single-label tasks; the highest score is the prediction."""
    predicted = np.eye(y.shape[1])[scores.argmax(axis=1)]
    positives = weights @ y
    f1 = 2 * (weights @ (predicted * y)) / np.maximum(positives + weights @ predicted, 1)
    return np.where(positives > 0, f1, np.nan)


def class_ap(scores, y, weights) -> np.ndarray:
    """(B, C) average precision per class, for multi-label tasks."""
    out = np.empty((len(weights), y.shape[1]))
    for c in range(y.shape[1]):
        order = np.argsort(-scores[:, c], kind="stable")
        w = weights[:, order]
        hits = w * y[order, c]
        precision = np.cumsum(hits, axis=1) / np.maximum(np.cumsum(w, axis=1), 1)
        out[:, c] = _ratio((hits * precision).sum(axis=1), hits.sum(axis=1))
    return out


def accuracy(scores, y, weights) -> np.ndarray:
    """(B, 1)"""
    correct = scores.argmax(axis=1) == y.argmax(axis=1)
    return (weights @ correct / weights.sum(axis=1))[:, None]


def mean_ap(scores, y, weights) -> np.ndarray:
    """(B, 1) mean over the classes that have a positive tile."""
    return np.nanmean(class_ap(scores, y, weights), axis=1, keepdims=True)


def bootstrap_difference(metric: Callable, scores_a, scores_b, y, n: int = 1000, seed: int = 0) -> dict:
    """metric(B) - metric(A) in points, with a 95% interval from n resamples of the tiles.

    Both models are scored on the same resampled tiles, so what makes a tile hard for both cancels out.
    Returns {"diff", "low", "high"}, one value per column of the metric.
    """
    tiles = len(y)
    weights = np.random.default_rng(seed).multinomial(tiles, np.full(tiles, 1 / tiles), size=n).astype(np.float64)
    ones = np.ones((1, tiles))
    differences = 100 * (metric(scores_b, y, weights) - metric(scores_a, y, weights))
    low, high = np.nanpercentile(differences, [2.5, 97.5], axis=0)
    return {"diff": 100 * (metric(scores_b, y, ones) - metric(scores_a, y, ones))[0], "low": low, "high": high}


def class_owner(valid: dict, test_diff) -> list[str]:
    """Per class "B" or "A" if that model is better: the valid interval excludes 0 and test has the same sign."""
    owners = []
    for low, high, test in zip(valid["low"], valid["high"], test_diff):
        owners.append("B" if low > 0 and test > 0 else "A" if high < 0 and test < 0 else "")
    return owners


def error_overlap(correct_a, correct_b) -> dict[str, float]:
    """Percent of the decisions that both models, only one of them, or neither get right."""
    a, b = np.asarray(correct_a, dtype=bool), np.asarray(correct_b, dtype=bool)
    parts = {"both": a & b, "only_a": a & ~b, "only_b": ~a & b, "neither": ~a & ~b}
    return {name: float(100 * part.sum() / len(a)) for name, part in parts.items()}


def best_threshold(model: Ridge) -> float:
    """The score threshold with the highest micro-F1 on the held-out part of train, for multi-label tasks."""
    grid = np.linspace(0.05, 0.95, 19)
    return float(grid[np.argmax([micro_f1(model.holdout_scores >= t, model.holdout_y) for t in grid])])
