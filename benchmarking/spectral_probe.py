"""Spectral-content probe: how well can frozen features predict statistics of the extra Sentinel-2 bands?

Targets are computed from a model input x of shape (B, 3 + 9, H, W) as benchmarking.data_s2.GeoBenchS2
gives it: the mean of each z-scored extra band, then three indices, per tile or per patch. Because the
extra bands correlate with RGB, the targets can be residualised: the part a linear model of RGB
statistics explains is taken out, and what is left is information RGB statistics do not carry.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from benchmarking.data import SAT_MEAN, SAT_STD
from finetuning.data import EXTRA_BANDS, RGB_GAIN, S2_REFLECTANCE_SCALE

# (name, band a, band b): the index is (a - b) / (a + b) on reflectance.
INDICES = (("NDVI", "B8", "B4"), ("NDMI", "B8A", "B11"), ("NBR", "B8A", "B12"))
TARGET_NAMES = EXTRA_BANDS + tuple(name for name, _, _ in INDICES)
RIDGE_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def zero_extra_bands(x: Tensor) -> Tensor:
    """A copy of x with the extra bands set to zero, their mean after z-scoring. RGB is unchanged."""
    x = x.clone()
    x[:, 3:] = 0
    return x


def _with_indices(extra_mean_z: Tensor, red_mean: Tensor, extra_mean, extra_std) -> Tensor:
    """(..., 9) means of the z-scored extra bands and (...) mean of the normalised red channel ->
    (..., 12): the 9 means, then INDICES computed from the mean reflectances."""
    mean = torch.as_tensor(np.asarray(extra_mean), dtype=extra_mean_z.dtype)
    std = torch.as_tensor(np.asarray(extra_std), dtype=extra_mean_z.dtype)
    reflectance = {band: (extra_mean_z[..., k] * std[k] + mean[k]) / S2_REFLECTANCE_SCALE for k, band in enumerate(EXTRA_BANDS)}
    # Red comes from the RGB preprocessing, which clips at reflectance 1 / RGB_GAIN.
    reflectance["B4"] = (red_mean * SAT_STD[0] + SAT_MEAN[0]) / RGB_GAIN
    indices = []
    for _, a, b in INDICES:
        total = (reflectance[a] + reflectance[b]).clamp(min=1e-3)  # dark or no-data areas
        indices.append(((reflectance[a] - reflectance[b]) / total).clamp(-1, 1))
    return torch.cat([extra_mean_z, torch.stack(indices, dim=-1)], dim=-1)


def tile_targets(x: Tensor, extra_mean, extra_std) -> Tensor:
    """(B, 12) targets per tile, in TARGET_NAMES order."""
    x = x.float().cpu()
    return _with_indices(x[:, 3:].mean(dim=(2, 3)), x[:, 0].mean(dim=(1, 2)), extra_mean, extra_std)


def patch_targets(x: Tensor, extra_mean, extra_std, patch: int = 16) -> Tensor:
    """(B, h, w, 12) targets per patch of `patch` x `patch` pixels, in TARGET_NAMES order."""
    pooled = F.avg_pool2d(x.float().cpu(), patch).permute(0, 2, 3, 1)  # (B, h, w, 12 channels)
    return _with_indices(pooled[..., 3:], pooled[..., 0], extra_mean, extra_std)


def rgb_stats_tile(x: Tensor) -> Tensor:
    """(B, 6): mean, then std, of the three RGB channels of each tile."""
    rgb = x[:, :3].float().cpu()
    return torch.cat([rgb.mean(dim=(2, 3)), rgb.std(dim=(2, 3))], dim=1)


def rgb_stats_patch(x: Tensor, patch: int = 16) -> Tensor:
    """(B, h, w, 3): mean of the three RGB channels in each patch."""
    return F.avg_pool2d(x[:, :3].float().cpu(), patch).permute(0, 2, 3, 1)


def _r2(prediction: np.ndarray, y: np.ndarray) -> np.ndarray:
    """R² per column; the reference is the column mean of y itself."""
    sse = ((y - prediction) ** 2).sum(axis=0)
    sst = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    return 1 - sse / np.maximum(sst, 1e-12)


def residualise(rgb_train, y_train, rgb_other, y_other) -> tuple[np.ndarray, np.ndarray]:
    """Fit y = rgb @ w + b by least squares on the train rows; return what is left of y_other after
    the fit's prediction is subtracted, and the fit's R² per target on the `other` rows."""
    def design(rgb):
        rgb = np.asarray(rgb, dtype=np.float64)
        return np.concatenate([rgb, np.ones((len(rgb), 1))], axis=1)

    weights, *_ = np.linalg.lstsq(design(rgb_train), np.asarray(y_train, dtype=np.float64), rcond=None)
    prediction = design(rgb_other) @ weights
    y_other = np.asarray(y_other, dtype=np.float64)
    return y_other - prediction, _r2(prediction, y_other)


def ridge_r2(x_train, y_train, x_val, y_val, x_test, y_test, alphas=RIDGE_ALPHAS) -> dict:
    """Ridge regression from features to targets; R² per target on the test rows.

    Features are standardised with the train statistics. The ridge strength is alpha times the number
    of train rows, and is picked per target on the validation rows.
    Returns {"r2": (T,), "alpha": (T,), "val_r2": (T,)}.
    """
    x_train = np.asarray(x_train, dtype=np.float64)
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    std[std < 1e-8] = 1.0
    x_train = (x_train - mean) / std
    x_val = (np.asarray(x_val, dtype=np.float64) - mean) / std
    x_test = (np.asarray(x_test, dtype=np.float64) - mean) / std
    y_train, y_val, y_test = (np.asarray(y, dtype=np.float64) for y in (y_train, y_val, y_test))
    y_mean = y_train.mean(axis=0)

    # One eigen-decomposition of X'X serves every alpha.
    eigenvalues, eigenvectors = np.linalg.eigh(x_train.T @ x_train)
    projected = eigenvectors.T @ (x_train.T @ (y_train - y_mean))  # (D, T)

    n_targets = y_train.shape[1]
    best_val = np.full(n_targets, -np.inf)
    best_test, best_alpha = np.zeros(n_targets), np.zeros(n_targets)
    for alpha in alphas:
        weights = eigenvectors @ (projected / (eigenvalues[:, None] + alpha * len(x_train)))
        val = _r2(x_val @ weights + y_mean, y_val)
        test = _r2(x_test @ weights + y_mean, y_test)
        better = val > best_val
        best_val[better], best_test[better], best_alpha[better] = val[better], test[better], alpha
    return {"r2": best_test, "alpha": best_alpha, "val_r2": best_val}
