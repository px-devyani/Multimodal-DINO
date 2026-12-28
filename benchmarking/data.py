"""RGB view of GEO-Bench samples, preprocessed for the DINOv3 SAT-493M backbone."""

from collections.abc import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

# geobench resolves these to each sensor's full band names (e.g. "04 - Red" for Sentinel-2).
RGB_BANDS = ("red", "green", "blue")

# Normalization for SAT-493M weights (DINOv3 README).
SAT_MEAN = (0.430, 0.411, 0.296)
SAT_STD = (0.213, 0.156, 0.143)
# Normalization for the web (LVD-1689M) weights (DINOv3 README).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# --norm of the scripts: the RGB mean and std the backbone was trained with.
RGB_NORMS = {"sat": (SAT_MEAN, SAT_STD), "imagenet": (IMAGENET_MEAN, IMAGENET_STD)}


def sample_to_rgb(sample, band_names: Sequence[str] = RGB_BANDS) -> np.ndarray:
    """Return a geobench Sample's bands as a float32 (3, H, W) array in R, G, B order.

    m-eurosat and m-brick-kiln store wrong names for channels 5-12 (geo-bench issues #28/#29),
    but B02/B03/B04 are named correctly, so selecting by name is safe for RGB.
    """
    hwc, _ = sample.pack_to_3d(band_names=list(band_names))
    return np.ascontiguousarray(hwc.transpose(2, 0, 1), dtype=np.float32)


def compute_percentile_stats(
    images: Iterable[np.ndarray],
    low: float = 2,
    high: float = 98,
    max_pixels_per_image: int | None = 4096,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-band low/high percentiles over (C, H, W) images, e.g. the train split.

    Pixels are randomly subsampled per image to bound memory on large tasks.
    """
    rng = np.random.default_rng(seed)
    chunks = []
    for img in images:
        pixels = img.reshape(img.shape[0], -1)
        if max_pixels_per_image is not None and pixels.shape[1] > max_pixels_per_image:
            idx = rng.choice(pixels.shape[1], size=max_pixels_per_image, replace=False)
            pixels = pixels[:, idx]
        chunks.append(pixels)
    all_pixels = np.concatenate(chunks, axis=1)
    lo = np.percentile(all_pixels, low, axis=1)
    hi = np.percentile(all_pixels, high, axis=1)
    return lo, hi


def scale_to_unit(img: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Linearly map each band from [lo, hi] to [0, 1], clipping outside values."""
    lo = np.asarray(lo, dtype=np.float32)[:, None, None]
    hi = np.asarray(hi, dtype=np.float32)[:, None, None]
    span = np.maximum(hi - lo, 1e-6)  # constant bands would otherwise divide by zero
    return np.clip((img - lo) / span, 0.0, 1.0).astype(np.float32)


class GeoBenchRGB(Dataset):
    """Wrap a geobench dataset: RGB -> percentile scale -> resize -> SAT normalization.

    Returns (image tensor (3, size, size), int label). Classification only for now.
    """

    def __init__(self, geobench_dataset, lo: np.ndarray, hi: np.ndarray, size: int = 224):
        self.ds = geobench_dataset
        self.lo, self.hi = lo, hi
        self.size = size
        self.mean = torch.tensor(SAT_MEAN).view(3, 1, 1)
        self.std = torch.tensor(SAT_STD).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        sample = self.ds[i]
        if not isinstance(sample.label, (int, np.integer)):
            raise TypeError(f"Expected an integer class label, got {type(sample.label).__name__}")

        img = scale_to_unit(sample_to_rgb(sample), self.lo, self.hi)
        x = torch.from_numpy(img).unsqueeze(0)
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        x = (x[0] - self.mean) / self.std
        return x, int(sample.label)
