"""All-band view of GEO-Bench Sentinel-2 samples, preprocessed like the MMEarth finetuning data.

One item is (R, G, B, then finetuning.data.EXTRA_BANDS), with RGB on the fixed reflectance scale and the
extra bands z-scored, exactly as finetuning.data.MMEarthS2 does it. A band the task does not have is zero,
which is the band's mean after z-scoring.

Bands are picked by storage index, not by name: m-eurosat and m-brick-kiln store wrong band names
(geo-bench issues #28 and #29). The layouts and how they were checked: docs/research/geobench-s2-bands.md.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from benchmarking.data import SAT_MEAN, SAT_STD
from finetuning.data import EXTRA_BANDS, NO_DATA, RGB_BANDS, S2_REFLECTANCE_SCALE, rgb_to_unit

# Per task: the factor that brings stored values to reflectance x 10,000, and the storage index of each band.
S2_LAYOUTS = {
    # Source files end with B8A; index 9 is B10 (cirrus), which L2A does not have.
    "m-eurosat": (
        1.0,
        {"B1": 0, "B2": 1, "B3": 2, "B4": 3, "B5": 4, "B6": 5, "B7": 6, "B8": 7, "B9": 8, "B11": 10, "B12": 11, "B8A": 12},
    ),
    # No B6 and no B9; indices 10-12 are a 0-255 true-colour image, not bands.
    "m-brick-kiln": (
        1.0,
        {"B1": 0, "B2": 1, "B3": 2, "B4": 3, "B5": 4, "B7": 5, "B8A": 6, "B8": 7, "B11": 8, "B12": 9},
    ),
    # Indices 0-7 are Sentinel-1. No B1 and no B9. Stored as reflectance in 0..1.
    "m-so2sat": (
        float(S2_REFLECTANCE_SCALE),
        {"B2": 8, "B3": 9, "B4": 10, "B5": 11, "B6": 12, "B7": 13, "B8": 14, "B8A": 15, "B11": 16, "B12": 17},
    ),
    # L2A, so no B10: the 12 bands in order, named correctly.
    "m-bigearthnet": (
        1.0,
        {"B1": 0, "B2": 1, "B3": 2, "B4": 3, "B5": 4, "B6": 5, "B7": 6, "B8": 7, "B8A": 8, "B9": 9, "B11": 10, "B12": 11},
    ),
    # GEO-Bench-2's BigEarthNet V2 (benchmarking/data_gb2.py): the same 12 bands in the same order.
    "benv2": (
        1.0,
        {"B1": 0, "B2": 1, "B3": 2, "B4": 3, "B5": 4, "B6": 5, "B7": 6, "B8": 7, "B8A": 8, "B9": 9, "B11": 10, "B12": 11},
    ),
    # GEO-Bench-2's TreeSatAI: L2A, all 12 bands, in the order of its source archive.
    "treesatai": (
        1.0,
        {"B2": 0, "B3": 1, "B4": 2, "B8": 3, "B5": 4, "B6": 5, "B7": 6, "B8A": 7, "B11": 8, "B12": 9, "B1": 10, "B9": 11},
    ),
}

# Tasks whose label is a 0/1 vector with one entry per class, not one class index.
MULTILABEL_TASKS = frozenset({"m-bigearthnet", "benv2", "treesatai"})


class GeoBenchS2(Dataset):
    """Wrap a geobench dataset (or a benchmarking.data_gb2 one) of one of the S2_LAYOUTS tasks.

    Returns (tensor (3 + 9, size, size), label). The label is an int, or for MULTILABEL_TASKS an int64
    tensor of 0/1 per class. extra_mean and extra_std are MMEarth's statistics of EXTRA_BANDS, in that
    order (finetuning.data.extra_band_stats). rgb_mean and rgb_std normalise RGB: the SAT values the
    finetuning uses, unless the backbone was trained with others (the web weights: IMAGENET_MEAN/STD).
    """

    def __init__(
        self, geobench_dataset, task: str, extra_mean, extra_std, size: int = 224, rgb_mean=SAT_MEAN, rgb_std=SAT_STD
    ):
        if task not in S2_LAYOUTS:
            raise ValueError(f"No Sentinel-2 band layout for task {task!r}; known: {sorted(S2_LAYOUTS)}")
        self.ds = geobench_dataset
        self.scale, self.index = S2_LAYOUTS[task]
        self.multilabel = task in MULTILABEL_TASKS
        self.extra_mean = np.asarray(extra_mean, dtype=np.float32)
        self.extra_std = np.asarray(extra_std, dtype=np.float32)
        self.size = size
        self.rgb_mean = np.asarray(rgb_mean, dtype=np.float32)[:, None, None]
        self.rgb_std = np.asarray(rgb_std, dtype=np.float32)[:, None, None]

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int | torch.Tensor]:
        sample = self.ds[i]
        if self.multilabel:
            if not (isinstance(sample.label, np.ndarray) and sample.label.ndim == 1):
                raise TypeError(f"Expected a 0/1 label vector, got {type(sample.label).__name__}")
            label = torch.as_tensor(sample.label, dtype=torch.int64)
        elif isinstance(sample.label, (int, np.integer)):
            label = int(sample.label)
        else:
            raise TypeError(f"Expected an integer class label, got {type(sample.label).__name__}")

        def raw(band: str) -> np.ndarray:
            return np.asarray(sample.bands[self.index[band]].data, dtype=np.float32) * self.scale

        rgb = (rgb_to_unit(np.stack([raw(band) for band in RGB_BANDS])) - self.rgb_mean) / self.rgb_std

        extra = np.zeros((len(EXTRA_BANDS), *rgb.shape[1:]), dtype=np.float32)
        for channel, band in enumerate(EXTRA_BANDS):
            if band in self.index:  # a band the task does not have stays zero
                values = raw(band)
                extra[channel] = (values - self.extra_mean[channel]) / self.extra_std[channel]
                extra[channel][values == NO_DATA] = 0.0

        x = torch.from_numpy(np.concatenate([rgb, extra])).unsqueeze(0)
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        return x[0], label


class RGBOnly(Dataset):
    """The first three channels of another dataset's images: GeoBenchS2's RGB for a plain RGB backbone."""

    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        x, label = self.dataset[i]
        return x[:3], label


class ZeroExtraBands(Dataset):
    """Another dataset's images with every channel after RGB set to 0, which is a band's mean: the RGB-only input
    of a finetuned model, which always takes all channels."""

    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        x, label = self.dataset[i]
        x[3:] = 0
        return x, label
