"""Sentinel-2, Landsat 8 and aerial input for the Panopticon foundation model (github.com/Panopticon-FM/panopticon).

Panopticon takes any set of channels, each with its wavelength in nm ("chn_ids"), and expects every channel
z-scored. So a task gets only the bands it really has: no zero-filled channels as in benchmarking.data_s2.

The model itself comes from torch.hub, which downloads and runs the code of the Panopticon repository.
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from benchmarking.data_s2 import MULTILABEL_TASKS, S2_LAYOUTS
from finetuning.data import EXTRA_BANDS, NO_DATA, RGB_BANDS

BAND_ORDER = RGB_BANDS + EXTRA_BANDS  # the order of benchmarking.data_s2, without the bands a task lacks

# Central wavelengths in nm: the gaussian.mu values of Panopticon's evaluation code
# (geobreeze, datasets/metadata/sensors/sentinel2.yaml), rounded to 0.01 nm.
S2_WAVELENGTHS_NM = {
    "B1": 442.92, "B2": 493.00, "B3": 559.60, "B4": 664.63, "B5": 704.01, "B6": 740.55, "B7": 782.42,
    "B8": 827.54, "B8A": 864.78, "B9": 945.03, "B11": 1613.86, "B12": 2203.62,
}

# Tasks of other sensors, all 8-bit: storage index and wavelength in nm of each channel, in the order Panopticon gets
# them. Wavelengths as in Panopticon's evaluation code: landsat8.yaml, and for the unknown aerial camera of m-pv4ger
# those of Sentinel-2.
OTHER_LAYOUTS = {
    "m-forestnet": {
        "red": (0, 654.29), "green": (1, 560.99), "blue": (2, 482.63),
        "nir": (3, 864.61), "swir1": (4, 1608.75), "swir2": (5, 2203.50),
    },
    "m-pv4ger": {
        "red": (0, S2_WAVELENGTHS_NM["B4"]),
        "green": (1, S2_WAVELENGTHS_NM["B3"]),
        "blue": (2, S2_WAVELENGTHS_NM["B2"]),
    },
}
PANOPTICON_TASKS = (*S2_LAYOUTS, *OTHER_LAYOUTS)

# The commit of the Panopticon repository that torch.hub downloads, so the code that runs cannot change unseen.
HUB_REPO = "Panopticon-FM/panopticon:24a229afb06a8a57a4c65b00ed615fad3b1fd82b"
PATCH_SIZE = 14
BAND_SUBSETS = ("all", "rgb", "nonrgb")


def task_bands(task: str, subset: str = "all") -> tuple[str, ...]:
    """The bands the task stores, RGB first: all of them, only RGB, or all but RGB."""
    if subset not in BAND_SUBSETS:
        raise ValueError(f"Unknown band subset {subset!r}; known: {BAND_SUBSETS}")
    if task in OTHER_LAYOUTS:
        names = tuple(OTHER_LAYOUTS[task])
        bands = {"all": names, "rgb": names[:3], "nonrgb": names[3:]}[subset]
        if not bands:
            raise ValueError(f"{task} has no bands besides RGB")
        return bands
    if task not in S2_LAYOUTS:
        raise ValueError(f"No Sentinel-2 band layout for task {task!r} (nor another); known: {sorted(PANOPTICON_TASKS)}")
    wanted = {"all": BAND_ORDER, "rgb": RGB_BANDS, "nonrgb": EXTRA_BANDS}[subset]
    return tuple(band for band in wanted if band in S2_LAYOUTS[task][1])


def raw_bands(sample, task: str, subset: str = "all") -> np.ndarray:
    """The task's bands of one sample: float32 (C, H, W), in task_bands order. Sentinel-2 as reflectance x 10,000,
    the 8-bit images of OTHER_LAYOUTS as stored."""
    if task in OTHER_LAYOUTS:
        scale, index = 1.0, {band: position for band, (position, _) in OTHER_LAYOUTS[task].items()}
    else:
        scale, index = S2_LAYOUTS[task]
    bands = task_bands(task, subset)
    return np.stack([np.asarray(sample.bands[index[band]].data, dtype=np.float32) * scale for band in bands])


def compute_band_stats(dataset, task: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of each band over all pixels of all tiles, as Panopticon's GEO-Bench evaluation uses them."""
    total = squares = pixels = 0
    for i in range(len(dataset)):
        x = raw_bands(dataset[i], task).astype(np.float64)
        total = total + x.sum(axis=(1, 2))
        squares = squares + (x**2).sum(axis=(1, 2))
        pixels += x.shape[1] * x.shape[2]
    mean = total / pixels
    return mean, np.sqrt(squares / pixels - mean**2)


def load_or_compute_band_stats(path: Path, get_train_split: Callable, task: str) -> tuple[np.ndarray, np.ndarray]:
    """compute_band_stats of the task's train split, cached as JSON at `path`."""
    path = Path(path)
    if path.is_file():
        saved = json.loads(path.read_text())
        return np.array(saved["mean"]), np.array(saved["std"])
    mean, std = compute_band_stats(get_train_split(), task)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"bands": list(task_bands(task)), "mean": mean.tolist(), "std": std.tolist()}, indent=2))
    return mean, std


class GeoBenchS2Bands(Dataset):
    """Wrap a geobench dataset (or a benchmarking.data_gb2 one) of one of PANOPTICON_TASKS.

    Returns (tensor (C, size, size), label) with C = len(task_bands(task, bands)). Each band is as in
    raw_bands, z-scored with mean and std. These always hold one value for every band of the task, in task_bands
    order, also when bands selects a subset. chn_ids holds the wavelengths of the returned channels.
    The label is an int, or for MULTILABEL_TASKS an int64 tensor of 0/1 per class.
    """

    def __init__(self, geobench_dataset, task: str, mean, std, size: int = 224, bands: str = "all"):
        every_band = task_bands(task)
        self.subset = bands
        self.bands = task_bands(task, bands)
        self.ds = geobench_dataset
        self.task = task
        self.multilabel = task in MULTILABEL_TASKS
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        if len(self.mean) != len(every_band) or len(self.std) != len(every_band):
            raise ValueError(f"{task} has {len(every_band)} bands, got {len(self.mean)} means and {len(self.std)} stds")
        keep = [every_band.index(band) for band in self.bands]
        self.mean, self.std = self.mean[keep], self.std[keep]
        self.size = size
        nm = S2_WAVELENGTHS_NM
        if task in OTHER_LAYOUTS:
            nm = {band: wavelength for band, (_, wavelength) in OTHER_LAYOUTS[task].items()}
        self.chn_ids = torch.tensor([nm[band] for band in self.bands], dtype=torch.float32)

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

        raw = raw_bands(sample, self.task, self.subset)
        x = (raw - self.mean[:, None, None]) / self.std[:, None, None]
        if self.task in S2_LAYOUTS:  # in an 8-bit image 0 is just a dark pixel
            x[raw == NO_DATA] = 0.0  # the band's mean, as benchmarking.data_s2 does for its extra bands

        x = torch.from_numpy(x).unsqueeze(0)
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        return x[0], label


def load_panopticon(device: str = "cpu") -> torch.nn.Module:
    """The pretrained Panopticon ViT-B/14, frozen. The first call downloads its code and weights."""
    # skip_validation: torch.hub would otherwise ask GitHub whether the commit is a branch or tag, which it is not.
    model = torch.hub.load(HUB_REPO, "panopticon_vitb14", trust_repo=True, skip_validation=True)
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def panopticon_extract(model: torch.nn.Module, images: torch.Tensor, chn_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Like misc.backbone.extract: the normalised CLS token and the mean patch token of the last block, (B, D).

    chn_ids: the wavelength in nm of each channel of images, (C,). Every image of the batch has the same bands.
    """
    # repeat, not expand: the model floor-divides the wavelengths it is given in place, so it must get a copy.
    x = {"imgs": images, "chn_ids": chn_ids.to(images.device).repeat(len(images), 1)}
    ((patch_tokens, cls_token),) = model.get_intermediate_layers(x, n=1, return_class_token=True)
    return {"cls": cls_token, "patch_mean": patch_tokens.mean(dim=1)}
