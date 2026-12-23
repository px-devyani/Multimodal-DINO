"""Sentinel-2 segmentation with frozen DINOv3 and Panopticon: samples, patch tokens, linear head and scores.

Both models are run so that they give the same 16 x 16 patch grid over a 256 px tile: DINOv3 at 256 px with
patches of 16, Panopticon at 224 px with patches of 14. What the files hold: docs/research/geobench-s2-bands.md.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

from benchmarking.data import SAT_MEAN, SAT_STD
from benchmarking.panopticon import BAND_ORDER, S2_WAVELENGTHS_NM
from finetuning.data import EXTRA_BANDS, NO_DATA, RGB_BANDS, S2_REFLECTANCE_SCALE, rgb_to_unit

IGNORE = 255  # pixels without a label
DINO_SIZE, PANOPTICON_SIZE = 256, 224

# Per task: the factor that brings stored values to reflectance x 10,000, and the storage index of each band.
SEG_LAYOUTS = {
    # 8-bit values, read as reflectance x 255. That scale is inferred from the values, not documented.
    "m-SA-crop-type": (
        S2_REFLECTANCE_SCALE / 255,
        {"B1": 0, "B2": 1, "B3": 2, "B4": 3, "B5": 4, "B6": 5, "B7": 6, "B8": 7, "B8A": 8, "B9": 9,
         "B11": 10, "B12": 11},
    ),
}
# Stored label 0 is "No Data" and becomes IGNORE; stored label k is class k - 1.
CLASS_NAMES = {
    "m-SA-crop-type": (
        "Lucerne/medics", "Planted pastures", "Fallow", "Wine grapes", "Weeds", "Small grain grazing", "Wheat",
        "Canola", "Rooibos",
    ),
}
BAND_SETS = {"all": BAND_ORDER, "rgb": RGB_BANDS, "nonrgb": EXTRA_BANDS, "fixedrgb": RGB_BANDS}


# --- samples ----------------------------------------------------------------


def raw_bands(sample, task: str, bands=BAND_ORDER) -> np.ndarray:
    """The bands of one sample as reflectance x 10,000: float32 (C, H, W)."""
    scale, index = SEG_LAYOUTS[task]
    return np.stack([np.asarray(sample.bands[index[band]].data, dtype=np.float32) * scale for band in bands])


def place_of(sample_name: str) -> str:
    """A place appears once per date, as <place>_<date number>. Tiles of one place are not independent."""
    return sample_name.rsplit("_", 1)[0]


def load_or_compute_band_stats(path: Path, get_train_split, task: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of every band, in BAND_ORDER, over all pixels of the train split; cached as JSON."""
    path = Path(path)
    if not path.is_file():
        dataset = get_train_split()
        total = squares = pixels = 0
        for i in range(len(dataset)):
            x = raw_bands(dataset[i], task).astype(np.float64)
            total, squares = total + x.sum(axis=(1, 2)), squares + (x**2).sum(axis=(1, 2))
            pixels += x.shape[1] * x.shape[2]
        mean = total / pixels
        std = np.sqrt(squares / pixels - mean**2)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"bands": list(BAND_ORDER), "mean": mean.tolist(), "std": std.tolist()}, indent=2))
    saved = json.loads(path.read_text())
    return np.array(saved["mean"]), np.array(saved["std"])


class SegmentationTiles(Dataset):
    """Wrap a geobench segmentation dataset of one of the SEG_LAYOUTS tasks.

    Returns (image (C, size, size), mask uint8 (H, W) at the stored resolution, place). bands is one of BAND_SETS.
    "fixedrgb" is DINOv3's input: RGB on the fixed scale of the finetuning. The others are Panopticon's: every band
    z-scored with mean and std, which always hold one value for each band of BAND_ORDER. chn_ids: wavelengths in nm.
    """

    def __init__(
        self, geobench_dataset, task: str, mean=None, std=None, size: int = PANOPTICON_SIZE, bands: str = "all"
    ):
        self.ds, self.task, self.size = geobench_dataset, task, size
        self.fixed_rgb = bands == "fixedrgb"
        self.bands = BAND_SETS[bands]
        if not self.fixed_rgb:
            keep = [BAND_ORDER.index(band) for band in self.bands]
            self.mean = np.asarray(mean, dtype=np.float32)[keep, None, None]
            self.std = np.asarray(std, dtype=np.float32)[keep, None, None]
        self.chn_ids = torch.tensor([S2_WAVELENGTHS_NM[band] for band in self.bands], dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        sample = self.ds[i]
        raw = raw_bands(sample, self.task, self.bands)
        if self.fixed_rgb:
            x = (rgb_to_unit(raw) - np.float32(SAT_MEAN)[:, None, None]) / np.float32(SAT_STD)[:, None, None]
        else:
            x = (raw - self.mean) / self.std
            x[raw == NO_DATA] = 0.0  # the band's mean, as in classification
        x = F.interpolate(
            torch.from_numpy(x)[None], size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False
        )[0]

        stored = np.asarray(sample.label.data)
        mask = np.where(stored == 0, IGNORE, stored - 1).astype(np.uint8)
        return x, torch.from_numpy(mask), place_of(sample.sample_name)


# --- patch tokens -----------------------------------------------------------


def _grid(tokens: torch.Tensor) -> torch.Tensor:
    """(B, N, D) tokens, row by row, -> (B, side, side, D)."""
    side = round(tokens.shape[1] ** 0.5)
    return tokens.reshape(len(tokens), side, side, tokens.shape[2])


@torch.inference_mode()
def dino_tokens(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    return _grid(model.forward_features(images)["x_norm_patchtokens"])


@torch.inference_mode()
def panopticon_tokens(model: torch.nn.Module, images: torch.Tensor, chn_ids: torch.Tensor) -> torch.Tensor:
    # repeat, not expand: the model changes the wavelengths in place (see benchmarking.panopticon).
    x = {"imgs": images, "chn_ids": chn_ids.to(images.device).repeat(len(images), 1)}
    ((patch_tokens, _),) = model.get_intermediate_layers(x, n=1, return_class_token=True)
    return _grid(patch_tokens)


# --- linear head ------------------------------------------------------------


@dataclass
class Head:
    """One linear layer on z-scored tokens; its 16 x 16 scores are upsampled bilinearly to the mask."""

    mean: torch.Tensor
    std: torch.Tensor
    weights: torch.Tensor  # (D, C)
    bias: torch.Tensor  # (C,)

    def logits(self, tokens: torch.Tensor, size: int) -> torch.Tensor:
        """(B, C, size, size)"""
        scores = (tokens.float() - self.mean) / self.std @ self.weights + self.bias
        return F.interpolate(scores.permute(0, 3, 1, 2), size=(size, size), mode="bilinear", align_corners=False)


def train_head(tokens, masks, n_classes: int, lr: float, weight_decay: float, epochs: int, seed: int) -> Head:
    """tokens (N, h, w, D) and masks (N, H, W) on one device. Pixel-wise cross-entropy, AdamW, cosine schedule."""
    # Block by block: a float32 copy of all tokens at once would be large.
    stats = [torch.std_mean(block.float(), dim=0) for block in tokens.flatten(0, 2).split(256, dim=1)]
    std, mean = (torch.cat(parts) for parts in zip(*stats))
    head = Head(
        mean,
        std.clamp_min(1e-6),
        torch.zeros(tokens.shape[-1], n_classes, device=tokens.device, requires_grad=True),
        torch.zeros(n_classes, device=tokens.device, requires_grad=True),
    )
    batch = 64
    steps = epochs * -(-len(tokens) // batch)
    optimiser = torch.optim.AdamW([head.weights, head.bias], lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=steps)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for rows in torch.randperm(len(tokens), generator=rng).to(tokens.device).split(batch):
            target = masks[rows].long()
            loss = F.cross_entropy(head.logits(tokens[rows], target.shape[-1]), target, ignore_index=IGNORE)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    head.weights, head.bias = head.weights.detach(), head.bias.detach()
    return head


@torch.inference_mode()
def predict_masks(head: Head, tokens, size: int) -> torch.Tensor:
    """(N, size, size) uint8 class per pixel."""
    return torch.cat([head.logits(part, size).argmax(1).to(torch.uint8) for part in tokens.split(64)])


def holdout_places(places, seed: int, share: float = 0.2) -> np.ndarray:
    """(N,) True for the tiles of a random share of the places, to pick the head's settings on."""
    names = np.unique(places)
    chosen = np.random.default_rng(seed).permutation(names)[: max(1, round(share * len(names)))]
    return np.isin(places, chosen)


# --- groups of pixels -------------------------------------------------------


def boundary_band(mask, width: int = 3) -> np.ndarray:
    """(N, H, W) True where a pixel with another value lies within width pixels. Unlabelled ground counts as
    another value: the edge of a labelled field is a real edge. The edge of the tile is not."""
    x = torch.from_numpy(np.asarray(mask)).float()[:, None]
    highest = F.max_pool2d(x, 2 * width + 1, stride=1, padding=width)
    lowest = -F.max_pool2d(-x, 2 * width + 1, stride=1, padding=width)
    return (highest != lowest)[:, 0].numpy()


def area_sizes(mask) -> np.ndarray:
    """(N, H, W) for each labelled pixel the number of pixels of its connected one-class area, else 0."""
    out = np.zeros(mask.shape, dtype=np.int32)
    for i, tile in enumerate(mask):
        for c in np.unique(tile[tile != IGNORE]):
            areas, _ = ndimage.label(tile == c)
            inside = areas > 0
            out[i][inside] = np.bincount(areas.ravel())[areas[inside]]
    return out


def pixel_groups(mask) -> dict[str, np.ndarray]:
    """Boundary and interior, and areas by size in patches of 256 pixels (2.56 ha). Each split covers all
    labelled pixels once."""
    labelled, boundary, size = mask != IGNORE, boundary_band(mask), area_sizes(mask)
    return {
        "boundary": labelled & boundary,
        "interior": labelled & ~boundary,
        "size <1 patch": labelled & (size < 256),
        "size 1-4 patches": labelled & (size >= 256) & (size < 1024),
        "size 4-16 patches": labelled & (size >= 1024) & (size < 4096),
        "size >16 patches": labelled & (size >= 4096),
    }


# --- IoU --------------------------------------------------------------------


def confusion_matrix(pred, mask, n_classes: int) -> np.ndarray:
    """(n_classes, n_classes) pixel counts, rows the true class, columns the predicted one. IGNORE is left out."""
    return tile_confusions(np.asarray(pred)[None], np.asarray(mask)[None], n_classes)[0]


def tile_confusions(pred, mask, n_classes: int, chosen=None) -> np.ndarray:
    """(N, n_classes, n_classes): the confusion matrix of each tile, over the chosen pixels only if given."""
    counted = mask != IGNORE if chosen is None else (mask != IGNORE) & chosen
    tile = np.nonzero(counted)[0]
    cells = (tile * n_classes + mask[counted]) * n_classes + pred[counted]
    return np.bincount(cells, minlength=len(mask) * n_classes**2).reshape(len(mask), n_classes, n_classes)


def iou_per_class(confusion) -> np.ndarray:
    """(..., C, C) -> (..., C). NaN for a class that is neither in the truth nor predicted."""
    hits = np.diagonal(confusion, axis1=-2, axis2=-1).astype(np.float64)
    union = confusion.sum(axis=-2) + confusion.sum(axis=-1) - hits
    return np.divide(hits, union, out=np.full_like(hits, np.nan), where=union > 0)


def mean_iou(confusion):
    return np.nanmean(iou_per_class(confusion), axis=-1)


# --- differences between two models -----------------------------------------


def _place_weights(places, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(index of the place of each tile, (n + 1, P) how often each place counts). Row 0 counts each place once."""
    names, index = np.unique(places, return_inverse=True)
    draws = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=n)
    return index, np.concatenate([np.ones((1, len(names)), dtype=draws.dtype), draws]).astype(np.float64)


def _per_place(values, index, n_places: int) -> np.ndarray:
    """Sum (N, ...) over the tiles of each place."""
    out = np.zeros((n_places, *values.shape[1:]))
    np.add.at(out, index, values)
    return out


def _interval(differences) -> dict:
    """Row 0 is the difference itself, the other rows are the resamples."""
    low, high = np.nanpercentile(differences[1:], [2.5, 97.5], axis=0)
    return {"diff": differences[0], "low": low, "high": high}


def bootstrap_iou(confusions_a, confusions_b, places, n: int = 1000, seed: int = 0) -> dict:
    """IoU of B minus A in points, averaged over the seeds, with a 95% interval from n resamples of the places.

    confusions: (seeds, N, C, C). Tiles of one place are the same fields on other dates, so whole places are drawn.
    Returns {"miou": {"diff", "low", "high"}, "iou": the same with one value per class}.
    """
    index, weights = _place_weights(places, n, seed)

    def score(confusions):
        per_seed = [np.tensordot(weights, _per_place(c, index, weights.shape[1]), axes=1) for c in confusions]
        iou = np.stack([iou_per_class(c) for c in per_seed])  # (seeds, n + 1, C)
        return np.nanmean(iou, axis=2).mean(axis=0), iou.mean(axis=0)

    (miou_a, iou_a), (miou_b, iou_b) = score(confusions_a), score(confusions_b)
    return {"miou": _interval(100 * (miou_b - miou_a)), "iou": _interval(100 * (iou_b - iou_a))}


def bootstrap_r2(prediction_a, prediction_b, y, places, n: int = 1000, seed: int = 0) -> dict:
    """R² per target of A and of B, and B minus A with a 95% interval over places. All inputs (N, patches, T)."""
    index, weights = _place_weights(places, n, seed)

    def total(values):  # (N, patches, T) -> (n + 1, T)
        return weights @ _per_place(values.sum(axis=1), index, weights.shape[1])

    count = weights @ np.bincount(index, minlength=weights.shape[1])[:, None] * y.shape[1]
    variance = total(y**2) - total(y) ** 2 / count
    a, b = (1 - total((y - p) ** 2) / variance for p in (prediction_a, prediction_b))
    return {"a": a[0], "b": b[0], **_interval(b - a)}


# --- spectral content of a patch --------------------------------------------


def patch_targets(geobench_dataset, task: str, workers: int = 4) -> tuple[np.ndarray, list[str]]:
    """(N, 256, T) mean reflectance x 10,000 of every band over each 16 x 16 pixel patch, and two indices of
    these means: NDVI (greenness) and NDMI (moisture). Patches row by row, like the tokens."""
    zeros, ones = np.zeros(len(BAND_ORDER)), np.ones(len(BAND_ORDER))
    tiles = SegmentationTiles(geobench_dataset, task, zeros, ones, size=DINO_SIZE)  # stored size: no resizing
    means = [F.avg_pool2d(x, 16).flatten(2) for x, _, _ in DataLoader(tiles, batch_size=32, num_workers=workers)]
    bands = torch.cat(means).permute(0, 2, 1).numpy().astype(np.float64)
    b4, b8, b8a, b11 = (bands[..., BAND_ORDER.index(band)] for band in ("B4", "B8", "B8A", "B11"))
    ndvi, ndmi = (b8 - b4) / np.maximum(b8 + b4, 1), (b8a - b11) / np.maximum(b8a + b11, 1)
    return np.concatenate([bands, ndvi[..., None], ndmi[..., None]], axis=2), [*BAND_ORDER, "NDVI", "NDMI"]
