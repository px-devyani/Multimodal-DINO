"""Edges between classes from a frozen model: its tokens, a small trained head, and edges for unseen tiles.

Tiles are enlarged to INPUT_SIZE before DINOv3, so that a token covers few stored pixels: 4 for a 128 px tile, 8 for a
256 px tile. The head brings its tokens back to the stored size. DINOv3 itself is never trained.

The Sentinel-2 ResNet-50 (benchmarking.resnet) can take the place of DINOv3. It sees all bands, and its stages are brought
to the same grid, so that everything after the tokens is the same for both.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset

from benchmarking.data import RGB_NORMS
from benchmarking.dataset_specs import DATASETS
from benchmarking.edges import average_precision
from benchmarking.resnet import RESNET_BANDS
from benchmarking.segmentation import holdout_places, raw_bands
from finetuning.data import S2_REFLECTANCE_SCALE, rgb_to_unit

INPUT_SIZE = 512
LEARNING_RATES = (3e-4, 1e-3, 3e-3)
FOLDS = 5
STATS_TILES = 256  # tiles used for the mean and std of the tokens


# --- input and tokens -------------------------------------------------------


class EdgeTiles(Dataset):
    """Wrap a segmentation dataset that DATASETS describes. Returns the model's input (C, size, size), the RGB in 0..1 and
    the mask at the stored size, and the place.

    model "dinov3": RGB, normalised with `norm`. "resnet50": the 13 RESNET_BANDS as reflectance in 0..1; a band the dataset
    lacks is 0, as in benchmarking.resnet."""

    def __init__(self, dataset, task: str, size: int = INPUT_SIZE, norm: str = "sat", model: str = "dinov3"):
        self.ds, self.task, self.size, self.spec = dataset, task, size, DATASETS[task]
        self.model = model
        self.mean, self.std = (np.asarray(v, dtype=np.float32)[:, None, None] for v in RGB_NORMS[norm])

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        sample = self.ds[i]
        rgb = rgb_to_unit(raw_bands(sample, self.task, self.spec.rgb))
        x = self._all_bands(sample) if self.model == "resnet50" else (rgb - self.mean) / self.std
        image = F.interpolate(
            torch.from_numpy(x)[None], size=(self.size, self.size), mode="bilinear",
            antialias=True, align_corners=False,
        )[0]
        mask = self.spec.to_classes(np.asarray(sample.label.data))
        return image, torch.from_numpy(rgb), torch.from_numpy(mask), self.spec.place_of(sample.sample_name)

    def _all_bands(self, sample) -> np.ndarray:
        reflectance = (raw_bands(sample, self.task) / S2_REFLECTANCE_SCALE).clip(0, 1)
        x = np.zeros((len(RESNET_BANDS), *reflectance.shape[1:]), dtype=np.float32)
        x[[RESNET_BANDS.index(band) for band in self.spec.names]] = reflectance
        return x


def four_blocks(depth: int) -> list[int]:
    """Numbers, from 0, of the blocks at a quarter, half, three quarters and the end of the model."""
    return [depth * quarter // 4 - 1 for quarter in (1, 2, 3, 4)]


@torch.inference_mode()
def block_tokens(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """(B, side, side, 4 * D): the patch tokens of four blocks side by side, each after the model's last norm."""
    tokens = torch.cat(model.get_intermediate_layers(images, n=four_blocks(len(model.blocks))), dim=2)
    side = round(tokens.shape[1] ** 0.5)
    return tokens.reshape(len(tokens), side, side, tokens.shape[2])


@torch.inference_mode()
def resnet_tokens(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """(B, side, side, 3840): the ResNet's four stages side by side on DINOv3's grid, one cell per 16 x 16 input pixels.

    Stages 1 and 2 are finer and are averaged down, stage 3 fits, stage 4 is coarser and is enlarged.
    """
    side = images.shape[-1] // 16
    x = model.maxpool(model.relu(model.bn1(model.conv1(images))))
    stages = []
    for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
        x = stage(x)
        if x.shape[-1] >= side:
            stages.append(F.avg_pool2d(x, x.shape[-1] // side))
        else:
            stages.append(F.interpolate(x, size=(side, side), mode="bilinear", align_corners=False))
    return torch.cat(stages, dim=1).permute(0, 2, 3, 1)


# --- head -------------------------------------------------------------------


class EdgeHead(nn.Module):
    """Tokens (B, side, side, D) -> edge score before the sigmoid (B, side * upsampling, side * upsampling)."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, upsampling: int, width: int = 128):
        super().__init__()
        doublings = upsampling.bit_length() - 1
        if upsampling != 2**doublings:
            raise ValueError(f"The upsampling must be a power of two, got {upsampling}")
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        layers = [nn.Conv2d(len(mean), width, 1), nn.GELU()]
        for _ in range(doublings):
            layers += [nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                       nn.Conv2d(width, width // 2, 3, padding=1), nn.GELU()]
            width //= 2
        self.layers = nn.Sequential(*layers, nn.Conv2d(width, 1, 1))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        z = (tokens.float() - self.mean) / self.std
        return self.layers(z.permute(0, 3, 1, 2))[:, 0]


def _new_head(tokens, rows: np.ndarray, upsampling: int, seed: int) -> EdgeHead:
    """An untrained head that z-scores tokens with the mean and std of (at most STATS_TILES of) the given tiles."""
    few = rows[np.unique(np.linspace(0, len(rows) - 1, STATS_TILES).round().astype(int))]
    x = np.asarray(tokens[few], dtype=np.float32).reshape(-1, tokens.shape[-1])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return EdgeHead(torch.from_numpy(x.mean(axis=0)), torch.from_numpy(x.std(axis=0).clip(1e-6)), upsampling)


def train_edge_heads(
    tokens, edge: np.ndarray, scored: np.ndarray, jobs, epochs: int, seed: int, device: str, batch: int = 16
) -> list[EdgeHead]:
    """One head per job (tiles to train on as (N,) booleans, learning rate). tokens: (N, side, side, D), may be on disk.

    All heads are trained in the same pass over the tokens, because reading these takes most of the time; each only gets
    the tiles of its job. Pixel-wise binary cross-entropy on the scored pixels, AdamW, cosine schedule.
    """
    steps = epochs * -(-len(tokens) // batch)
    heads, optimisers, schedules = [], [], []
    for chosen, lr in jobs:
        head = _new_head(tokens, np.flatnonzero(chosen), edge.shape[-1] // tokens.shape[1], seed).to(device)
        optimiser = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
        heads.append(head)
        optimisers.append(optimiser)
        schedules.append(torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=steps))

    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(tokens))
        for start in range(0, len(order), batch):
            rows = np.sort(order[start : start + batch])  # in the order on disk
            x = torch.from_numpy(np.asarray(tokens[rows])).to(device)
            target = torch.from_numpy(edge[rows]).to(device).float()
            counted = torch.from_numpy(scored[rows]).to(device).float()
            for (chosen, _), head, optimiser, schedule in zip(jobs, heads, optimisers, schedules):
                mine = torch.from_numpy(np.flatnonzero(chosen[rows])).to(device)
                if len(mine):
                    loss = F.binary_cross_entropy_with_logits(
                        head(x[mine]), target[mine], weight=counted[mine], reduction="sum")
                    optimiser.zero_grad()
                    (loss / counted[mine].sum().clamp_min(1)).backward()
                    optimiser.step()
                schedule.step()
    return [head.eval() for head in heads]


@torch.inference_mode()
def predict_edges(head: EdgeHead, tokens, device: str, rows: np.ndarray | None = None, batch: int = 16) -> np.ndarray:
    """(N, H, W) float16 probability of an edge, for all tiles or the given ones."""
    rows = np.arange(len(tokens)) if rows is None else rows
    parts = (torch.from_numpy(np.asarray(tokens[rows[i : i + batch]])) for i in range(0, len(rows), batch))
    return np.concatenate([head(x.to(device)).sigmoid().cpu().numpy().astype(np.float16) for x in parts])


# --- edges of unseen tiles --------------------------------------------------


def choose_lr(tokens, edge, scored, places, epochs: int, seed: int, device: str, batch: int = 16) -> tuple[float, dict]:
    """The learning rate with the highest average precision on 20% of the train places, and the score of each."""
    holdout = holdout_places(places, seed=0)
    heads = train_edge_heads(
        tokens, edge, scored, [(~holdout, lr) for lr in LEARNING_RATES], epochs, seed, device, batch)
    ap = {lr: average_precision(predict_edges(head, tokens, device, np.flatnonzero(holdout)), edge[holdout], scored[holdout])
          for lr, head in zip(LEARNING_RATES, heads)}
    return max(ap, key=ap.get), ap


def place_folds(places: np.ndarray, n: int, seed: int) -> np.ndarray:
    """(N,) the fold, 0 to n - 1, of each tile. Tiles of one place are in the same fold."""
    names, index = np.unique(places, return_inverse=True)
    return np.random.default_rng(seed).permutation(len(names))[index] % n


def cross_fitted_edges(
    tokens, edge, scored, places, lr: float, epochs: int, seed: int, device: str, batch: int = 16
) -> tuple[np.ndarray, EdgeHead]:
    """(edges of the train tiles, the head for other splits).

    The edges of a train tile come from a head trained without its place, so they are as good as those of a new tile.
    The returned head is trained on all train tiles.
    """
    fold = place_folds(places, FOLDS, seed)
    jobs = [(fold != k, lr) for k in range(FOLDS)] + [(np.ones(len(fold), dtype=bool), lr)]
    *fold_heads, full_head = train_edge_heads(tokens, edge, scored, jobs, epochs, seed, device, batch)
    out = np.zeros(edge.shape, dtype=np.float16)
    for k, head in enumerate(fold_heads):
        out[fold == k] = predict_edges(head, tokens, device, np.flatnonzero(fold == k))
    return out, full_head
