"""Follow the teacher's features during finetuning: effective rank (collapse) and kNN accuracy (usefulness).

All numbers use the output of the last layer (x_norm_clstoken, x_norm_patchtokens) with all bands:
    erank_cls      effective rank of the CLS tokens of the MMEarth hold-out tiles
    erank_patch    the same for PATCHES_PER_TILE random patch tokens of each of those tiles
    erank_cls_knn  effective rank of the CLS tokens of the kNN task's train tiles
    <erank>_pct    each of these as a percentage of the largest value it can take
    knn_val_acc    kNN accuracy (0 to 1) on the kNN task's valid split, neighbours from its train split

Effective rank grows with the number of features, so it only compares between checks on the same tiles.
The kNN task's test split is never read.
"""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from benchmarking.data import RGB_NORMS
from benchmarking.data_s2 import MULTILABEL_TASKS, S2_LAYOUTS, GeoBenchS2
from benchmarking.probes import _knn_predict
from finetuning.data import MMEarthS2, extra_band_stats

KNN_TASKS = tuple(t for t in S2_LAYOUTS if t not in MULTILABEL_TASKS)  # accuracy needs one class per tile
KNN_SIZE = 224  # input size of the benchmark's kNN
PATCHES_PER_TILE = 16
BATCH_SIZE = 64


def effective_rank(z: Tensor) -> float:
    """exp(entropy of the normalised singular values) of the centred (N, D) features z.

    D when all directions are used equally, 1 when the features lie on a line, 0 when they are all the same.
    This is RankMe (Garrido et al. 2023) except for the centring, which removes the shared mean direction.
    """
    z = z.double()
    centred = z - z.mean(dim=0)
    # Identical features leave only rounding noise, which points everywhere and would look like a high rank.
    if centred.norm() <= 1e-6 * z.norm():
        return 0.0
    s = torch.linalg.svdvals(centred)
    p = s / s.sum()
    return torch.exp(torch.special.entr(p).sum()).item()


def erank_metrics(name: str, z: Tensor) -> dict[str, float]:
    """Effective rank of z and its percentage of the maximum, min(N - 1, D): centring uses up one of the N."""
    erank = effective_rank(z)
    return {name: erank, f"{name}_pct": 100 * erank / min(z.shape[0] - 1, z.shape[1])}


def knn_accuracy(x_train: Tensor, y_train: Tensor, x_val: Tensor, y_val: Tensor, k: int) -> float:
    n_classes = int(max(y_train.max(), y_val.max())) + 1
    return (_knn_predict(x_train, y_train, x_val, k, n_classes) == y_val).float().mean().item()


def find_knn_task(name: str, folder: str):
    """The GEO-Bench task `name` in `folder` (.../classification_v1.0)."""
    import geobench  # only needed for the kNN check

    for task in geobench.task_iterator(benchmark_name="classification_v1.0", benchmark_dir=folder):
        if task.dataset_name == name:
            return task
    raise ValueError(f"Task {name!r} not found in {folder}")


def load_tiles(
    geobench_dataset, task: str, extra_mean, extra_std, workers: int, norm: str = "sat"
) -> tuple[Tensor, Tensor]:
    """All tiles of a split as (N, 12, H, W) at their stored size, and their labels.

    Resizing to KNN_SIZE waits until a batch is used: m-so2sat takes 1 GB at 32 px and 50 GB at 224 px.
    """
    size = geobench_dataset[0].bands[0].data.shape[0]
    rgb_mean, rgb_std = RGB_NORMS[norm]
    dataset = GeoBenchS2(geobench_dataset, task, extra_mean, extra_std, size=size, rgb_mean=rgb_mean, rgb_std=rgb_std)
    batches = list(DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=workers))
    return torch.cat([x for x, _ in batches]), torch.cat([y for _, y in batches])


def resize(x: Tensor, size: int) -> Tensor:
    """The resize of benchmarking.data_s2.GeoBenchS2."""
    return F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)


@contextmanager
def full_precision_convolutions():
    """As misc.backbone.use_full_precision_convolutions, but only for the check, so training is unchanged."""
    before = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = before


@torch.no_grad()
def collect_features(
    model, tiles: Tensor, device: str, size: int | None = None, batch_size: int = BATCH_SIZE, patches_per_tile: int = 0
) -> tuple[Tensor, Tensor | None]:
    """CLS tokens (N, D) and, if asked for, patches_per_tile random patch tokens of each tile (N * n, D).

    The same patches are drawn on every call. size: resize the tiles to this many pixels first.
    """
    generator = torch.Generator().manual_seed(0)  # its own, so that the training's random state is not touched
    cls, patches = [], []
    for i in range(0, len(tiles), batch_size):
        x = tiles[i : i + batch_size].to(device)
        out = model.forward_features(x if size is None else resize(x, size))
        cls.append(out["x_norm_clstoken"].float().cpu())
        if patches_per_tile:
            tokens = out["x_norm_patchtokens"].float().cpu()
            drawn = torch.rand(tokens.shape[:2], generator=generator).argsort(dim=1)[:, :patches_per_tile]
            patches.append(tokens[torch.arange(len(tokens))[:, None], drawn].flatten(0, 1))
    return torch.cat(cls), torch.cat(patches) if patches else None


class Monitor:
    """Holds the tiles in memory; measure(model) gives the numbers. Without knn_dir only the hold-out ones.
    norm: the RGB normalisation of the training (finetuning.data.MMEarthS2)."""

    def __init__(
        self, data_root, device: str, knn_dir=None, knn_task: str = "m-so2sat", k: int = 20, workers: int = 0,
        norm: str = "sat",
    ):
        self.device, self.k = device, k
        holdout = MMEarthS2(data_root, split="holdout", norm=norm)
        self.holdout = torch.stack([holdout[i] for i in range(len(holdout))])
        self.knn = None
        if knn_dir:
            task = find_knn_task(knn_task, knn_dir)
            mean, std = extra_band_stats(data_root)
            self.knn = [
                load_tiles(task.get_dataset(split=split), knn_task, mean, std, workers, norm)
                for split in ("train", "valid")
            ]

    def measure(self, model) -> dict[str, float]:
        with full_precision_convolutions():
            cls, patches = collect_features(model, self.holdout, self.device, patches_per_tile=PATCHES_PER_TILE)
            result = {**erank_metrics("erank_cls", cls), **erank_metrics("erank_patch", patches)}
            if self.knn:
                (x_train, y_train), (x_val, y_val) = self.knn
                train, _ = collect_features(model, x_train, self.device, size=KNN_SIZE)
                val, _ = collect_features(model, x_val, self.device, size=KNN_SIZE)
                result.update(erank_metrics("erank_cls_knn", train))
                result["knn_val_acc"] = knn_accuracy(train, y_train, val, y_val, self.k)
        return result
