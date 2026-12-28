"""Run a frozen backbone over a dataset and cache features / scaling stats on disk."""

import json
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from misc.backbone import extract
from benchmarking.data import compute_percentile_stats


def extract_windows(model: torch.nn.Module, images: torch.Tensor, window: int) -> dict[str, torch.Tensor]:
    """Like misc.backbone.extract, but each image is cut into non-overlapping window x window pieces that
    the model sees one by one; the features of an image are the mean over its pieces."""
    b, c, h, w = images.shape
    if h % window or w % window:
        raise ValueError(f"The window ({window}) must divide the image size ({h} x {w})")
    rows, cols = h // window, w // window
    # (B, C, rows, window, cols, window) -> (B * rows * cols, C, window, window), the pieces of one image together
    pieces = images.reshape(b, c, rows, window, cols, window).permute(0, 2, 4, 1, 3, 5)
    feats = extract(model, pieces.reshape(b * rows * cols, c, window, window))
    return {name: f.reshape(b, rows * cols, -1).mean(dim=1) for name, f in feats.items()}


def extract_split(
    model: torch.nn.Module,
    dataset: Dataset,
    batch_size: int = 32,
    device: str = "cpu",
    num_workers: int = 0,
    window: int | None = None,
    extract_fn: Callable[[torch.nn.Module, torch.Tensor], dict[str, torch.Tensor]] = extract,
) -> dict[str, np.ndarray]:
    """Return {"cls", "patch_mean"} float32 (N, D) arrays and int64 "labels" (N,).

    With another extract_fn: the features it names instead of cls and patch_mean.

    window: if given, the features are the mean over the image's windows (extract_windows).
    extract_fn: what turns a batch into {name: (B, D) features}; another model than DINOv3 brings its own.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    batches, labels = [], []
    for images, y in loader:
        images = images.to(device)
        feats = extract_windows(model, images, window) if window else extract_fn(model, images)
        batches.append({name: f.float().cpu().numpy() for name, f in feats.items()})
        labels.append(np.asarray(y, dtype=np.int64))
    joined = {name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]}
    return {**joined, "labels": np.concatenate(labels)}


def load_features(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def cached_extract(
    path: Path,
    get_model: Callable[[], torch.nn.Module],
    dataset: Dataset,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Load features from `path` if present; otherwise build the model, extract and save.

    The model is passed as a factory so a fully cached run never loads the backbone.
    """
    path = Path(path)
    if path.is_file():
        return load_features(path)
    feats = extract_split(get_model(), dataset, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **feats)
    return feats


def load_or_compute_stats(
    path: Path,
    get_images: Callable[[], Iterable[np.ndarray]],
    low: float = 2,
    high: float = 98,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-band percentile stats (see compute_percentile_stats), cached as JSON at `path`."""
    path = Path(path)
    if path.is_file():
        saved = json.loads(path.read_text())
        return np.array(saved["lo"]), np.array(saved["hi"])
    lo, hi = compute_percentile_stats(get_images(), low=low, high=high)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"lo": lo.tolist(), "hi": hi.tolist(), "low_percentile": low, "high_percentile": high},
            indent=2,
        )
    )
    return lo, hi
