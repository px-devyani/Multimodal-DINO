"""Run a frozen backbone over a dataset and cache features / scaling stats on disk."""

import json
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from misc.backbone import extract
from benchmarking.data import compute_percentile_stats


def extract_split(
    model: torch.nn.Module,
    dataset: Dataset,
    batch_size: int = 32,
    device: str = "cpu",
    num_workers: int = 0,
) -> dict[str, np.ndarray]:
    """Return {"cls", "patch_mean"} float32 (N, D) arrays and int64 "labels" (N,)."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    cls, patch_mean, labels = [], [], []
    for images, y in loader:
        feats = extract(model, images.to(device))
        cls.append(feats["cls"].float().cpu().numpy())
        patch_mean.append(feats["patch_mean"].float().cpu().numpy())
        labels.append(np.asarray(y, dtype=np.int64))
    return {
        "cls": np.concatenate(cls),
        "patch_mean": np.concatenate(patch_mean),
        "labels": np.concatenate(labels),
    }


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
