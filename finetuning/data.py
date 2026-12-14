"""MMEarth Sentinel-2 samples as [R, G, B, extra bands] tensors for finetuning DINOv3.

RGB is prepared exactly as in the benchmark (percentile stretch, then SAT mean/std), so the frozen DINOv3
weights see the kind of input they were trained on. The other bands are z-scored with MMEarth's band stats.
"""

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from benchmarking.data import SAT_MEAN, SAT_STD, compute_percentile_stats, scale_to_unit

# Order of the 13 channels in MMEarth's "sentinel2" array (MMEarth-train MODALITIES.py). B8A comes before B8.
S2_BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8A", "B8", "B9", "B10", "B11", "B12")
RGB_BANDS = ("B4", "B3", "B2")
EXTRA_BANDS = ("B1", "B5", "B6", "B7", "B8A", "B8", "B9", "B11", "B12")  # B10 does not exist in L2A
NO_DATA = 0

RGB_IDX = [S2_BANDS.index(b) for b in RGB_BANDS]
EXTRA_IDX = [S2_BANDS.index(b) for b in EXTRA_BANDS]


def _one_file(root: Path, pattern: str) -> Path:
    matches = sorted(Path(root).glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one {pattern} in {root}, found {len(matches)}")
    return matches[0]


def _load_json(root: Path, suffix: str) -> dict:
    return json.loads(_one_file(root, f"*_{suffix}.json").read_text())


def select_rows(root: Path, split: str, s2_type: str) -> list[int]:
    """Rows of the h5 file that are in `split` and have the given Sentinel-2 product type, in split order."""
    tile_info = _load_json(root, "tile_info")
    with h5py.File(_one_file(root, "*.h5"), "r") as f:
        names = [row[0].decode("utf-8") for row in f["metadata"][:]]
    return [row for row in _load_json(root, "splits")[split] if tile_info[names[row]]["S2_type"] == s2_type]


class MMEarthS2(Dataset):
    """One item is a float32 tensor (3 + 9, H, W): R, G, B, then EXTRA_BANDS.

    rgb_lo / rgb_hi are the per-band percentile limits for the RGB stretch (see load_or_compute_rgb_stats).
    No-data pixels are 0 in the extra bands, so they add nothing to the extra-band patch tokens.
    """

    def __init__(self, root, rgb_lo: np.ndarray, rgb_hi: np.ndarray, split: str = "train", s2_type: str = "l2a"):
        self.root = Path(root)
        self.h5_path = _one_file(self.root, "*.h5")
        self.rows = select_rows(self.root, split, s2_type)
        self.rgb_lo, self.rgb_hi = rgb_lo, rgb_hi

        stats = _load_json(self.root, "band_stats")[f"sentinel2_{s2_type}"]
        self.extra_mean = np.asarray(stats["mean"], dtype=np.float32)[EXTRA_IDX, None, None]
        self.extra_std = np.asarray(stats["std"], dtype=np.float32)[EXTRA_IDX, None, None]
        self.sat_mean = np.asarray(SAT_MEAN, dtype=np.float32)[:, None, None]
        self.sat_std = np.asarray(SAT_STD, dtype=np.float32)[:, None, None]
        self._h5 = None  # opened on first read, so each DataLoader worker gets its own handle

    def __len__(self) -> int:
        return len(self.rows)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None  # an open h5 handle cannot be sent to a worker process
        return state

    def raw_s2(self, i: int) -> np.ndarray:
        """The stored (13, H, W) Sentinel-2 array of item i, unchanged."""
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5["sentinel2"][self.rows[i]]

    def __getitem__(self, i: int) -> torch.Tensor:
        raw = self.raw_s2(i).astype(np.float32)

        rgb = (scale_to_unit(raw[RGB_IDX], self.rgb_lo, self.rgb_hi) - self.sat_mean) / self.sat_std

        extra_raw = raw[EXTRA_IDX]
        extra = (extra_raw - self.extra_mean) / self.extra_std
        extra[extra_raw == NO_DATA] = 0.0

        return torch.from_numpy(np.concatenate([rgb, extra], axis=0))


def load_or_compute_rgb_stats(
    root, split: str = "train", s2_type: str = "l2a", max_samples: int = 2000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Per-band 2-98 percentile limits of raw R, G, B, cached in <root>/rgb_percentiles_<s2_type>.json.

    Computed on a random subset of the split. No-data pixels are left out so they do not pull the low limit to 0.
    """
    root = Path(root)
    cache = root / f"rgb_percentiles_{s2_type}.json"
    if cache.is_file():
        saved = json.loads(cache.read_text())
        return np.asarray(saved["lo"], dtype=np.float32), np.asarray(saved["hi"], dtype=np.float32)

    rows = select_rows(root, split, s2_type)
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(rows), size=min(max_samples, len(rows)), replace=False).tolist())

    def valid_rgb_pixels():
        with h5py.File(_one_file(root, "*.h5"), "r") as f:
            for i in chosen:
                rgb = f["sentinel2"][rows[i]][RGB_IDX].astype(np.float32).reshape(3, -1)
                yield rgb[:, (rgb != NO_DATA).all(axis=0)]

    lo, hi = compute_percentile_stats(valid_rgb_pixels())
    cache.write_text(json.dumps({"lo": lo.tolist(), "hi": hi.tolist(), "samples": len(chosen), "split": split}))
    return lo.astype(np.float32), hi.astype(np.float32)
