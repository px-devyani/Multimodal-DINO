"""MMEarth Sentinel-2 samples as [R, G, B, extra bands] tensors for finetuning DINOv3.

RGB is scaled from reflectance to [0, 1] with a fixed factor and then normalised with the mean/std the DINOv3
weights were trained with (SAT by default), so they see normally exposed images. The other bands are z-scored with MMEarth's band stats.
"""

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from benchmarking.data import RGB_NORMS

# Order of the 13 channels in MMEarth's "sentinel2" array (MMEarth-train MODALITIES.py). B8A comes before B8.
S2_BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8A", "B8", "B9", "B10", "B11", "B12")
RGB_BANDS = ("B4", "B3", "B2")
EXTRA_BANDS = ("B1", "B5", "B6", "B7", "B8A", "B8", "B9", "B11", "B12")  # B10 does not exist in L2A
NO_DATA = 0

# Raw values are reflectance x 10,000. Land is dark at that scale (median about 0.1), so true-colour images are
# brightened by a fixed gain. A percentile stretch was tried first and left most tiles almost black, because
# the snow, ice and cloud tiles (about 20% of L2A) set its upper limit.
S2_REFLECTANCE_SCALE = 10_000
RGB_GAIN = 3.5

# Tiles where more than this share of pixels is white in R, G and B (snow, ice, thick cloud) are dropped: after
# the fixed scale they carry almost no RGB information.
SATURATED_THRESHOLD = 0.9

# Hold-out validation set: whole lat/lon cells, so validation tiles are geographically apart from training tiles.
HOLDOUT_CELL_DEG = 10
HOLDOUT_FRACTION = 0.05  # share of the occupied cells
HOLDOUT_SEED = 0

RGB_IDX = [S2_BANDS.index(b) for b in RGB_BANDS]
EXTRA_IDX = [S2_BANDS.index(b) for b in EXTRA_BANDS]


def _one_file(root: Path, pattern: str) -> Path:
    matches = sorted(Path(root).glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one {pattern} in {root}, found {len(matches)}")
    return matches[0]


def _load_json(root: Path, suffix: str) -> dict:
    return json.loads(_one_file(root, f"*_{suffix}.json").read_text())


def extra_band_stats(root, s2_type: str = "l2a") -> tuple[np.ndarray, np.ndarray]:
    """MMEarth's mean and std of EXTRA_BANDS, in that order, from the band_stats file in `root`."""
    stats = _load_json(Path(root), "band_stats")[f"sentinel2_{s2_type}"]
    mean = np.asarray(stats["mean"], dtype=np.float32)[EXTRA_IDX]
    std = np.asarray(stats["std"], dtype=np.float32)[EXTRA_IDX]
    return mean, std


def holdout_mask(
    lats, lons, fraction: float = HOLDOUT_FRACTION, seed: int = HOLDOUT_SEED, cell_deg: float = HOLDOUT_CELL_DEG
) -> np.ndarray:
    """True for points that fall in a held-out cell.

    The occupied cells are sorted and `fraction` of them is drawn with a fixed seed, so the same points always
    give the same split. Every point of a cell goes the same way.
    """
    cells = [(int(np.floor(lat / cell_deg)), int(np.floor(lon / cell_deg))) for lat, lon in zip(lats, lons)]
    occupied = sorted(set(cells))
    n_held = int(round(fraction * len(occupied)))
    picked = np.random.default_rng(seed).choice(len(occupied), size=n_held, replace=False)
    held = {occupied[i] for i in picked}
    return np.array([cell in held for cell in cells], dtype=bool)


def rgb_to_unit(raw: np.ndarray) -> np.ndarray:
    """Raw Sentinel-2 values -> [0, 1]: reflectance times RGB_GAIN, clipped (bright snow and sand saturate)."""
    return np.clip(raw / S2_REFLECTANCE_SCALE * RGB_GAIN, 0.0, 1.0).astype(np.float32)


def saturated_fraction(raw_rgb: np.ndarray) -> float:
    """Share of pixels of a raw (3, H, W) RGB array that rgb_to_unit maps to 1 in all three bands."""
    return float((rgb_to_unit(raw_rgb) >= 1.0).all(axis=0).mean())


def select_rows(root: Path, split: str, s2_type: str) -> list[int]:
    """Rows of the h5 file for `split` with the given Sentinel-2 product type, in splits.json order.

    MMEarth100k ships only a "train" list (its "val" and "test" are empty), so "train" and "holdout" are both
    cut from it: "holdout" is the tiles in the held-out lat/lon cells and "train" is the rest. Any other split
    name is read from splits.json as is.
    """
    tile_info = _load_json(root, "tile_info")
    with h5py.File(_one_file(root, "*.h5"), "r") as f:
        names = [row[0].decode("utf-8") for row in f["metadata"][:]]
    json_split = "train" if split == "holdout" else split
    rows = [row for row in _load_json(root, "splits")[json_split] if tile_info[names[row]]["S2_type"] == s2_type]
    if split not in ("train", "holdout"):
        return rows

    tiles = [tile_info[names[row]] for row in rows]
    held = holdout_mask([t["lat"] for t in tiles], [t["lon"] for t in tiles])
    return [row for row, is_held in zip(rows, held) if is_held == (split == "holdout")]


def load_or_find_saturated_rows(root, s2_type: str = "l2a", threshold: float = SATURATED_THRESHOLD) -> list[int]:
    """Rows of the given product type whose RGB is more than `threshold` saturated.

    Finding them reads every tile once (a few minutes on MMEarth100k), so the result is cached in
    <root>/saturated_rows_<s2_type>.json. The cache is only used if it was made with the same settings.
    """
    root = Path(root)
    cache = root / f"saturated_rows_{s2_type}.json"
    settings = {"threshold": threshold, "rgb_gain": RGB_GAIN}
    if cache.is_file():
        saved = json.loads(cache.read_text())
        if all(saved.get(k) == v for k, v in settings.items()):
            return saved["rows"]

    rows = sorted(select_rows(root, "train", s2_type) + select_rows(root, "holdout", s2_type))
    print(f"Scanning {len(rows):,} {s2_type} tiles for saturated RGB (one time; cached in {cache.name}) ...")
    first, last = min(RGB_IDX), max(RGB_IDX) + 1  # B2, B3, B4 are stored next to each other
    with h5py.File(_one_file(root, "*.h5"), "r") as f:
        s2 = f["sentinel2"]
        saturated = [row for row in rows if saturated_fraction(s2[row, first:last]) > threshold]
    cache.write_text(json.dumps({**settings, "scanned": len(rows), "rows": saturated}))
    return saturated


class MMEarthS2(Dataset):
    """One item is a float32 tensor (3 + 9, H, W): R, G, B, then EXTRA_BANDS.

    No-data pixels are 0 in the extra bands, so they add nothing to the extra-band patch tokens.
    Tiles that are almost entirely saturated white are left out unless drop_saturated is False.
    norm: the RGB mean and std, a name in RGB_NORMS: "sat" for the satellite weights, "imagenet" for the web weights.
    """

    def __init__(
        self, root, split: str = "train", s2_type: str = "l2a", drop_saturated: bool = True, norm: str = "sat"
    ):
        self.root = Path(root)
        self.h5_path = _one_file(self.root, "*.h5")
        self.rows = select_rows(self.root, split, s2_type)
        if drop_saturated:
            saturated = set(load_or_find_saturated_rows(self.root, s2_type))
            self.rows = [row for row in self.rows if row not in saturated]

        mean, std = extra_band_stats(self.root, s2_type)
        self.extra_mean, self.extra_std = mean[:, None, None], std[:, None, None]
        self.rgb_mean, self.rgb_std = (np.asarray(v, dtype=np.float32)[:, None, None] for v in RGB_NORMS[norm])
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

        rgb = (rgb_to_unit(raw[RGB_IDX]) - self.rgb_mean) / self.rgb_std

        extra_raw = raw[EXTRA_IDX]
        extra = (extra_raw - self.extra_mean) / self.extra_std
        extra[extra_raw == NO_DATA] = 0.0

        return torch.from_numpy(np.concatenate([rgb, extra], axis=0))

