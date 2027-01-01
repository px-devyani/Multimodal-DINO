"""What the three models that name a segment's crop get to see of it, from all bands of the tile.

- Mean and spread of each band over the segment.
- A square crop around it, 0 outside the segment, with the segment's mask as an extra channel.
- The values of its pixels, of which a model draws some at random. Also on the other dates of the same place.

Segments come from predict_sam3_segments.py. They have no names: a segment's crop is the most common label inside it.
"""

from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from benchmarking.dataset_specs import DATASETS, IGNORE
from benchmarking.segmentation import raw_bands
from finetuning.data import S2_REFLECTANCE_SCALE

MIN_LABELLED = 0.5  # share of a segment that needs a label, for training and for scoring
MIN_PURITY = 0.8  # share of the labelled pixels that must be one crop, for training only
CROP_SIZE = 64
MAX_DATES = 5  # images of one place


# --- which segments, and their crops ----------------------------------------


def segment_table(segments, classes, places, n_classes: int) -> dict[str, np.ndarray]:
    """One entry per segment that has enough labels, tile by tile.

    tile: index into the given arrays; number: its number in the tile; area in pixels; crop: its most common label;
    purity: the share of its labelled pixels with that label; place.
    """
    columns = {name: [] for name in ("tile", "number", "area", "crop", "purity", "place")}
    for tile, (numbers, labels) in enumerate(zip(segments, classes)):
        n = int(numbers.max()) + 1
        area = np.bincount(numbers.ravel(), minlength=n)
        labelled = labels != IGNORE
        cells = numbers[labelled].astype(np.int64) * n_classes + labels[labelled]
        votes = np.bincount(cells, minlength=n * n_classes).reshape(n, n_classes)
        keep = votes.sum(axis=1) >= MIN_LABELLED * area
        keep[0] = False  # ground without a segment
        kept = np.flatnonzero(keep & (area > 0))
        columns["tile"].append(np.full(len(kept), tile))
        columns["number"].append(kept)
        columns["area"].append(area[kept])
        columns["crop"].append(votes[kept].argmax(axis=1))
        columns["purity"].append(votes[kept].max(axis=1) / votes[kept].sum(axis=1))
        columns["place"].append(np.full(len(kept), places[tile]))
    return {name: np.concatenate(values) for name, values in columns.items()}


def fit_for_training(table) -> np.ndarray:
    """True for segments that are nearly all one crop. Scoring uses every segment of the table, so that mixed ones count."""
    return table["purity"] >= MIN_PURITY


# --- the inputs of one segment ----------------------------------------------


def mean_and_spread(pixels: np.ndarray) -> np.ndarray:
    """(C, P) -> (2 * C,): the mean of each band, then the standard deviation of each band."""
    return np.concatenate([pixels.mean(axis=1), pixels.std(axis=1)])


def masked_crop(bands: np.ndarray, mask: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    """(C + 1, size, size) float32: the square around the segment, 0 outside it; the last channel is its mask.

    A segment that fits keeps its size. A larger one is shrunk whole; each cell is then the mean of the segment's pixels in
    it, so that nothing from outside mixes in, and it belongs to the segment if it has any.
    """
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    height, width = rows[-1] + 1 - rows[0], columns[-1] + 1 - columns[0]
    side = max(size, height, width)
    top, left = (side - height) // 2, (side - width) // 2
    box = np.s_[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]

    square = np.zeros((len(bands) + 1, side, side), dtype=np.float32)
    square[-1, top : top + height, left : left + width] = mask[box]
    square[:-1, top : top + height, left : left + width] = bands[(slice(None), *box)] * mask[box]
    if side == size:
        return square
    small = F.adaptive_avg_pool2d(torch.from_numpy(square), size).numpy()
    share = small[-1]
    small[:-1] = np.divide(small[:-1], share, out=np.zeros_like(small[:-1]), where=share > 0)
    small[-1] = share > 0
    return small


def draw_pixels(pixels, starts, areas, rows, n: int, generator) -> tuple[torch.Tensor, torch.Tensor]:
    """n random pixels of each segment in `rows`, none twice: (S, n, C), and (S, n) True where a segment has too few.

    pixels (P, C) holds the pixels of all segments one after the other; those of segment s start at starts[s]. All tensors
    and the generator are on one device.
    """
    area = areas[rows]
    order = torch.rand(len(rows), max(int(area.max()), n), generator=generator, device=pixels.device)
    order[torch.arange(order.shape[1], device=pixels.device) >= area[:, None]] = -1  # not a pixel of this segment
    score, chosen = order.topk(n, dim=1)
    padding = score < 0
    drawn = pixels[(starts[rows][:, None] + chosen).masked_fill(padding, 0)]
    return drawn.masked_fill(padding[..., None], 0), padding


# --- all segments of a split ------------------------------------------------


@dataclass
class SegmentInputs:
    """The inputs of S segments, in the order of the table. Bands are reflectance in 0..1 until scale() is used."""

    table: dict[str, np.ndarray]
    stats: np.ndarray  # (S, 2 * C) float32
    crops: np.ndarray  # (S, C + 1, size, size) float16
    pixels: np.ndarray  # (P, C) float16, segment after segment
    starts: np.ndarray  # (S,) where a segment's pixels start

    def __len__(self) -> int:
        return len(self.starts)

    @property
    def bands(self) -> int:
        return self.pixels.shape[1]


def load_segment_inputs(dataset, saved, task: str, crop_size: int = CROP_SIZE) -> SegmentInputs:
    """dataset: one split of the task. saved: the file of predict_sam3_segments.py for that split, or some of its tiles."""
    spec = DATASETS[task]
    table = segment_table(saved["segments"], saved["classes"], saved["places"], len(spec.class_names))
    n, channels = len(table["tile"]), len(spec.names)
    starts = np.cumsum(table["area"]) - table["area"]
    stats = np.zeros((n, 2 * channels), dtype=np.float32)
    crops = np.zeros((n, channels + 1, crop_size, crop_size), dtype=np.float16)
    pixels = np.zeros((table["area"].sum(), channels), dtype=np.float16)
    for tile in np.unique(table["tile"]):
        bands = raw_bands(dataset[int(saved["rows"][tile])], task) / S2_REFLECTANCE_SCALE
        for i in np.flatnonzero(table["tile"] == tile):
            mask = saved["segments"][tile] == table["number"][i]
            values = bands[:, mask]
            stats[i] = mean_and_spread(values)
            crops[i] = masked_crop(bands, mask, crop_size)
            pixels[starts[i] : starts[i] + table["area"][i]] = values.T
    return SegmentInputs(table, stats, crops, pixels, starts)


def band_scaling(train: SegmentInputs) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of each band over the pixels of the segments that are fit for training."""
    chosen = train.pixels[np.repeat(fit_for_training(train.table), train.table["area"])]
    return chosen.mean(axis=0, dtype=np.float64), chosen.std(axis=0, dtype=np.float64)


def scale(inputs: SegmentInputs, mean: np.ndarray, std: np.ndarray) -> SegmentInputs:
    """The same inputs with every band as (value - mean) / std. In the crops, 0 stays 0 outside the segment."""
    mean, std = mean.astype(np.float32), std.astype(np.float32)
    channels = len(mean)
    stats = np.concatenate([(inputs.stats[:, :channels] - mean) / std, inputs.stats[:, channels:] / std], axis=1)
    crops = inputs.crops.copy()
    for part in range(0, len(crops), 1024):  # a float32 copy of all crops at once would be large
        block = crops[part : part + 1024]
        block[:, :channels] = (block[:, :channels] - mean[:, None, None]) / std[:, None, None] * block[:, channels:]
    pixels = ((inputs.pixels - mean) / std).astype(np.float16)
    return replace(inputs, stats=stats, crops=crops, pixels=pixels)


# --- all dates of a place ---------------------------------------------------


@dataclass
class SegmentDates:
    """S segments and the images of their places on all dates. A segment's outline comes from one tile, table["tile"]."""

    table: dict[str, np.ndarray]
    positions: np.ndarray  # (P,) pixel numbers in the flattened image, segment after segment
    starts: np.ndarray  # (S,) where a segment's positions start
    dates: np.ndarray  # (S, MAX_DATES) the tile of the same place on each date, in the order of time; -1 for none
    images: np.ndarray  # (N, H * W, C) float16
    empty: np.ndarray  # (N, H * W) True for pixels without data

    def __len__(self) -> int:
        return len(self.starts)

    @property
    def bands(self) -> int:
        return self.images.shape[2]

    @property
    def pixels(self) -> np.ndarray:
        """(P, C) the pixels of the segments in the images they were outlined on."""
        return self.images[np.repeat(self.table["tile"], self.table["area"]), self.positions]


def load_segment_dates(dataset, saved, task: str) -> SegmentDates:
    """Like load_segment_inputs. Dates that are not among the tiles of `saved` are missing.

    The last part of a sample's name counts the dates of its place. In m-SA-crop-type it follows time; the dates
    themselves are not known.
    """
    spec = DATASETS[task]
    table = segment_table(saved["segments"], saved["classes"], saved["places"], len(spec.class_names))
    n_tiles, n_pixels = len(saved["rows"]), saved["segments"][0].size
    images = np.zeros((n_tiles, n_pixels, len(spec.names)), dtype=np.float16)
    empty = np.zeros((n_tiles, n_pixels), dtype=bool)
    _, place = np.unique(saved["places"], return_inverse=True)
    tile_on = np.full((place.max() + 1, MAX_DATES), -1)
    for tile, row in enumerate(saved["rows"]):
        sample = dataset[int(row)]
        bands = raw_bands(sample, task).reshape(len(spec.names), -1)
        images[tile], empty[tile] = bands.T / S2_REFLECTANCE_SCALE, (bands == 0).all(axis=0)
        tile_on[place[tile], int(sample.sample_name.rsplit("_", 1)[-1])] = tile
    outlines = saved["segments"].reshape(n_tiles, -1)
    positions = [np.flatnonzero(outlines[tile] == number) for tile, number in zip(table["tile"], table["number"])]
    return SegmentDates(table, np.concatenate(positions), np.cumsum(table["area"]) - table["area"],
                        tile_on[place[table["tile"]]], images, empty)


def scale_dates(inputs: SegmentDates, mean: np.ndarray, std: np.ndarray) -> SegmentDates:
    """Like scale()."""
    images = np.empty_like(inputs.images)
    for tile, image in enumerate(inputs.images):
        images[tile] = (image - mean.astype(np.float32)) / std.astype(np.float32)
    return replace(inputs, images=images)
