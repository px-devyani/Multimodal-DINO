"""GEO-Bench-2 datasets, read straight from their .tortilla file.

A .tortilla file is: 2 magic bytes, then the offset and length (two little-endian uint64) of a Parquet index
at the end of the file; the items start at byte 200. Each item of a dataset file is one sample, itself a
small tortilla with one GeoTIFF (PASTIS-R: HDF5) per modality. Offsets in an index count from the start of its own
tortilla.

A dataset here returns samples shaped like geobench's (`.bands[k].data`, `.label`), so benchmarking.data_s2
preprocesses them exactly like the GEO-Bench tasks; a segmentation dataset is described in
benchmarking.dataset_specs. What the files hold and how it was checked:
docs/research/geobench2-s2-classification.md, docs/research/geobench2-s2-segmentation.md.
"""

import io
import struct
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import rasterio
from scipy.sparse.csgraph import connected_components

MAGIC = b"#y"
# GEO-Bench-2 names its middle split "validation"; this repository uses geobench's "valid".
SPLIT_NAMES = {"train": "train", "valid": "validation", "test": "test"}

# Class order of the GEO-Bench-2 loader (geobench_v2/datasets/benv2.py, label_names).
BENV2_CLASSES = (
    "Urban fabric",
    "Industrial or commercial units",
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub",
    "Beaches, dunes, sands",
    "Inland wetlands",
    "Coastal wetlands",
    "Inland waters",
    "Marine waters",
)

# Class order of the GEO-Bench-2 loader (geobench_v2/datasets/treesatai.py, classes).
TREESATAI_CLASSES = (
    "Abies", "Acer", "Alnus", "Betula", "Cleared", "Fagus", "Fraxinus", "Larix", "Picea", "Pinus", "Populus",
    "Prunus", "Pseudotsuga", "Quercus", "Tilia",
)


def read_index(f, start: int = 0) -> pd.DataFrame:
    """The index table of the tortilla that begins at byte `start` of the open file f."""
    f.seek(start)
    header = f.read(18)
    if header[:2] != MAGIC:
        raise ValueError(f"{getattr(f, 'name', 'file')} is not a tortilla file (at byte {start})")
    offset, length = struct.unpack("<QQ", header[2:18])
    f.seek(start + offset)
    return pd.read_parquet(io.BytesIO(f.read(length)))


class TortillaSplit:
    """The samples of one split of a dataset. The file name in `path` may be a pattern: some datasets have parts."""

    def __init__(self, path: Path, split: str):
        if split not in SPLIT_NAMES:
            raise ValueError(f"Unknown split {split!r}; use one of {sorted(SPLIT_NAMES)}")
        parts = []
        for part in sorted(Path(path).parent.glob(Path(path).name)):
            with part.open("rb") as f:
                parts.append(read_index(f).assign(path=part))
        index = pd.concat(parts)
        self.index = index[index["tortilla:data_split"] == SPLIT_NAMES[split]].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.index)

    def files(self, i: int, *names: str) -> list[bytes]:
        """The content of the named files of sample i."""
        row = self.index.iloc[i]
        start = int(row["tortilla:offset"])
        out = []
        with row["path"].open("rb") as f:
            files = read_index(f, start)
            for name in names:
                file = files[files["tortilla:id"] == name].iloc[0]
                f.seek(start + int(file["tortilla:offset"]))
                out.append(f.read(int(file["tortilla:length"])))
        return out

    def rasters(self, i: int, *names: str) -> list[np.ndarray]:
        """The named GeoTIFFs of sample i, each (channels, H, W) as stored."""
        out = []
        for tiff in self.files(i, *names):
            with rasterio.MemoryFile(tiff) as memory, memory.open() as src:
                out.append(src.read())
        return out


class Sentinel2Tiles(TortillaSplit):
    """One split of a multi-label dataset: each tile's Sentinel-2 raster as stored, and a 0/1 label over `classes`.

    A subclass names its classes and the index column that lists a tile's class names. The other rasters of a
    sample (Sentinel-1, aerial) are not read.
    """

    classes: tuple[str, ...]
    label_column: str

    def __init__(self, path: Path, split: str):
        super().__init__(path, split)
        self.class_index = {name: i for i, name in enumerate(self.classes)}

    def __getitem__(self, i: int) -> SimpleNamespace:
        (image,) = self.rasters(i, "s2")
        row = self.index.iloc[i]
        label = np.zeros(len(self.classes), dtype=np.int64)
        label[[self.class_index[name] for name in row[self.label_column]]] = 1
        return SimpleNamespace(bands=[SimpleNamespace(data=channel) for channel in image], label=label)


class BigEarthNetV2(Sentinel2Tiles):
    """GEO-Bench-2's BigEarthNet V2: B1-B8, B8A, B9, B11, B12 in that order, as reflectance x 10,000 (L2A)."""

    classes = BENV2_CLASSES
    label_column = "labels"


class TreeSatAI(Sentinel2Tiles):
    """GEO-Bench-2's TreeSatAI: tree genera in 60 m forest tiles, as reflectance x 10,000.

    The raster holds B2, B3, B4, B8, B5, B6, B7, B8A, B11, B12, B1, B9 in that order. It is stored as 304 x 304 px
    but has only 6 x 6 real pixels. Every listed genus counts, whatever its share of the area, as in the
    GEO-Bench-2 loader.
    """

    classes = TREESATAI_CLASSES
    label_column = "species_labels"


class SegmentationSplit(TortillaSplit):
    """Samples look like geobench's segmentation samples. A subclass reads image and mask, and names the sample so
    that DatasetSpec.place_of finds its place."""

    def __getitem__(self, i: int) -> SimpleNamespace:
        image, mask = self.image_and_mask(i)
        return SimpleNamespace(
            bands=[SimpleNamespace(data=channel) for channel in image],
            label=SimpleNamespace(data=mask),
            sample_name=self.sample_name(i),
        )


class CloudSEN12(SegmentationSplit):
    """GEO-Bench-2's CloudSEN12: clouds and their shadows, 512 px tiles with a mask, up to 5 dates per place.

    The raster holds B1-B8, B8A, B9, B11, B12, aerosol and water vapour, as reflectance x 10,000 (L2A). The
    last 3 rows and columns are zero padding, labelled "clear" in the file; here they get NO_LABEL.
    """

    NO_LABEL = 99  # the source dataset's own value for it

    def image_and_mask(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        image, (mask,) = self.rasters(i, "s2l2a", "target")
        mask[(image == 0).all(axis=0)] = self.NO_LABEL
        return image, mask

    def sample_name(self, i: int) -> str:
        return self.index.iloc[i]["tortilla:id"]


class BurnScars(SegmentationSplit):
    """HLS Burn Scars: 512 px tiles of 30 m, bands B2, B3, B4, B8A, B11, B12 as reflectance from 0 to 1.

    Some tiles of a split overlap. Those count as one place, whose number starts the sample name.
    """

    def __init__(self, path: Path, split: str):
        super().__init__(path, split)
        corners = np.stack(self.index["stac:geotransform"])  # x, pixel width, 0, y, 0, -pixel height
        metres = self.index["stac:raster_shape"].iloc[0][0] * corners[0, 1]
        crs = self.index["stac:crs"].to_numpy()
        overlap = crs[:, None] == crs[None]
        for axis in (0, 3):
            overlap &= np.abs(corners[:, None, axis] - corners[None, :, axis]) < metres
        self.places = connected_components(overlap)[1]

    def image_and_mask(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        image, (mask,) = self.rasters(i, "image", "label")
        return image, mask

    def sample_name(self, i: int) -> str:
        return f"{self.places[i]}_{i}"


class FieldsOfTheWorld(SegmentationSplit):
    """Fields of the World: 256 px tiles, red, green, blue and near infrared as reflectance x 10,000.

    Of the two dates of a tile only the first is read. Values of 2022 have 1,000 added, as in all Sentinel-2 L2A
    products since January 2022; here it is taken off again.
    """

    def image_and_mask(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        image, (mask,) = self.rasters(i, "win_a", "semantic_3class_mask")
        if self.index.iloc[i]["stac:time_start"] == 2022:
            image = np.where(image == 0, 0, np.maximum(image, 1001) - 1000)  # 0 stays "no data"
        return image, mask

    def sample_name(self, i: int) -> str:
        """<country>_<place>_<tile>"""
        country, tile = self.index.iloc[i][["country", "aoi_id"]]
        # Elsewhere the id is <place>_<tile>. In these two countries tiles that share a prefix can be far apart.
        return f"{country}_{tile}_0" if country in ("india", "rwanda") else f"{country}_{tile}"


class PASTIS(SegmentationSplit):
    """PASTIS-R: 128 px patches with 38 to 61 dates, B2-B8, B8A, B11, B12 as reflectance x 10,000 (L2A).

    One date is used: the one with the fewest cloudy or missing pixels in May to August 2019, the earliest if several
    are equal.
    """

    MISSING = -10000
    BRIGHT_RED = 2000  # above this, a pixel counts as cloudy

    def image_and_mask(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        series, labels = (h5py.File(io.BytesIO(content))["data"][()] for content in self.files(i, "s2", "semantic"))
        dates = np.asarray(self.index.iloc[i]["dates"]).astype(int)
        missing = series == self.MISSING
        unusable = (missing.any(axis=1) | (series[:, 2] > self.BRIGHT_RED)).mean(axis=(1, 2))
        season = np.flatnonzero((dates >= 20190501) & (dates <= 20190831))
        date = season[unusable[season].argmin()]
        return np.where(missing[date], 0, series[date]), labels[0]

    def sample_name(self, i: int) -> str:
        return str(self.index.iloc[i]["patch_id"])


# Task name -> the file under the GEO-Bench-2 folder, and the class that reads it.
GB2_TASKS = {
    "benv2": "benv2/geobench_benv2.tortilla",
    "treesatai": "treesatai/geobench_treesatai.tortilla",
    "cloudsen12": "cloudsen12/geobench_cloudsen12.tortilla",
    "burn_scars": "burn_scars/geobench_burn_scars.tortilla",
    "fotw": "fotw/geobench_fotw.tortilla",
    "pastis": "pastis/geobench_pastis.*.part.tortilla",
}
GB2_READERS = {
    "benv2": BigEarthNetV2,
    "treesatai": TreeSatAI,
    "cloudsen12": CloudSEN12,
    "burn_scars": BurnScars,
    "fotw": FieldsOfTheWorld,
    "pastis": PASTIS,
}


class GB2Task:
    """The part of a geobench task that feature extraction uses: a name and get_dataset(split=...)."""

    def __init__(self, name: str, path: Path):
        self.dataset_name = name
        self.path = path

    def get_dataset(self, split: str):
        return GB2_READERS[self.dataset_name](self.path, split)


def find_gb2_task(name: str, gb2_dir: Path) -> GB2Task:
    path = Path(gb2_dir) / GB2_TASKS[name]
    if not list(path.parent.glob(path.name)):
        raise SystemExit(f"{path} not found. Download it from https://huggingface.co/datasets/aialliance/{name}")
    return GB2Task(name, path)
