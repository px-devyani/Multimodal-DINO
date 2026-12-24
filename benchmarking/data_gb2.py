"""GEO-Bench-2 datasets, read straight from their .tortilla file.

A .tortilla file is: 2 magic bytes, then the offset and length (two little-endian uint64) of a Parquet index
at the end of the file; the items start at byte 200. Each item of a dataset file is one sample, itself a
small tortilla with one GeoTIFF per modality. Offsets in an index count from the start of its own tortilla.

A dataset here returns samples shaped like geobench's (`.bands[k].data`, `.label`), so benchmarking.data_s2
preprocesses them exactly like the GEO-Bench tasks. What the files hold and how it was checked:
docs/research/geobench2-s2-classification.md.
"""

import io
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import rasterio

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


class Sentinel2Tiles:
    """One split of a multi-label dataset: each tile's Sentinel-2 raster as stored, and a 0/1 label over `classes`.

    A subclass names its classes and the index column that lists a tile's class names. The other rasters of a
    sample (Sentinel-1, aerial) are not read.
    """

    classes: tuple[str, ...]
    label_column: str

    def __init__(self, path: Path, split: str):
        if split not in SPLIT_NAMES:
            raise ValueError(f"Unknown split {split!r}; use one of {sorted(SPLIT_NAMES)}")
        self.path = Path(path)
        with self.path.open("rb") as f:
            index = read_index(f)
        self.index = index[index["tortilla:data_split"] == SPLIT_NAMES[split]].reset_index(drop=True)
        self.class_index = {name: i for i, name in enumerate(self.classes)}

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> SimpleNamespace:
        row = self.index.iloc[i]
        start = int(row["tortilla:offset"])
        with self.path.open("rb") as f:
            files = read_index(f, start)
            s2 = files[files["tortilla:id"] == "s2"].iloc[0]
            f.seek(start + int(s2["tortilla:offset"]))
            tiff = f.read(int(s2["tortilla:length"]))
        with rasterio.MemoryFile(tiff) as memory, memory.open() as src:
            image = src.read()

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


# Task name -> the file under the GEO-Bench-2 folder, and the class that reads it.
GB2_TASKS = {"benv2": "benv2/geobench_benv2.tortilla", "treesatai": "treesatai/geobench_treesatai.tortilla"}
GB2_READERS = {"benv2": BigEarthNetV2, "treesatai": TreeSatAI}


class GB2Task:
    """The part of a geobench task that feature extraction uses: a name and get_dataset(split=...)."""

    def __init__(self, name: str, path: Path):
        self.dataset_name = name
        self.path = path

    def get_dataset(self, split: str):
        return GB2_READERS[self.dataset_name](self.path, split)


def find_gb2_task(name: str, gb2_dir: Path) -> GB2Task:
    path = Path(gb2_dir) / GB2_TASKS[name]
    if not path.is_file():
        raise SystemExit(f"{path} not found. Download it from https://huggingface.co/datasets/aialliance/{name}")
    return GB2Task(name, path)
