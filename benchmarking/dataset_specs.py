"""One description per segmentation dataset: its channels, value scale, labels, tile size and places.

Everything here was checked on the files, not taken from their stored names. What they hold and how it was
checked: docs/research/geobench-s2-bands.md and docs/research/geobench2-s2-segmentation.md.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from benchmarking.panopticon import BAND_ORDER, S2_WAVELENGTHS_NM
from finetuning.data import RGB_BANDS, S2_REFLECTANCE_SCALE

IGNORE = 255  # pixels without a label
DINO_PATCH, PANOPTICON_PATCH = 16, 14


@dataclass(frozen=True)
class Channel:
    name: str
    index: int  # where the file stores it
    code: float  # for Panopticon: wavelength in nm, or -1 ... -12 for Sentinel-1 radar

    def __post_init__(self):
        if not (self.code >= 100 or self.code in range(-12, 0)):
            raise ValueError(f"{self.name}: {self.code} is neither a wavelength in nm nor a radar code -1 ... -12")


@dataclass(frozen=True)
class DatasetSpec:
    channels: tuple[Channel, ...]  # in the order Panopticon gets them
    rgb: tuple[str, str, str]  # names of the red, green and blue channel
    to_reflectance: float  # stored value x this = reflectance x 10,000
    tile: int  # stored tile size in pixels
    class_names: tuple[str, ...]
    label_values: tuple[int, ...]  # the stored label of each class
    ignored_labels: tuple[int, ...]  # stored labels that mean "no label"
    place_of: Callable[[str], str]  # sample name -> place; tiles of one place are not independent
    # name -> (a, b), for (a - b) / (a + b) of a patch's mean reflectance
    indices: dict[str, tuple[str, str]] = field(default_factory=dict)

    def __post_init__(self):
        used = {*self.rgb, *(name for pair in self.indices.values() for name in pair)}
        if unknown := used - set(self.names):
            raise ValueError(f"Not among the channels: {sorted(unknown)}")
        if len(self.class_names) != len(self.label_values):
            raise ValueError(f"{len(self.class_names)} class names for {len(self.label_values)} label values")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(channel.name for channel in self.channels)

    @property
    def grid(self) -> int:
        """Patches per side, the same for both models: one per 16 stored pixels."""
        return round(self.tile / DINO_PATCH)

    @property
    def dino_size(self) -> int:
        return DINO_PATCH * self.grid

    @property
    def panopticon_size(self) -> int:
        return PANOPTICON_PATCH * self.grid

    def select(self, bands: str) -> tuple[str, ...]:
        """Channel names of "all", "rgb", "nonrgb" or "fixedrgb" (RGB, prepared for DINOv3)."""
        if bands in ("rgb", "fixedrgb"):
            return self.rgb
        return {"all": self.names, "nonrgb": tuple(name for name in self.names if name not in self.rgb)}[bands]

    def storage_index(self, name: str) -> int:
        return self.channels[self.names.index(name)].index

    def codes(self, names) -> list[float]:
        return [self.channels[self.names.index(name)].code for name in names]

    def to_classes(self, stored: np.ndarray) -> np.ndarray:
        """Stored labels -> class number as uint8, IGNORE where there is no label."""
        if unknown := set(np.unique(stored).tolist()) - {*self.label_values, *self.ignored_labels}:
            raise ValueError(f"Labels that are not in the description: {sorted(unknown)}")
        classes = np.full(stored.shape, IGNORE, dtype=np.uint8)
        for number, value in enumerate(self.label_values):
            classes[stored == value] = number
        return classes


def _without_last_part(sample_name: str) -> str:
    """<place>_<date number> -> <place>"""
    return sample_name.rsplit("_", 1)[0]


def _cashew_place(sample_name: str) -> str:
    """sample_<n> -> place; the 25 dates of a place follow each other."""
    return str(int(sample_name.rsplit("_", 1)[1]) // 25)


def _region(sample_name: str) -> str:
    """ROI_<n>__<dates>_<tile> -> ROI_<n>"""
    return sample_name.split("__")[0]


def _first_part(sample_name: str) -> str:
    """<place>_<tile number> -> <place>"""
    return sample_name.split("_")[0]


def _s2_channels(*stored: str) -> tuple[Channel, ...]:
    """The channels of a file that stores these Sentinel-2 bands in this order."""
    return tuple(Channel(band, i, S2_WAVELENGTHS_NM[band]) for i, band in enumerate(stored))


# Storage order of Sentinel-2 in GEO-Bench files with 12 bands; a cloud probability band after them is not used.
_S2_STORAGE = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12")

DATASETS = {
    "m-SA-crop-type": DatasetSpec(
        channels=tuple(Channel(b, _S2_STORAGE.index(b), S2_WAVELENGTHS_NM[b]) for b in BAND_ORDER),
        rgb=RGB_BANDS,
        # 8-bit values, read as reflectance x 255. That scale is inferred from the values, not documented.
        to_reflectance=S2_REFLECTANCE_SCALE / 255,
        tile=256,
        class_names=(
            "Lucerne/medics", "Planted pastures", "Fallow", "Wine grapes", "Weeds", "Small grain grazing", "Wheat",
            "Canola", "Rooibos",
        ),
        label_values=(1, 2, 3, 4, 5, 6, 7, 8, 9),
        ignored_labels=(0,),  # "No Data"
        place_of=_without_last_part,
        indices={"NDVI": ("B8", "B4"), "NDMI": ("B8A", "B11")},  # greenness, moisture
    ),
    # Not reliable: the ground of both test places is also in train, and only 2 places are tested.
    "m-cashew-plant": DatasetSpec(
        # Without B8A, which is stored as a copy of B8.
        channels=tuple(Channel(b, _S2_STORAGE.index(b), S2_WAVELENGTHS_NM[b]) for b in BAND_ORDER if b != "B8A"),
        rgb=RGB_BANDS,
        to_reflectance=1.0,
        tile=256,
        class_names=(
            "Well-managed plantation", "Poorly managed plantation", "Non-plantation", "Residential", "Background",
            "Uncertain",
        ),
        label_values=(1, 2, 3, 4, 5, 6),
        ignored_labels=(0,),  # "no data"
        place_of=_cashew_place,
        indices={"NDVI": ("B8", "B4")},
    ),
    # GEO-Bench-2 (benchmarking.data_gb2.CloudSEN12), L2A.
    "cloudsen12": DatasetSpec(
        channels=tuple(Channel(b, _S2_STORAGE.index(b), S2_WAVELENGTHS_NM[b]) for b in BAND_ORDER),
        rgb=RGB_BANDS,
        to_reflectance=1.0,
        tile=512,
        class_names=("Clear", "Thick cloud", "Thin cloud", "Cloud shadow"),
        label_values=(0, 1, 2, 3),
        ignored_labels=(99,),  # the padding
        place_of=_region,
        indices={"NDVI": ("B8", "B4")},
    ),
    # Landsat 8 and Sentinel-2, made alike; described with Sentinel-2's band names.
    "burn_scars": DatasetSpec(
        channels=_s2_channels("B2", "B3", "B4", "B8A", "B11", "B12"),
        rgb=RGB_BANDS,
        to_reflectance=10_000.0,
        tile=512,
        class_names=("Not burned", "Burn scar"),
        label_values=(0, 1),
        ignored_labels=(-1,),
        place_of=_first_part,
        indices={"NBR": ("B8A", "B12")},  # burned ground
    ),
    "fotw": DatasetSpec(
        channels=_s2_channels("B4", "B3", "B2", "B8"),
        rgb=RGB_BANDS,
        to_reflectance=1.0,
        tile=256,
        class_names=("Background", "Field", "Field boundary"),
        label_values=(0, 1, 2),
        ignored_labels=(3,),  # unknown: in Brazil, India and Rwanda only some fields are mapped
        place_of=_without_last_part,
        indices={"NDVI": ("B8", "B4")},
    ),
    "pastis": DatasetSpec(
        channels=_s2_channels("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"),
        rgb=RGB_BANDS,
        to_reflectance=1.0,
        tile=128,
        class_names=(
            "Background", "Meadow", "Soft winter wheat", "Corn", "Winter barley", "Winter rapeseed", "Spring barley",
            "Sunflower", "Grapevine", "Beet", "Winter triticale", "Winter durum wheat",
            "Fruits, vegetables, flowers", "Potatoes", "Leguminous fodder", "Soybeans", "Orchard", "Mixed cereal",
            "Sorghum",
        ),
        label_values=tuple(range(19)),
        ignored_labels=(19,),  # void
        place_of=str,  # patches are at least 2.4 km apart
        indices={"NDVI": ("B8", "B4")},
    ),
}
