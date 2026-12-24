import importlib.util
import io
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch

from benchmarking.data import SAT_MEAN, SAT_STD
from benchmarking.data_gb2 import (
    BENV2_CLASSES, GB2_TASKS, TREESATAI_CLASSES, BigEarthNetV2, TreeSatAI, find_gb2_task,
)
from benchmarking.data_s2 import MULTILABEL_TASKS, S2_LAYOUTS, GeoBenchS2
from finetuning.data import EXTRA_BANDS, rgb_to_unit

ROOT = Path(__file__).resolve().parents[2]
NO_SCALING = (np.zeros(9), np.ones(9))
BENV2_FILE = Path.home() / "dataset" / "geobench2" / GB2_TASKS["benv2"]
BENV2_BYTES = 9_099_097_346  # size of the complete file
TREESATAI_FILE = Path.home() / "dataset" / "geobench2" / GB2_TASKS["treesatai"]
TREESATAI_BYTES = 1_771_492_601

# The synthetic GeoTIFFs below carry no map coordinates.
pytestmark = pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")


# ---- a tiny file in the tortilla layout: 200-byte header, the items, then a Parquet index ----


def tortilla(items: list[bytes], columns: dict) -> bytes:
    """items back to back after the header; the index holds each item's offset and length plus `columns`."""
    offsets = np.cumsum([200] + [len(b) for b in items])[:-1]
    index = pd.DataFrame({"tortilla:offset": offsets, "tortilla:length": [len(b) for b in items], **columns})
    footer = io.BytesIO()
    index.to_parquet(footer)
    body = b"".join(items)
    header = b"#y" + struct.pack("<QQ", 200 + len(body), footer.getbuffer().nbytes)
    return header.ljust(200, b"\0") + body + footer.getvalue()


def geotiff(array: np.ndarray) -> bytes:
    with rasterio.MemoryFile() as memory:
        with memory.open(driver="GTiff", count=array.shape[0], height=array.shape[1], width=array.shape[2],
                         dtype=array.dtype) as dst:
            dst.write(array)
        return memory.read()


def s2_tile(base: int, size: int = 8) -> np.ndarray:
    """12 channels; stored channel k is filled with base + 100 k."""
    return np.stack([np.full((size, size), base + 100 * k, dtype=np.uint16) for k in range(12)])


def sample(base: int) -> bytes:
    s1 = geotiff(np.zeros((2, 8, 8), dtype=np.float32))
    return tortilla([s1, geotiff(s2_tile(base))], {"tortilla:id": ["s1", "s2"]})


@pytest.fixture
def benv2_file(tmp_path):
    path = tmp_path / GB2_TASKS["benv2"]
    path.parent.mkdir(parents=True)
    path.write_bytes(tortilla(
        [sample(1000), sample(2000), sample(3000), sample(4000)],
        {
            "tortilla:data_split": ["train", "validation", "train", "test"],
            "labels": [["Pastures"], ["Urban fabric", "Marine waters"], ["Mixed forest"], ["Arable land"]],
        },
    ))
    return path


def test_a_split_holds_only_its_own_tiles_and_valid_means_validation(benv2_file):
    assert len(BigEarthNetV2(benv2_file, "train")) == 2
    assert len(BigEarthNetV2(benv2_file, "valid")) == 1
    assert len(BigEarthNetV2(benv2_file, "test")) == 1
    with pytest.raises(ValueError, match="split"):
        BigEarthNetV2(benv2_file, "val")


def test_a_sample_has_the_12_sentinel2_channels_as_stored_not_sentinel1(benv2_file):
    second_train_tile = BigEarthNetV2(benv2_file, "train")[1]

    assert len(second_train_tile.bands) == 12
    assert [int(band.data[0, 0]) for band in second_train_tile.bands] == [3000 + 100 * k for k in range(12)]
    assert second_train_tile.bands[0].data.shape == (8, 8)


def test_labels_are_a_0_1_vector_over_the_19_classes_in_the_loader_order(benv2_file):
    label = BigEarthNetV2(benv2_file, "valid")[0].label

    assert len(BENV2_CLASSES) == 19
    assert label.shape == (19,) and label.dtype == np.int64
    assert [BENV2_CLASSES[i] for i in np.flatnonzero(label)] == ["Urban fabric", "Marine waters"]


def test_benv2_goes_through_the_12_band_preprocessing_in_training_order(benv2_file):
    assert "benv2" in S2_LAYOUTS and "benv2" in MULTILABEL_TASKS
    x, label = GeoBenchS2(BigEarthNetV2(benv2_file, "valid"), "benv2", *NO_SCALING, size=8)[0]

    assert x.shape == (12, 8, 8)
    # Stored B1 ... B8, B8A, B9, B11, B12 -> B1 B5 B6 B7 at 0 4 5 6; B8A at 8; B8 at 7; B9 at 9; B11, B12 at 10, 11.
    assert x[3:, 0, 0].tolist() == [2000, 2400, 2500, 2600, 2800, 2700, 2900, 3000, 3100]
    assert isinstance(label, torch.Tensor) and label.sum() == 2


def test_find_gb2_task_gives_datasets_by_split_and_names_a_missing_file(benv2_file, tmp_path):
    task = find_gb2_task("benv2", benv2_file.parents[1])
    assert task.dataset_name == "benv2"
    assert len(task.get_dataset(split="train")) == 2

    with pytest.raises(SystemExit, match="geobench_benv2.tortilla"):
        find_gb2_task("benv2", tmp_path / "nowhere")


def test_a_file_that_is_not_a_tortilla_is_rejected(tmp_path):
    path = tmp_path / "broken.tortilla"
    path.write_bytes(b"not a tortilla file" * 20)
    with pytest.raises(ValueError, match="not a tortilla file"):
        BigEarthNetV2(path, "train")


def test_extract_features_finds_geobench2_tasks_in_the_gb2_folder(benv2_file):
    spec = importlib.util.spec_from_file_location("extract_features", ROOT / "benchmarking" / "scripts" / "extract_features.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    args = script.parse_args(["--task", "benv2", "--gb2-dir", str(benv2_file.parents[1]), "--fixed-rgb"])
    task = script.find_task(args.task, args.benchmark, args.benchmark_dir, args.gb2_dir)
    assert len(task.get_dataset(split="test")) == 1


# ---- TreeSatAI: the same file layout, another band order and other labels ----


@pytest.fixture
def treesatai_file(tmp_path):
    def tile(base):
        aerial = geotiff(np.zeros((4, 8, 8), dtype=np.uint8))
        s1 = geotiff(np.zeros((3, 8, 8), dtype=np.float32))
        return tortilla([aerial, s1, geotiff(s2_tile(base))], {"tortilla:id": ["aerial", "s1", "s2"]})

    path = tmp_path / GB2_TASKS["treesatai"]
    path.parent.mkdir(parents=True)
    path.write_bytes(tortilla(
        [tile(1000), tile(2000), tile(3000)],
        {
            "tortilla:data_split": ["train", "validation", "test"],
            # A genus can be listed twice, and with a share of 0; the GEO-Bench-2 loader counts it as present.
            "species_labels": [["Pinus"], ["Tilia", "Cleared", "Tilia"], ["Abies"]],
            "dist_labels": [[1.0], [0.6, 0.0, 0.4], [1.0]],
        },
    ))
    return path


def test_treesatai_labels_are_a_0_1_vector_over_the_15_classes_in_the_loader_order(treesatai_file):
    label = TreeSatAI(treesatai_file, "valid")[0].label

    assert len(TREESATAI_CLASSES) == 15 and list(TREESATAI_CLASSES) == sorted(TREESATAI_CLASSES)
    assert label.shape == (15,) and label.dtype == np.int64 and label.max() == 1
    assert [TREESATAI_CLASSES[i] for i in np.flatnonzero(label)] == ["Cleared", "Tilia"]


def test_treesatai_bands_are_brought_from_their_stored_order_to_the_training_order(treesatai_file):
    assert "treesatai" in MULTILABEL_TASKS
    raw = find_gb2_task("treesatai", treesatai_file.parents[1]).get_dataset(split="valid")
    x, label = GeoBenchS2(raw, "treesatai", *NO_SCALING, size=8)[0]

    assert x.shape == (12, 8, 8) and label.sum() == 2
    # Stored as B2 B3 B4 B8 B5 B6 B7 B8A B11 B12 B1 B9 = 2000, 2100, ... 3100.
    unit = rgb_to_unit(np.array([2200, 2100, 2000], dtype=np.float32))
    np.testing.assert_allclose(x[:3, 0, 0], (unit - np.array(SAT_MEAN)) / np.array(SAT_STD), rtol=1e-5)
    assert dict(zip(EXTRA_BANDS, x[3:, 0, 0].tolist())) == {
        "B1": 3000, "B5": 2400, "B6": 2500, "B7": 2600, "B8": 2300, "B8A": 2700, "B9": 3100, "B11": 2800, "B12": 2900,
    }


# ---- the real downloads ----


@pytest.mark.filterwarnings("ignore")
def test_real_benv2_splits_bands_and_labels():
    if not BENV2_FILE.is_file() or BENV2_FILE.stat().st_size != BENV2_BYTES:
        pytest.skip("BigEarthNet V2 (GEO-Bench-2) is not downloaded, or the download is incomplete")
    sizes = {split: len(BigEarthNetV2(BENV2_FILE, split)) for split in ("train", "valid", "test")}
    assert sizes == {"train": 20000, "valid": 4000, "test": 4000}

    raw = BigEarthNetV2(BENV2_FILE, "train")
    dataset = GeoBenchS2(raw, "benv2", *NO_SCALING, size=16)
    picks = np.linspace(0, len(raw) - 1, 30).astype(int)
    items = [dataset[int(i)] for i in picks]
    mean = dict(zip(EXTRA_BANDS, torch.stack([x[3:] for x, _ in items]).mean(dim=(0, 2, 3)).tolist()))

    for band in EXTRA_BANDS:
        assert 300 < mean[band] < 6000, (band, mean[band])  # reflectance x 10,000
    assert 0.8 < mean["B8A"] / mean["B8"] < 1.25
    assert 0.8 < mean["B9"] / mean["B8A"] < 1.25  # L2A: B9 is as bright as B8A
    assert mean["B1"] < mean["B5"] < mean["B6"] < mean["B7"]
    assert all(label.shape == (19,) and label.sum() >= 1 for _, label in items)


@pytest.mark.filterwarnings("ignore")
def test_real_treesatai_splits_bands_and_labels():
    if not TREESATAI_FILE.is_file() or TREESATAI_FILE.stat().st_size != TREESATAI_BYTES:
        pytest.skip("TreeSatAI (GEO-Bench-2) is not downloaded, or the download is incomplete")
    sizes = {split: len(TreeSatAI(TREESATAI_FILE, split)) for split in ("train", "valid", "test")}
    assert sizes == {"train": 4000, "valid": 1000, "test": 2000}

    raw = TreeSatAI(TREESATAI_FILE, "train")
    assert {name for names in raw.index["species_labels"] for name in names} == set(TREESATAI_CLASSES)
    dataset = GeoBenchS2(raw, "treesatai", *NO_SCALING, size=16)
    picks = np.linspace(0, len(raw) - 1, 30).astype(int)
    items = [dataset[int(i)] for i in picks]
    mean = dict(zip(EXTRA_BANDS, torch.stack([x[3:] for x, _ in items]).mean(dim=(0, 2, 3)).tolist()))

    # Forest, L2A: dark in B1, a steep red edge, near-infrared bands alike, B9 as bright as B8A, B12 below B11.
    assert 100 < mean["B1"] < mean["B5"] < mean["B6"] < mean["B7"] < 6000
    assert 0.8 < mean["B8A"] / mean["B8"] < 1.25
    assert 0.8 < mean["B9"] / mean["B8A"] < 1.25
    assert mean["B12"] < 0.7 * mean["B11"]
    assert all(label.shape == (15,) and label.sum() >= 1 for _, label in items)
