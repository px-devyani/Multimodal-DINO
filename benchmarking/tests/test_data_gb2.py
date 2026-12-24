import importlib.util
import io
import struct
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import rasterio
import torch

from benchmarking.data import SAT_MEAN, SAT_STD
from benchmarking.data_gb2 import (
    BENV2_CLASSES, GB2_TASKS, TREESATAI_CLASSES, BigEarthNetV2, BurnScars, CloudSEN12, FieldsOfTheWorld, TreeSatAI,
    find_gb2_task,
)
from benchmarking.data_s2 import MULTILABEL_TASKS, S2_LAYOUTS, GeoBenchS2
from benchmarking.dataset_specs import DATASETS, IGNORE
from benchmarking.segmentation import SegmentationTiles
from benchmarking.tests.test_probes import load_script
from benchmarking.tests.test_segmentation import PatchMeans
from finetuning.data import EXTRA_BANDS, rgb_to_unit

ROOT = Path(__file__).resolve().parents[2]
NO_SCALING = (np.zeros(9), np.ones(9))
BENV2_FILE = Path.home() / "dataset" / "geobench2" / GB2_TASKS["benv2"]
BENV2_BYTES = 9_099_097_346  # size of the complete file
TREESATAI_FILE = Path.home() / "dataset" / "geobench2" / GB2_TASKS["treesatai"]
TREESATAI_BYTES = 1_771_492_601
CLOUDSEN12_FILE = Path.home() / "dataset" / "geobench2" / GB2_TASKS["cloudsen12"]
CLOUDSEN12_BYTES = 9_944_531_349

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


# ---- CloudSEN12: an image and a mask ----


@pytest.fixture
def cloudsen12_file(tmp_path):
    """Four 512 px tiles: 14 channels (12 bands, aerosol, water vapour), the last 3 rows and columns padding."""

    def tile(base):
        image = np.stack([np.full((512, 512), base + 100 * k, dtype=np.uint16) for k in range(14)])
        mask = np.repeat(np.arange(4, dtype=np.uint8), 128)[None, :, None].repeat(512, axis=2)
        for array in (image, mask):
            array[:, 509:], array[:, :, 509:] = 0, 0  # as in the file: the padding is labelled 0, "clear"
        return tortilla([geotiff(image), geotiff(mask)], {"tortilla:id": ["s2l2a", "target"]})

    path = tmp_path / GB2_TASKS["cloudsen12"]
    path.parent.mkdir(parents=True)
    names = ["ROI_1__20180101T1_A", "ROI_1__20190101T1_A", "ROI_2__20180101T1_B", "ROI_3__20180101T1_C"]
    path.write_bytes(tortilla([tile(1000), tile(2000), tile(3000), tile(4000)], {
        "tortilla:id": names, "tortilla:data_split": ["train", "train", "validation", "test"]}))
    return path


def test_cloudsen12_gives_image_mask_and_name_of_a_tile(cloudsen12_file):
    train = CloudSEN12(cloudsen12_file, "train")
    second = train[1]

    assert len(train) == 2 and second.sample_name == "ROI_1__20190101T1_A"
    assert [int(band.data[0, 0]) for band in second.bands] == [2000 + 100 * k for k in range(14)]
    assert second.label.data.shape == (512, 512)


def test_cloudsen12_padding_has_no_label_and_dates_of_a_place_belong_together(cloudsen12_file):
    train = CloudSEN12(cloudsen12_file, "train")
    x, mask, place = SegmentationTiles(train, "cloudsen12", *NO_SCALING, size=512, bands="finetuned")[0]

    assert (mask[509:] == IGNORE).all() and (mask[:, 509:] == IGNORE).all()
    assert mask[[0, 128, 256, 508], 0].tolist() == [0, 1, 2, 3] and not (mask[:509, :509] == IGNORE).any()
    assert DATASETS["cloudsen12"].class_names == ("Clear", "Thick cloud", "Thin cloud", "Cloud shadow")
    assert place == SegmentationTiles(train, "cloudsen12", size=512, bands="fixedrgb")[1][2]
    # Stored B1 ... B8, B8A, B9, B11, B12; aerosol and water vapour after them are not used.
    assert dict(zip(EXTRA_BANDS, x[3:, 0, 0].tolist())) == {
        "B1": 1000, "B5": 1400, "B6": 1500, "B7": 1600, "B8": 1700, "B8A": 1800, "B9": 1900, "B11": 2000, "B12": 2100,
    }


def test_the_segmentation_script_reads_cloudsen12_from_the_gb2_folder(cloudsen12_file, tmp_path, monkeypatch):
    script = load_script("diagnose_segmentation")
    monkeypatch.setattr(script, "load_backbone", lambda *a, **k: PatchMeans(16))
    script.main(["--task", "cloudsen12", "--features", "dino", "--weights", "w.pth", "--device", "cpu", "--workers", "0",
                 "--gb2-dir", str(cloudsen12_file.parents[1]), "--out", str(tmp_path)])

    folder = tmp_path / "segmentation" / "cloudsen12"
    assert np.load(folder / "dinov3_vitl16-w-fixedrgb-size512" / "train.npy").shape == (2, 32, 32, 5)
    assert np.load(folder / "labels" / "valid.npz")["places"].tolist() == ["ROI_2"]


# ---- Burn Scars, Fields of the World, PASTIS-R ----


def seg_tiles(split, task, size, bands="finetuned"):
    return SegmentationTiles(split, task, *NO_SCALING, size=size, bands=bands)


def write(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_burn_scars_reflectance_missing_bands_no_data_and_overlapping_tiles(tmp_path):
    image = np.stack([np.full((512, 512), 0.1 * (k + 1), dtype=np.float32) for k in range(6)])
    mask = np.ones((1, 512, 512), dtype=np.int16)
    mask[0, 0], mask[0, 1] = -1, 0
    item = tortilla([geotiff(image), geotiff(mask)], {"tortilla:id": ["image", "label"]})
    # The second tile overlaps the first; the third has the same corner in another projection.
    corners = [(0.0, 0.0), (3000.0, 0.0), (0.0, 0.0), (15360.0, 40000.0)]
    path = write(tmp_path / "burn.tortilla", tortilla([item] * 4, {
        "tortilla:id": [f"sample_{i}" for i in range(4)], "tortilla:data_split": ["train"] * 4,
        "stac:crs": ["EPSG:32610", "EPSG:32610", "EPSG:32611", "EPSG:32610"],
        "stac:raster_shape": [[512, 512]] * 4,
        "stac:geotransform": [[x, 30.0, 0.0, y, 0.0, -30.0] for x, y in corners]}))
    tiles = seg_tiles(BurnScars(path, "train"), "burn_scars", 512)
    x, mask, _ = tiles[0]

    extra = dict(zip(EXTRA_BANDS, x[3:, 5, 5].tolist()))
    assert extra == pytest.approx({**dict.fromkeys(EXTRA_BANDS, 0), "B8A": 4000, "B11": 5000, "B12": 6000})
    assert mask[:3, 0].tolist() == [IGNORE, 0, 1]
    places = [tiles[i][2] for i in range(4)]
    assert places[0] == places[1] and len(set(places)) == 3


def fotw_file(tmp_path) -> Path:
    def item(base):
        windows = [np.stack([np.full((256, 256), date + 100 * k, dtype=np.uint16) for k in range(4)])
                   for date in (base, 9000)]
        windows[0][:, 0, 0] = 0
        semantic = np.repeat(np.arange(4, dtype=np.uint8), 64)[None, :, None].repeat(256, axis=2)
        return tortilla([geotiff(a) for a in (*windows, np.full_like(semantic, 7), semantic)],
                        {"tortilla:id": ["win_a", "win_b", "instance_mask", "semantic_3class_mask"]})

    return write(tmp_path / "fotw.tortilla", tortilla([item(1500), item(1500), item(800)], {
        "tortilla:data_split": ["train"] * 3, "stac:time_start": [2021.0, 2022.0, 2022.0],
        "aoi_id": ["g6_00063_14", "g6_00063_2", "g6_00063_14"], "country": ["denmark", "denmark", "luxembourg"]}))


def test_fields_of_the_world_uses_the_first_date_and_removes_the_2022_offset(tmp_path):
    dataset = FieldsOfTheWorld(fotw_file(tmp_path), "train")

    assert [[int(b.data[9, 9]) for b in dataset[i].bands] for i in range(3)] == [
        [1500, 1600, 1700, 1800], [500, 600, 700, 800], [1, 1, 1, 100]]  # a dark pixel is not "no data"
    assert all(b.data[0, 0] == 0 for b in dataset[1].bands)  # and "no data" stays that


def test_fields_of_the_world_bands_labels_and_places(tmp_path):
    tiles = seg_tiles(FieldsOfTheWorld(fotw_file(tmp_path), "train"), "fotw", 256)
    x, mask, _ = tiles[0]

    assert dict(zip(EXTRA_BANDS, x[3:, 9, 9].tolist())) == {**dict.fromkeys(EXTRA_BANDS, 0), "B8": 1800}
    assert mask[[0, 64, 128, 192], 0].tolist() == [0, 1, 2, IGNORE]
    assert [tiles[i][2] for i in range(3)] == ["denmark_g6_00063", "denmark_g6_00063", "luxembourg_g6_00063"]


def test_every_tile_of_india_and_rwanda_is_a_place_of_its_own(tmp_path):
    """Their ids have no part for the place: g0_0934 and g0_1324 can be 1,000 km apart."""
    path = write(tmp_path / "fotw.tortilla", tortilla([b""] * 4, {
        "tortilla:data_split": ["train"] * 4, "aoi_id": ["g0_0934", "g0_1324", "1592804", "1592698"],
        "country": ["india", "india", "rwanda", "rwanda"]}))
    dataset = FieldsOfTheWorld(path, "train")

    assert len({DATASETS["fotw"].place_of(dataset.sample_name(i)) for i in range(4)}) == 4


def hdf5(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as f:
        f["data"] = array
    return buffer.getvalue()


@pytest.fixture
def pastis_folder(tmp_path):
    """Two parts of one patch each; six dates, of which the fourth is the clearest usable one."""
    dates = np.array([20180601, 20190401, 20190510, 20190601, 20190701, 20190901])
    series = np.stack([np.stack([np.full((128, 128), 100 * t + 10 * k + 1, dtype=np.int16) for k in range(10)])
                       for t in range(6)])
    series[2, 2, :20] = 5000  # cloudy
    series[3, 2, :5] = 5000  # a little cloudy
    series[4] = -10000  # nothing was measured
    series[3, :, 0, 0] = -10000
    semantic = np.zeros((3, 128, 128), dtype=np.uint8)
    semantic[0, 0], semantic[0, 1], semantic[1:] = 19, 18, 77
    item = tortilla([hdf5(series), hdf5(semantic)], {"tortilla:id": ["s2", "semantic"]})
    for part, split, patch in ((0, "train", "10000"), (1, "train", "10001")):
        write(tmp_path / "pastis" / f"geobench_pastis.000{part}.part.tortilla", tortilla(
            [item], {"tortilla:data_split": [split], "patch_id": [patch], "dates": [dates]}))
    return tmp_path


def test_pastis_reads_all_parts_and_the_clearest_date_of_the_season(pastis_folder):
    dataset = find_gb2_task("pastis", pastis_folder).get_dataset(split="train")

    assert [dataset[i].sample_name for i in range(2)] == ["10000", "10001"]
    # 1 June 2019: not the empty date, not a date outside May to August 2019, even if those have no bright pixel.
    assert [int(b.data[60, 60]) for b in dataset[0].bands] == [301 + 10 * k for k in range(10)]
    assert all(b.data[0, 0] == 0 for b in dataset[0].bands)


def test_pastis_bands_and_labels(pastis_folder):
    x, mask, _ = seg_tiles(find_gb2_task("pastis", pastis_folder).get_dataset("train"), "pastis", 128)[0]

    assert dict(zip(EXTRA_BANDS, x[3:, 60, 60].tolist())) == {
        "B1": 0, "B5": 331, "B6": 341, "B7": 351, "B8": 361, "B8A": 371, "B9": 0, "B11": 381, "B12": 391}
    assert mask[:3, 0].tolist() == [IGNORE, 18, 0]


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


@pytest.mark.filterwarnings("ignore")
def test_real_cloudsen12_splits_bands_and_labels():
    if not CLOUDSEN12_FILE.is_file() or CLOUDSEN12_FILE.stat().st_size != CLOUDSEN12_BYTES:
        pytest.skip("CloudSEN12 (GEO-Bench-2) is not downloaded, or the download is incomplete")
    splits = {split: CloudSEN12(CLOUDSEN12_FILE, split) for split in ("train", "valid", "test")}
    assert {split: len(d) for split, d in splits.items()} == {"train": 4000, "valid": 535, "test": 975}
    places = {s: {DATASETS["cloudsen12"].place_of(n) for n in d.index["tortilla:id"]} for s, d in splits.items()}
    assert {s: len(p) for s, p in places.items()} == {"train": 1623, "valid": 107, "test": 195}
    assert not places["train"] & places["valid"] and not (places["train"] | places["valid"]) & places["test"]

    dataset = SegmentationTiles(splits["train"], "cloudsen12", *NO_SCALING, size=512, bands="finetuned")
    items = [dataset[int(i)] for i in np.linspace(0, len(dataset) - 1, 30)]
    clear = torch.cat([x[3:, mask == 0] for x, mask, _ in items], dim=1)
    median = dict(zip(EXTRA_BANDS, clear.median(dim=1).values.tolist()))

    # Clear ground, L2A: dark in B1, a red edge, near-infrared bands alike, B9 as bright as B8A.
    assert 100 < median["B1"] < median["B5"] < median["B6"] < median["B7"] < 6000
    assert 0.8 < median["B8A"] / median["B8"] < 1.25 and 0.8 < median["B9"] / median["B8A"] < 1.25
    assert all((mask[509:] == IGNORE).all() and (mask[:509, :509] <= 3).all() for _, mask, _ in items)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("task, size, sizes, places", [
    ("burn_scars", 512, (524, 160, 120), None),
    ("fotw", 256, (4000, 1000, 2000), (1992, 716, 1103)),
    ("pastis", 128, (1455, 482, 496), (1455, 482, 496)),
])
def test_real_segmentation_files(task, size, sizes, places):
    folder = Path.home() / "dataset" / "geobench2"
    if not list(folder.glob(GB2_TASKS[task])):
        pytest.skip(f"{task} (GEO-Bench-2) is not downloaded")
    splits = [find_gb2_task(task, folder).get_dataset(split) for split in ("train", "valid", "test")]
    assert tuple(len(d) for d in splits) == sizes
    if places:
        place_of = DATASETS[task].place_of
        assert tuple(len({place_of(d.sample_name(i)) for i in range(len(d))}) for d in splits) == places

    tiles = seg_tiles(splits[0], task, size)
    x = torch.stack([tiles[int(i)][0] for i in np.linspace(0, len(tiles) - 1, 24)])
    # Reflectance x 10,000 on every task: vegetation in the near infrared, and RGB neither black nor saturated.
    nir = x[:, 3 + EXTRA_BANDS.index("B8A" if task == "burn_scars" else "B8")]
    assert 1000 < nir[nir != 0].median() < 5000
    unit = x[:, :3] * torch.tensor(SAT_STD)[:, None, None] + torch.tensor(SAT_MEAN)[:, None, None]
    assert 0.05 < unit.median() < 0.6
