"""Segmentation samples, patch tokens and IoU, on made-up tiles."""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from geobench.dataset import Band, Sample, SegmentationClasses, sentinel2_13_bands

from benchmarking import segmentation as seg
from benchmarking.data import IMAGENET_MEAN, IMAGENET_STD, SAT_MEAN, SAT_STD
from benchmarking.data_s2 import S2_LAYOUTS, GeoBenchS2
from benchmarking.dataset_specs import DATASETS
from benchmarking.panopticon import S2_WAVELENGTHS_NM
from benchmarking.tests.test_data import FakeGeobenchDataset
from benchmarking.tests.test_features import make_run
from benchmarking.tests.test_probes import load_script
from finetuning.data import EXTRA_BANDS, rgb_to_unit

TASK = "m-SA-crop-type"
BANDS = 12
NO_SCALING = (np.zeros(BANDS), np.ones(BANDS))


def make_tile(images, mask, name="ref_south_africa_crops_competition_v1_train_labels_2226_1"):
    """images (13, H, W) in storage order, mask (H, W)."""
    info = sentinel2_13_bands[0]
    bands = [Band(data=np.asarray(i, dtype=np.int16), band_info=info, spatial_resolution=10) for i in images]
    label_info = SegmentationClasses("label", spatial_resolution=10, n_classes=10)
    label = Band(data=np.asarray(mask, dtype=np.int16), band_info=label_info, spatial_resolution=10)
    return Sample(bands=bands, label=label, sample_name=name)


def checker(size=256, cells=16):
    """A different value in every cell of a cells x cells grid, row by row: 0, 1, 2, ..."""
    return np.kron(np.arange(cells * cells).reshape(cells, cells), np.ones((size // cells,) * 2)).astype(int)


# ---- samples ----


def test_bands_come_from_their_storage_index_and_the_cloud_band_is_not_used():
    tile = make_tile([np.full((8, 8), 10 + k) for k in range(13)], np.ones((8, 8)))
    x, _, _ = seg.SegmentationTiles(FakeGeobenchDataset([tile]), TASK, *NO_SCALING, size=8)[0]

    # B4 B3 B2, then B1 B5 B6 B7 B8A B8 B9 B11 B12, stored as B1..B8, B8A, B9, B11, B12, cloud probability.
    stored = np.array([13, 12, 11, 10, 14, 15, 16, 18, 17, 19, 20, 21])
    np.testing.assert_allclose(x[:, 0, 0], stored * 10_000 / 255, rtol=1e-5)  # 8 bit -> reflectance x 10,000


@pytest.mark.parametrize("bands, keep", [("rgb", slice(0, 3)), ("nonrgb", slice(3, None))])
def test_a_band_subset_is_cut_from_the_all_band_tile(bands, keep):
    stats = (100.0 + np.arange(BANDS), 10.0 + np.arange(BANDS))
    tiles = FakeGeobenchDataset([make_tile([np.full((8, 8), 10 + k) for k in range(13)], np.ones((8, 8)))])
    whole = seg.SegmentationTiles(tiles, TASK, *stats, size=8)
    part = seg.SegmentationTiles(tiles, TASK, *stats, size=8, bands=bands)

    assert torch.equal(part[0][0], whole[0][0][keep]) and torch.equal(part.chn_ids, whole.chn_ids[keep])
    assert whole.chn_ids[0] == pytest.approx(S2_WAVELENGTHS_NM["B4"])


def test_dino_gets_rgb_on_the_fixed_scale():
    tile = make_tile([np.full((8, 8), 10 + k) for k in range(13)], np.ones((8, 8)))
    x, _, _ = seg.SegmentationTiles(FakeGeobenchDataset([tile]), TASK, size=8, bands="fixedrgb")[0]

    rgb = np.array([13, 12, 11], dtype=np.float32) * 10_000 / 255
    np.testing.assert_allclose(x[:, 0, 0], (rgb_to_unit(rgb) - np.array(SAT_MEAN)) / np.array(SAT_STD), rtol=1e-4)
    assert x.shape == (3, 8, 8)


def random_tile():
    """13 random channels with a few pixels without data, and a mask."""
    rng = np.random.default_rng(0)
    return make_tile(rng.integers(0, 234, size=(13, 32, 32)), rng.integers(0, 10, size=(32, 32)))


EXTRA_STATS = (1500.0 + 100 * np.arange(9), 800.0 + 10 * np.arange(9))
IMAGENET = {"rgb_mean": IMAGENET_MEAN, "rgb_std": IMAGENET_STD}


@pytest.mark.parametrize("norm", [{}, IMAGENET])
def test_the_finetuned_model_gets_the_classification_input_of_the_same_bands(monkeypatch, norm):
    """Channel order, scale, z-scoring, missing pixels and resizing as in GeoBenchS2, bit for bit."""
    storage = {band: DATASETS[TASK].storage_index(band) for band in DATASETS[TASK].names}
    monkeypatch.setitem(S2_LAYOUTS, TASK, (DATASETS[TASK].to_reflectance, storage))
    tile = random_tile()
    want, _ = GeoBenchS2([SimpleNamespace(bands=tile.bands, label=0)], TASK, *EXTRA_STATS, size=48, **norm)[0]
    x, y, _ = seg.SegmentationTiles(FakeGeobenchDataset([tile]), TASK, *EXTRA_STATS, size=48, bands="finetuned", **norm)[0]

    assert x.shape == (12, 48, 48) and y.shape == (32, 32)
    assert torch.equal(x, want)


def test_the_finetuned_input_starts_with_the_baselines_and_rgb_only_has_nothing_else():
    tiles = FakeGeobenchDataset([random_tile()])
    baseline = seg.SegmentationTiles(tiles, TASK, size=32, bands="fixedrgb")[0][0]
    every = seg.SegmentationTiles(tiles, TASK, *EXTRA_STATS, size=32, bands="finetuned")[0][0]
    rgb_only = seg.SegmentationTiles(tiles, TASK, *EXTRA_STATS, size=32, bands="finetuned-rgb")[0][0]

    assert torch.equal(every[:3], baseline) and torch.equal(rgb_only[:3], baseline)
    assert every[3:].abs().sum() > 0 and rgb_only.shape == (12, 32, 32) and not rgb_only[3:].any()


def test_the_imagenet_norm_changes_only_the_rgb_channels():
    tiles = FakeGeobenchDataset([random_tile()])
    sat = seg.SegmentationTiles(tiles, TASK, *EXTRA_STATS, size=32, bands="finetuned")[0][0]
    web = seg.SegmentationTiles(tiles, TASK, *EXTRA_STATS, size=32, bands="finetuned", **IMAGENET)[0][0]
    baseline = seg.SegmentationTiles(tiles, TASK, size=32, bands="fixedrgb", **IMAGENET)[0][0]

    assert torch.equal(web[3:], sat[3:]) and torch.equal(web[:3], baseline)
    unit = sat[:3] * torch.tensor(SAT_STD)[:, None, None] + torch.tensor(SAT_MEAN)[:, None, None]
    want = (unit - torch.tensor(IMAGENET_MEAN)[:, None, None]) / torch.tensor(IMAGENET_STD)[:, None, None]
    torch.testing.assert_close(web[:3], want, atol=1e-5, rtol=0)


def test_a_band_the_dataset_lacks_is_zero_for_the_finetuned_model(monkeypatch):
    spec = DATASETS[TASK]
    without = dataclasses.replace(spec, channels=tuple(c for c in spec.channels if c.name != "B6"))
    tiles = FakeGeobenchDataset([random_tile()])
    whole = seg.SegmentationTiles(tiles, TASK, *EXTRA_STATS, size=32, bands="finetuned")[0][0]
    monkeypatch.setitem(DATASETS, "no-b6", without)
    x = seg.SegmentationTiles(tiles, "no-b6", *EXTRA_STATS, size=32, bands="finetuned")[0][0]

    b6 = 3 + EXTRA_BANDS.index("B6")
    others = [k for k in range(12) if k != b6]
    assert not x[b6].any() and whole[b6].any() and torch.equal(x[others], whole[others])


def test_no_data_label_becomes_ignore_and_classes_start_at_zero():
    mask = np.zeros((8, 8), dtype=int)
    mask[:4], mask[4:, :4] = 1, 9
    tiles = FakeGeobenchDataset([make_tile(np.ones((13, 8, 8)), mask)])
    _, y, _ = seg.SegmentationTiles(tiles, TASK, *NO_SCALING, size=8)[0]

    assert y.dtype == torch.uint8
    assert y[0, 0] == 0 and y[7, 0] == 8 and y[7, 7] == seg.IGNORE


def test_image_and_mask_stay_aligned_when_the_image_is_resized():
    """The class border must sit at the same share of the tile in the 224 px image and in the 256 px mask."""
    left = np.zeros((256, 256), dtype=int)
    left[:64, :192] = 1  # not symmetric, so a flip or a transpose shows
    x, y, _ = seg.SegmentationTiles(
        FakeGeobenchDataset([make_tile([100 * left + 1] * 13, left + 1)]), TASK, *NO_SCALING, size=224)[0]

    assert x.shape == (12, 224, 224) and y.shape == (256, 256)
    bright = F.interpolate((x[:1] > x.mean()).float()[None], size=(256, 256))[0, 0]
    assert torch.equal(bright.bool(), y == 1)


def test_the_place_is_the_name_without_the_date_number():
    names = ["ref_south_africa_crops_competition_v1_train_labels_2226_1",
             "ref_south_africa_crops_competition_v1_train_labels_2226_4",
             "ref_south_africa_crops_competition_v1_train_labels_0514_1"]
    places = [DATASETS[TASK].place_of(n) for n in names]

    assert places[0] == places[1] != places[2]


# ---- tokens ----


class PatchMeans(torch.nn.Module):
    """Stands in for both models: each token is the mean of its patch, repeated 5 times, row by row."""

    def __init__(self, patch):
        super().__init__()
        self.patch = patch

    def tokens(self, images):
        return F.avg_pool2d(images[:, :1], self.patch).flatten(1)[:, :, None].repeat(1, 1, 5)

    def forward_features(self, images):
        return {"x_norm_patchtokens": self.tokens(images)}

    def get_intermediate_layers(self, x, n=1, return_class_token=False):
        return ((self.tokens(x["imgs"]), None),)


def test_both_models_give_the_same_16_x_16_grid_row_by_row():
    tiles = FakeGeobenchDataset([make_tile([checker()] * 13, np.ones((256, 256)))])
    pan = seg.SegmentationTiles(tiles, TASK, *NO_SCALING, size=224)
    dino = seg.SegmentationTiles(tiles, TASK, size=256, bands="fixedrgb")
    a = seg.panopticon_tokens(PatchMeans(14), pan[0][0][None], pan.chn_ids)
    b = seg.dino_tokens(PatchMeans(16), dino[0][0][None])

    assert a.shape == b.shape == (1, 16, 16, 5)
    want = torch.arange(256.0).reshape(16, 16) * 10_000 / 255
    assert torch.allclose(a[0, 1:-1, 1:-1, 0], want[1:-1, 1:-1], rtol=0.02)  # resizing blurs the cell borders
    unclipped = want * 3.5 / 10_000 < 1
    torch.testing.assert_close(b[0, ..., 0][unclipped] * SAT_STD[0] + SAT_MEAN[0], want[unclipped] * 3.5 / 10_000)


def test_the_real_dino_backbone_gives_16_x_16_tokens_at_256(tiny_backbone):
    assert seg.dino_tokens(tiny_backbone, torch.rand(1, 3, 256, 256)).shape == (1, 16, 16, 384)


def test_an_untrained_adapter_gives_the_baselines_tokens(tiny_backbone):
    """At step 0 the extra bands and LoRA add nothing, so any later difference comes from the finetuning."""
    import copy

    from finetuning.model import build_model

    tiles = FakeGeobenchDataset([random_tile()])
    baseline = seg.SegmentationTiles(tiles, TASK, size=64, bands="fixedrgb")[0][0][None]
    every = seg.SegmentationTiles(tiles, TASK, *EXTRA_STATS, size=64, bands="finetuned")[0][0][None]
    want = seg.dino_tokens(tiny_backbone, baseline)
    adapted = build_model(copy.deepcopy(tiny_backbone), n_extra=9, lora_blocks=range(2))

    assert want.shape == (1, 4, 4, 384)
    torch.testing.assert_close(seg.dino_tokens(adapted, every), want, atol=1e-5, rtol=0)


# ---- IoU ----


def test_iou_by_hand():
    ignore = seg.IGNORE
    mask = np.array([[0, 0, 1, 1], [0, ignore, 1, ignore]])
    pred = np.array([[0, 1, 1, 1], [0, 0, 0, 2]])

    confusion = seg.confusion_matrix(pred, mask, 3)

    assert confusion.tolist() == [[2, 1, 0], [1, 2, 0], [0, 0, 0]]  # rows: truth; the two ignored pixels are gone
    iou = seg.iou_per_class(confusion)
    np.testing.assert_allclose(iou[:2], [2 / 4, 2 / 4])
    assert np.isnan(iou[2])  # neither in the truth nor predicted
    assert seg.mean_iou(confusion) == pytest.approx(0.5)


# ---- the script ----


def test_script_caches_tokens_masks_and_places(tmp_path, monkeypatch):
    script = load_script("diagnose_segmentation")
    names = [f"ref_south_africa_crops_competition_v1_train_labels_{p}_{d}" for p, d in ((1, 0), (1, 1), (2, 0))]
    tiles = FakeGeobenchDataset(
        [make_tile([checker() % 200 + i] * 13, np.full((256, 256), i), n) for i, n in enumerate(names)])
    monkeypatch.setattr(script, "find_task", lambda *a: type("T", (), {"get_dataset": lambda self, split: tiles})())
    monkeypatch.setattr(script, "load_panopticon", lambda device: PatchMeans(14))
    monkeypatch.setattr(script, "load_backbone", lambda *a, **k: PatchMeans(16))
    common = ["--device", "cpu", "--workers", "0", "--batch-size", "2", "--out", str(tmp_path)]

    script.main(["--features", "dino", "--weights", "w-eadcf0ff.pth", *common])
    for bands in ("all", "rgb"):
        script.main(["--features", bands, *common])

    folder = tmp_path / "segmentation" / TASK
    for tag in ("dinov3_vitl16-w-eadcf0ff-fixedrgb-size256", "panopticon_vitb14-allbands", "panopticon_vitb14-rgb"):
        tokens = np.load(folder / tag / "test.npy")
        assert tokens.shape == (3, 16, 16, 5) and tokens.dtype == np.float16
    labels = np.load(folder / "labels" / "test.npz")
    assert labels["masks"].shape == (3, 256, 256) and labels["masks"][:, 0, 0].tolist() == [seg.IGNORE, 0, 1]
    assert labels["places"][0] == labels["places"][1] != labels["places"][2]
    assert json.loads((folder / "panopticon_band_stats.json").read_text())["bands"][:3] == ["B4", "B3", "B2"]


def test_script_caches_a_finetuned_runs_tokens_with_all_bands_and_with_rgb_only(tmp_path, monkeypatch):
    from finetuning.data import extra_band_stats

    script = load_script("diagnose_segmentation")
    run, _, teacher = make_run(tmp_path)
    tiles = FakeGeobenchDataset([make_tile([checker() % 200 + k for k in range(13)], np.ones((256, 256)))])
    monkeypatch.setattr(script, "find_task", lambda *a: type("T", (), {"get_dataset": lambda self, split: tiles})())
    common = ["--features", "adapter", "--adapter", str(run), "--device", "cpu", "--workers", "0", "--out", str(tmp_path)]
    script.main(common)
    script.main([*common, "--adapter-bands", "rgb"])

    folder = tmp_path / "segmentation" / TASK
    for tag, bands in (("run_a-teacher-step7-size256", "finetuned"), ("run_a-teacher-step7-rgbonly-size256", "finetuned-rgb")):
        x = seg.SegmentationTiles(tiles, TASK, *extra_band_stats(tmp_path), size=256, bands=bands)[0][0][None]
        want = seg.dino_tokens(teacher, x).numpy().astype(np.float16)
        np.testing.assert_allclose(np.load(folder / tag / "test.npy"), want, atol=2e-3)

    for wrong in (["--features", "adapter"], ["--features", "all", "--adapter", str(run)],
                  ["--features", "all", "--adapter-bands", "rgb"]):
        with pytest.raises(SystemExit):
            script.parse_args(wrong)


def test_script_normalises_rgb_as_the_model_was_trained(tmp_path, monkeypatch):
    from finetuning.data import extra_band_stats

    script = load_script("diagnose_segmentation")
    run, _, teacher = make_run(tmp_path)
    config = json.loads((run / "config.json").read_text())
    (run / "config.json").write_text(json.dumps({**config, "norm": "imagenet"}))
    tiles = FakeGeobenchDataset([make_tile([checker() % 200 + k for k in range(13)], np.ones((256, 256)))])
    monkeypatch.setattr(script, "find_task", lambda *a: type("T", (), {"get_dataset": lambda self, split: tiles})())
    monkeypatch.setattr(script, "load_backbone", lambda *a, **k: PatchMeans(16))
    common = ["--device", "cpu", "--workers", "0", "--out", str(tmp_path)]
    script.main(["--features", "adapter", "--adapter", str(run), *common])  # the norm comes from the run
    script.main(["--features", "dino", "--weights", "w-8aa4cbdd.pth", "--norm", "imagenet", *common])

    folder = tmp_path / "segmentation" / TASK
    x = seg.SegmentationTiles(tiles, TASK, *extra_band_stats(tmp_path), size=256, bands="finetuned", **IMAGENET)[0][0][None]
    saved = np.load(folder / "run_a-teacher-step7-size256" / "test.npy")
    np.testing.assert_allclose(saved, seg.dino_tokens(teacher, x).numpy().astype(np.float16), atol=2e-3)
    saved = np.load(folder / "dinov3_vitl16-w-8aa4cbdd-fixedrgb-imagenetnorm-size256" / "test.npy")
    np.testing.assert_allclose(saved, seg.dino_tokens(PatchMeans(16), x).numpy(), atol=2e-3)

    for other in (["--features", "adapter", "--adapter", str(run)], ["--features", "all"], ["--diagnose"]):
        with pytest.raises(SystemExit):
            script.parse_args([*other, "--norm", "imagenet"])


def test_script_enlarges_dinos_input_at_scale_2(tmp_path, monkeypatch):
    script = load_script("diagnose_segmentation")
    tiles = FakeGeobenchDataset([make_tile([checker()] * 13, np.ones((256, 256)))])
    monkeypatch.setattr(script, "find_task", lambda *a: type("T", (), {"get_dataset": lambda self, split: tiles})())
    monkeypatch.setattr(script, "load_backbone", lambda *a, **k: PatchMeans(16))
    script.main(["--features", "dino", "--weights", "w.pth", "--scale", "2", "--device", "cpu", "--workers", "0",
                 "--out", str(tmp_path)])

    tokens = np.load(tmp_path / "segmentation" / TASK / "dinov3_vitl16-w-fixedrgb-size512" / "test.npy")
    assert tokens.shape == (1, 32, 32, 5)


@pytest.mark.parametrize("wrong", [
    ["--features", "all", "--scale", "2"], ["--diagnose", "--scale", "2"], ["--features", "sam3", "--scale", "3"],
    ["--features", "sam3", "--weights", "w.pth"], ["--features", "sam3", "--norm", "imagenet"],
])
def test_script_refuses_options_that_do_not_go_together(wrong):
    with pytest.raises(SystemExit):
        load_script("diagnose_segmentation").parse_args(wrong)


# ---- the diagnosis: head, regions, bootstrap ----


def test_head_learns_classes_from_tokens_and_ignores_unlabelled_pixels():
    rng = torch.Generator().manual_seed(0)
    patch_class = torch.randint(0, 3, (24, 4, 4), generator=rng)
    tokens = F.one_hot(patch_class, 3).float() * 5 + 100 + torch.randn(24, 4, 4, 3, generator=rng) * 0.1
    masks = patch_class.repeat_interleave(16, 1).repeat_interleave(16, 2).to(torch.uint8)
    masks[:, :, :8] = seg.IGNORE

    head = seg.train_head(tokens, masks, 3, lr=3e-2, weight_decay=0.0, epochs=60, seed=0)
    pred = seg.predict_masks(head, tokens, 64)

    assert pred.shape == (24, 64, 64) and pred.dtype == torch.uint8
    centre = slice(8, None, 16)  # away from the patch borders, where the upsampling mixes two patches
    assert (pred[:, centre, centre] == patch_class).float().mean() > 0.98


def test_the_head_settings_are_chosen_on_places_the_head_did_not_see():
    places = np.array(["a", "a", "b", "b", "c", "d", "e", "e"])
    holdout = seg.holdout_places(places, seed=0)

    assert 0 < holdout.sum() < len(places)
    assert not set(places[holdout]) & set(places[~holdout])


def test_boundary_band_of_a_two_region_mask():
    mask = np.zeros((1, 16, 16), dtype=np.uint8)
    mask[:, :, 8:] = 1
    boundary = seg.boundary_band(mask, width=3)

    assert boundary[0].all(axis=0).tolist() == [5 <= col <= 10 for col in range(16)]
    assert not boundary[0][:, :5].any() and not boundary[0][:, 11:].any()  # the tile's own edge is no boundary


def test_boundary_and_interior_cover_every_labelled_pixel_once():
    blocks = np.random.default_rng(0).choice([0, 1, seg.IGNORE], size=(2, 4, 4))
    mask = blocks.repeat(16, 1).repeat(16, 2).astype(np.uint8)
    parts = seg.pixel_groups(mask)

    np.testing.assert_array_equal(parts["boundary"].astype(int) + parts["interior"], mask != seg.IGNORE)
    sizes = sum(parts[name].astype(int) for name in parts if name.startswith("size"))
    np.testing.assert_array_equal(sizes, mask != seg.IGNORE)


def test_size_of_an_area_counts_its_connected_pixels():
    mask = np.full((1, 64, 64), seg.IGNORE, dtype=np.uint8)
    mask[0, :10, :10] = 2  # 100 pixels
    mask[0, 20:40, 20:40] = 2  # 400 pixels, same class, not connected to the first
    size = seg.area_sizes(mask)

    assert size[0, 0, 0] == 100 and size[0, 30, 30] == 400 and size[0, 63, 63] == 0


def test_confusions_of_a_tile_count_only_the_chosen_pixels():
    mask = np.array([[[0, 1], [1, seg.IGNORE]], [[1, 1], [0, 0]]], dtype=np.uint8)
    pred = np.array([[[0, 0], [1, 1]], [[1, 0], [0, 1]]], dtype=np.uint8)
    chosen = np.array([[[True, True], [False, True]], [[True, True], [True, True]]])

    assert seg.tile_confusions(pred, mask, 2).tolist() == [[[1, 0], [1, 1]], [[1, 1], [1, 1]]]
    assert seg.tile_confusions(pred, mask, 2, chosen)[0].tolist() == [[1, 0], [1, 0]]


def test_bootstrap_resamples_whole_places():
    """Each place has one tile where A is perfect and one where B is, so every resample of places is a draw.
    Resampling tiles instead would give an interval around 0."""
    good, bad = np.array([[8, 0], [0, 8]]), np.array([[4, 4], [4, 4]])
    a, b = np.stack([good, bad] * 5)[None], np.stack([bad, good] * 5)[None]  # one seed
    places = np.repeat(list("vwxyz"), 2)

    same = seg.bootstrap_iou(a, b, places, n=200)
    assert np.allclose(same["miou"]["diff"], 0) and np.allclose([same["miou"]["low"], same["miou"]["high"]], 0)
    tilewise = seg.bootstrap_iou(a, b, np.arange(10).astype(str), n=200)
    assert tilewise["miou"]["low"] < -1 and tilewise["miou"]["high"] > 1

    better = seg.bootstrap_iou(np.stack([bad] * 10)[None], np.stack([good] * 10)[None], places, n=50)
    assert better["miou"]["diff"] == pytest.approx(100 * (1 - 1 / 3))
    assert better["iou"]["diff"].shape == (2,)


def test_patch_targets_are_the_band_means_of_each_patch_row_by_row():
    tiles = FakeGeobenchDataset([make_tile([checker() * (k + 1) % 251 + 1 for k in range(13)], np.ones((256, 256)))])
    targets, names = seg.patch_targets(tiles, TASK, workers=0)

    assert targets.shape == (1, 256, len(names)) and names[:3] == ["B4", "B3", "B2"]
    b4 = (np.arange(256) * 4 % 251 + 1) * 10_000 / 255  # stored at index 3
    b8 = (np.arange(256) * 8 % 251 + 1) * 10_000 / 255  # stored at index 7
    np.testing.assert_allclose(targets[0, :, 0], b4, rtol=1e-4)
    np.testing.assert_allclose(targets[0, :, names.index("NDVI")], (b8 - b4) / (b8 + b4), atol=1e-4)


def test_r2_difference_between_two_models_resamples_places():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(20, 256, 2))
    result = seg.bootstrap_r2(y + 0.5 * rng.normal(size=y.shape), y.copy(), y, np.repeat(np.arange(10), 2), n=50)

    np.testing.assert_allclose(result["b"], 1)
    np.testing.assert_allclose(result["a"], 0.75, atol=0.03)
    assert (result["low"] > 0.2).all() and (result["high"] < 0.3).all()


def test_script_diagnoses_cached_tokens(tmp_path, monkeypatch):
    script = load_script("diagnose_segmentation")
    rng = np.random.default_rng(0)
    folder, tiles = tmp_path / "segmentation" / TASK, {}
    for split, n in (("train", 12), ("valid", 6), ("test", 6)):
        classes = rng.integers(0, 9, size=(n, 16, 16))
        masks = classes.repeat(16, 1).repeat(16, 2).astype(np.uint8)
        names = [f"x_{split}{i // 2}_{i}" for i in range(n)]
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        np.savez(folder / "labels" / f"{split}.npz", masks=masks, places=[DATASETS[TASK].place_of(x) for x in names])
        tiles[split] = FakeGeobenchDataset(
            [make_tile([m + 1 + k for k in range(13)], m + 1, x) for m, x in zip(masks.astype(int), names)])
        for tag, noise in zip(script.feature_tags(), (0.1, 0.1, 5, 5)):
            (folder / tag).mkdir(exist_ok=True)
            tokens = np.eye(9)[classes] + noise * rng.normal(size=(n, 16, 16, 9))
            np.save(folder / tag / f"{split}.npy", tokens.astype(np.float16))
    task = type("T", (), {"get_dataset": lambda self, split: tiles[split]})()
    monkeypatch.setattr(script, "find_task", lambda *a: task)

    results = tmp_path / "results"
    script.main(["--diagnose", "--device", "cpu", "--workers", "0", "--out", str(tmp_path), "--results", str(results),
                 "--epochs", "2", "--seeds", "0", "1", "--bootstrap", "20"])

    saved = json.loads((results / f"{TASK}.json").read_text())
    assert set(saved["scores"]) == {"dino", "all", "rgb", "nonrgb", "dino+all", "dino+rgb", "dino+nonrgb"}
    assert len(saved["scores"]["dino"]["valid"]["miou_per_seed"]) == 2
    overlap = saved["error_overlap"]["valid"]
    assert sum(overlap[k]["share"] for k in ("both", "only_a", "only_b", "neither")) == pytest.approx(100)
    assert (results / f"{TASK}.md").is_file() and (results / f"{TASK}-maps.png").is_file()


def test_every_class_gets_its_own_map_colour_also_with_19_classes():
    script = load_script("diagnose_segmentation")

    for n in (2, 9, 19):
        colours = script.class_colours(n)
        assert len({colours(k) for k in range(n)}) == n
    assert script.class_colours(9)(0) == plt_tab10(0)  # up to ten classes the published colours stay


def plt_tab10(k):
    import matplotlib.pyplot as plt

    return plt.get_cmap("tab10")(k)
