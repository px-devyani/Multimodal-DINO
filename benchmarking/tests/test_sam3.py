"""SAM 3's patch tokens and outlines, with stand-ins for the model; no weights needed."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarking import sam3
from benchmarking.segmentation import SegmentationTiles
from benchmarking.tests.test_data import FakeGeobenchDataset
from benchmarking.tests.test_probes import load_script
from benchmarking.tests.test_segmentation import TASK, checker, make_tile


@pytest.fixture(scope="module")
def tiny_encoder():
    from transformers.models.sam3.configuration_sam3 import Sam3ViTConfig
    from transformers.models.sam3.modeling_sam3 import Sam3ViTModel

    torch.manual_seed(0)
    config = Sam3ViTConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, global_attn_indexes=[1])
    return Sam3ViTModel(config).eval()


class NumberedTokens(torch.nn.Module):
    """Stands in for the encoder: token i of the 72 x 72 is the number i, twice."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, images):
        tokens = torch.arange(72.0 * 72)[None, :, None].repeat(len(images), 1, 2)
        return SimpleNamespace(last_hidden_state=tokens)


def test_tokens_are_averaged_to_the_grid_row_by_row():
    tokens = sam3.sam3_tokens(NumberedTokens(), torch.zeros(2, 3, 1008, 1008), grid=8)

    assert tokens.shape == (2, 8, 8, 2)
    want = torch.arange(72.0 * 72).reshape(8, 9, 8, 9).mean(dim=(1, 3))  # 9 x 9 tokens per cell
    torch.testing.assert_close(tokens[1, ..., 0], want)


@pytest.mark.parametrize("grid", [16, 32])
def test_the_real_architecture_gives_the_asked_grid_also_if_72_is_no_multiple_of_it(tiny_encoder, grid):
    tokens = sam3.sam3_tokens(tiny_encoder, torch.rand(1, 3, 1008, 1008), grid)

    assert tokens.shape == (1, grid, grid, 32) and tokens.isfinite().all()


def test_the_input_is_rgb_from_minus_1_to_1():
    tiles = FakeGeobenchDataset([make_tile([checker()] * 13, np.ones((256, 256)))])
    x = SegmentationTiles(tiles, TASK, size=sam3.SAM3_SIZE, bands="fixedrgb",
                          rgb_mean=sam3.SAM3_MEAN, rgb_std=sam3.SAM3_STD)[0][0]

    assert x.shape == (3, 1008, 1008)
    assert x.min() == pytest.approx(-1, abs=1e-3) and x.max() == pytest.approx(1, abs=1e-3)


def test_the_loaded_encoder_is_frozen(tiny_encoder, monkeypatch):
    import transformers

    whole = SimpleNamespace(vision_encoder=SimpleNamespace(backbone=tiny_encoder))
    monkeypatch.setattr(transformers.Sam3Model, "from_pretrained", lambda *a, **k: whole)
    model = sam3.load_sam3_encoder("cpu")

    assert not model.training and not any(p.requires_grad for p in model.parameters())


def test_script_caches_sam3_tokens_at_both_scales(tmp_path, monkeypatch):
    script = load_script("diagnose_segmentation")
    tiles = FakeGeobenchDataset([make_tile([checker()] * 13, np.ones((256, 256)))])
    monkeypatch.setattr(script, "find_task", lambda *a: SimpleNamespace(get_dataset=lambda split: tiles))
    monkeypatch.setattr(script, "load_sam3_encoder", lambda device: NumberedTokens())
    common = ["--features", "sam3", "--device", "cpu", "--workers", "0", "--out", str(tmp_path)]
    script.main(common)
    script.main([*common, "--scale", "2"])

    folder = tmp_path / "segmentation" / TASK
    for tag, grid in (("sam3-fixedrgb-size1008-grid16", 16), ("sam3-fixedrgb-size1008-grid32", 32)):
        tokens = np.load(folder / tag / "test.npy")
        assert tokens.shape == (1, grid, grid, 2) and tokens.dtype == np.float16
    assert (folder / "labels" / "test.npz").is_file()


# ---- outlines ----


def box(top, left, bottom, right, size=32):
    mask = np.zeros((size, size), dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def test_a_smaller_mask_lies_on_top_whatever_the_order():
    field, pond = box(0, 0, 32, 32), box(8, 8, 18, 18)

    for masks in ([field, pond], [pond, field]):
        segments = sam3.masks_to_segments(masks, (32, 32))
        assert segments[10, 10] != segments[0, 0] and segments.min() > 0
        assert np.array_equal(segments == segments[10, 10], pond)


def test_separate_parts_of_one_mask_are_separate_segments():
    segments = sam3.masks_to_segments([box(0, 0, 32, 10) | box(0, 20, 32, 32)], (32, 32))

    assert len({segments[0, 0], segments[0, 15], segments[0, 25]}) == 3 and segments[0, 15] == 0


def test_a_mask_cut_in_two_by_a_smaller_one_gives_two_segments():
    segments = sam3.masks_to_segments([box(0, 0, 32, 32), box(0, 12, 32, 16)], (32, 32))

    assert len(np.unique(segments)) == 3 and segments[0, 0] != segments[0, 31]


def test_small_areas_and_ground_without_a_mask_are_0_and_numbers_have_no_gaps():
    segments = sam3.masks_to_segments([box(0, 0, 7, 9), box(10, 0, 18, 8), box(20, 20, 32, 32)], (32, 32))

    assert segments[0, 0] == 0 and segments[0, 31] == 0  # 63 px, and no mask
    assert np.unique(segments).tolist() == [0, 1, 2] and (segments == segments[10, 0]).sum() == 64
    assert segments.dtype == np.uint16


def test_a_tile_without_masks_is_all_0():
    segments = sam3.masks_to_segments([], (32, 32))

    assert segments.shape == (32, 32) and not segments.any()


class OneMaskPerTile:
    """Stands in for the mask generator: outlines the pixels where red is brightest, and notes what it got."""

    def __init__(self, stop_after=None):
        self.images, self.options, self.stop_after = [], [], stop_after

    def __call__(self, image, **options):
        if len(self.images) == self.stop_after:
            raise KeyboardInterrupt
        self.images.append(np.asarray(image))
        self.options.append(options)
        return {"masks": [torch.from_numpy(self.images[-1][..., 0] == self.images[-1][..., 0].max())]}


def test_the_generator_gets_rgb_as_8_bit_and_the_chosen_settings():
    generator = OneMaskPerTile()
    rgb = np.stack([np.full((8, 8), v, dtype=np.float32) for v in (1.0, 0.5, 0.0)])
    masks = sam3.sam3_masks(generator, rgb)

    assert generator.images[0].shape == (8, 8, 3) and generator.images[0].dtype == np.uint8
    assert generator.images[0][0, 0].tolist() == [255, 128, 0]
    assert masks.shape == (1, 8, 8) and masks.dtype == bool and masks.all()
    want = {"points_per_crop": 16, "pred_iou_thresh": 0.5, "stability_score_thresh": 0.7}
    assert want.items() <= generator.options[0].items()


def segment_tiles(n):
    """Tile i is bright in red on its first 16 + i rows, has crop 1 + i % 9 everywhere and a place of its own."""
    tiles = []
    for i in range(n):
        red = np.where(np.arange(32)[:, None] < 16 + i, 60, 10) * np.ones((1, 32))
        images = [np.full((32, 32), 5)] * 3 + [red] + [np.full((32, 32), 5)] * 9  # B4 is stored fourth
        tiles.append(make_tile(images, np.full((32, 32), 1 + i % 9), name=f"tile_{i}_0"))
    return FakeGeobenchDataset(tiles)


@pytest.fixture
def run_script(tmp_path, monkeypatch):
    script = load_script("predict_sam3_segments")

    def run(generator, *extra, out="out", tiles=7):
        data = segment_tiles(tiles)
        monkeypatch.setattr(script, "find_task", lambda *a: SimpleNamespace(get_dataset=lambda split: data))
        monkeypatch.setattr(script, "load_sam3_generator", lambda device: generator)
        script.main(["--splits", "test", "--part-size", "3", "--device", "cpu", "--out", str(tmp_path / out), *extra])
        files = sorted((tmp_path / out).rglob("test.npz"))
        return dict(np.load(files[0])) if files else None

    return run


def test_script_stores_segments_with_the_classes_places_and_rows_of_the_tiles(run_script):
    saved = run_script(OneMaskPerTile())

    assert saved["rows"].tolist() == list(range(7)) and saved["places"].tolist() == [f"tile_{i}" for i in range(7)]
    assert saved["segments"].shape == (7, 32, 32)
    assert [(s > 0).sum() for s in saved["segments"]] == [32 * (16 + i) for i in range(7)]
    assert saved["classes"][:, 0, 0].tolist() == list(range(7))  # stored label 1 is class 0


def test_a_stopped_run_continues_and_gives_the_same_file(run_script):
    whole = run_script(OneMaskPerTile(), out="whole")
    with pytest.raises(KeyboardInterrupt):
        run_script(OneMaskPerTile(stop_after=5), out="stopped")
    rest = OneMaskPerTile()
    continued = run_script(rest, out="stopped")

    assert len(rest.images) == 4  # the first part of 3 was kept, the unfinished second one is done again
    assert whole.keys() == continued.keys() and all(np.array_equal(whole[k], continued[k]) for k in whole)


def test_a_finished_split_is_not_run_again(run_script):
    run_script(OneMaskPerTile())
    again = OneMaskPerTile()
    run_script(again)

    assert not again.images


def test_limit_draws_the_same_random_tiles_each_time_and_keeps_them_apart_from_a_full_run(run_script, tmp_path):
    first = run_script(OneMaskPerTile(), "--limit", "4", out="a")
    second = run_script(OneMaskPerTile(), "--limit", "4", out="b")
    run_script(OneMaskPerTile(), out="a")

    assert len(set(first["rows"].tolist())) == 4 and np.array_equal(first["rows"], second["rows"])
    assert [(s > 0).sum() for s in first["segments"]] == [32 * (16 + i) for i in first["rows"]]
    assert len(list((tmp_path / "a").rglob("test.npz"))) == 2
