"""DINOv3's tokens for edges, the edge head and the edges of tiles it did not see, on made-up tiles."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarking import edge_head as eh
from benchmarking import segmentation as seg
from benchmarking.data import RGB_NORMS
from benchmarking.dataset_specs import DATASETS, IGNORE
from benchmarking.edges import average_precision, edge_labels
from benchmarking.resnet import RESNET_BANDS, build_resnet50, resnet_extract
from benchmarking.tests.test_data import FakeGeobenchDataset
from benchmarking.tests.test_probes import load_script
from benchmarking.tests.test_segmentation import TASK, checker, make_tile
from finetuning.data import rgb_to_unit
from misc.backbone import load_backbone


def made_up_edges(n=12, grid=4, size=16, seed=0):
    """Tokens that say on which column of the tile the edge runs: (tokens (n, grid, grid, D), edge, scored)."""
    column = np.random.default_rng(seed).integers(1, size, n)
    mask = (np.arange(size)[None, None] >= column[:, None, None]).repeat(size, 1).astype(np.uint8)
    tokens = mask.reshape(n, grid, size // grid, grid, size // grid).transpose(0, 1, 3, 2, 4).reshape(n, grid, grid, -1)
    return tokens.astype(np.float16), *edge_labels(mask)


def all_rows(n):
    return np.ones(n, dtype=bool)


# --- input and tokens -------------------------------------------------------


def test_tiles_give_the_same_input_as_the_segmentation_tiles_and_the_rgb_at_the_stored_size():
    images = [checker() % 200 + k for k in range(13)]
    tiles = FakeGeobenchDataset([make_tile(images, np.full((256, 256), 3))])
    for norm, (mean, std) in RGB_NORMS.items():
        image, rgb, mask, place = eh.EdgeTiles(tiles, TASK, size=512, norm=norm)[0]
        want, want_mask, want_place = seg.SegmentationTiles(
            tiles, TASK, size=512, bands="fixedrgb", rgb_mean=mean, rgb_std=std)[0]
        torch.testing.assert_close(image, want)
        torch.testing.assert_close(mask, want_mask)
        assert place == want_place
    np.testing.assert_allclose(rgb, rgb_to_unit(seg.raw_bands(tiles[0], TASK, ("B4", "B3", "B2"))))


def test_tokens_of_four_blocks_side_by_side_and_the_last_one_is_the_usual_output():
    torch.manual_seed(0)
    model = load_backbone("dinov3_vits16")
    images = torch.randn(2, 3, 64, 64)
    tokens = eh.block_tokens(model, images)

    assert eh.four_blocks(12) == [2, 5, 8, 11] and eh.four_blocks(24) == [5, 11, 17, 23]
    assert tokens.shape == (2, 4, 4, 4 * 384)
    torch.testing.assert_close(tokens[..., -384:], seg.dino_tokens(model, images))
    assert not tokens.requires_grad and not any(p.requires_grad for p in model.parameters())


def stored_tile(task, values):
    """One tile of a task whose stored band k has the constant value values[k]; only what EdgeTiles reads."""
    bands = [SimpleNamespace(data=np.full((128, 128), v)) for v in values]
    return SimpleNamespace(bands=bands, label=SimpleNamespace(data=np.ones((128, 128), dtype=int)), sample_name="x_1_0")


@pytest.mark.parametrize("task, missing", [(TASK, {"B10"}), ("pastis", {"B1", "B9", "B10"})])
def test_resnet_gets_reflectance_in_its_own_band_order_and_zero_for_missing_bands(task, missing):
    spec = DATASETS[task]
    values = np.arange(1, 14) * 10
    tiles = FakeGeobenchDataset([stored_tile(task, values)])
    image, rgb, _, _ = eh.EdgeTiles(tiles, task, size=64, model="resnet50")[0]

    assert image.shape == (13, 64, 64) and rgb.shape == (3, 128, 128)
    for channel, band in zip(image, RESNET_BANDS):
        want = 0 if band in missing else values[spec.storage_index(band)] * spec.to_reflectance / 10_000
        torch.testing.assert_close(channel, torch.full((64, 64), float(want)))
    bright, *_ = eh.EdgeTiles(FakeGeobenchDataset([stored_tile(task, values * 1000)]), task, size=64, model="resnet50")[0]
    assert bright.max() == 1


def test_resnet_tokens_are_the_four_stages_on_dinos_grid():
    torch.manual_seed(0)
    model = build_resnet50().eval().requires_grad_(False)
    images = torch.rand(1, 13, 128, 128)
    tokens = eh.resnet_tokens(model, images)  # stages of 32, 16, 8 and 4 cells per side
    assert tokens.shape == (1, 8, 8, 256 + 512 + 1024 + 2048) and not tokens.requires_grad

    stages = dict(zip(("stage1", "stage2", "stage3", "stage4"), tokens.split([256, 512, 1024, 2048], dim=3)))
    for name in ("stage1", "stage2", "stage3"):  # averaging down keeps the mean over the image
        torch.testing.assert_close(stages[name].mean(dim=(1, 2)), resnet_extract(model, images)[name], atol=1e-4, rtol=1e-3)
    x = model.maxpool(model.relu(model.bn1(model.conv1(images))))
    stage3 = model.layer3(model.layer2(model.layer1(x)))
    torch.testing.assert_close(stages["stage3"], stage3.permute(0, 2, 3, 1))


# --- head -------------------------------------------------------------------


@pytest.mark.parametrize("size", [128, 256])
def test_head_gives_one_score_per_pixel_of_the_stored_tile(size):
    head = eh.EdgeHead(torch.zeros(8), torch.ones(8), upsampling=size // 32)
    assert head(torch.randn(2, 32, 32, 8)).shape == (2, size, size)


def test_head_refuses_an_upsampling_that_is_no_power_of_two():
    with pytest.raises(ValueError):
        eh.EdgeHead(torch.zeros(8), torch.ones(8), upsampling=6)


def test_head_learns_an_edge_and_finds_it_on_new_tiles():
    tokens, edge, scored = made_up_edges(48)
    (head,) = eh.train_edge_heads(tokens, edge, scored, [(all_rows(48), 1e-2)], epochs=40, seed=0, device="cpu", batch=8)
    new_tokens, new_edge, new_scored = made_up_edges(12, seed=1)
    score = eh.predict_edges(head, new_tokens, device="cpu")

    assert score.shape == new_edge.shape and score.dtype == np.float16
    assert 0 <= score.min() and score.max() <= 1
    assert average_precision(score, new_edge, new_scored) > 0.95


def test_unscored_pixels_do_not_change_the_head():
    tokens, edge, scored = made_up_edges()
    scored = scored.copy()
    scored[:, 8:] = False
    other = np.where(scored, edge, ~edge)
    options = dict(epochs=2, seed=0, device="cpu", batch=4)
    a, b = (eh.predict_edges(eh.train_edge_heads(tokens, e, scored, [(all_rows(12), 1e-2)], **options)[0], tokens, "cpu")
            for e in (edge, other))
    np.testing.assert_array_equal(a, b)


def test_a_batch_without_scored_pixels_keeps_the_head_finite():
    tokens, edge, scored = made_up_edges(4)
    (head,) = eh.train_edge_heads(
        tokens, edge, np.zeros_like(scored), [(all_rows(4), 1e-2)], epochs=1, seed=0, device="cpu", batch=2)
    assert np.isfinite(eh.predict_edges(head, tokens, "cpu")).all()


def test_heads_trained_together_do_not_depend_on_each_other():
    tokens, edge, scored = made_up_edges()
    half = np.arange(12) < 6
    options = dict(epochs=2, seed=0, device="cpu", batch=4)
    alone = eh.train_edge_heads(tokens, edge, scored, [(half, 1e-2)], **options)[0]
    together = eh.train_edge_heads(tokens, edge, scored, [(~half, 1e-3), (half, 1e-2)], **options)[1]
    np.testing.assert_array_equal(eh.predict_edges(alone, tokens, "cpu"), eh.predict_edges(together, tokens, "cpu"))


# --- edges of unseen tiles --------------------------------------------------


def test_folds_keep_the_tiles_of_a_place_together_and_are_about_equal():
    places = np.repeat([f"p{i}" for i in range(23)], 3)
    fold = eh.place_folds(places, n=5, seed=0)
    assert all(len(set(fold[places == p])) == 1 for p in set(places))
    assert sorted(np.bincount(fold) // 3) == [4, 4, 5, 5, 5]


def test_a_head_never_sees_a_place_it_predicts():
    """Changing the labels and tokens of one fold must not change that fold's own heads: only its input may matter."""
    tokens, edge, scored = made_up_edges(20)
    places = np.repeat(np.arange(10), 2).astype(str)
    fold = eh.place_folds(places, n=5, seed=0)
    options = dict(lr=1e-2, epochs=2, seed=0, device="cpu", batch=4)
    before, _ = eh.cross_fitted_edges(tokens, edge, scored, places, **options)

    mine = fold == 0
    changed = np.where(mine[:, None, None], ~edge, edge)
    after, _ = eh.cross_fitted_edges(tokens, changed, scored, places, **options)
    np.testing.assert_array_equal(before[mine], after[mine])
    assert not np.array_equal(before[~mine], after[~mine])  # the other folds did learn from it


def test_the_same_seed_gives_the_same_edges():
    tokens, edge, scored = made_up_edges(10)
    options = dict(lr=1e-2, epochs=2, device="cpu", batch=4)
    a, b, other = (eh.cross_fitted_edges(tokens, edge, scored, np.arange(10).astype(str), seed=s, **options)[0]
                   for s in (0, 0, 1))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, other)


# --- script -----------------------------------------------------------------


class FourBlocks(torch.nn.Module):
    """Stands in for DINOv3: each block gives the mean of every 16 x 16 pixels."""

    blocks = range(24)

    def get_intermediate_layers(self, x, n):
        return [torch.nn.functional.avg_pool2d(x, 16).flatten(2).transpose(1, 2)] * len(n)


def script_with_made_up_tiles(monkeypatch):
    """The script on tiles with one vertical edge each; returns the script and the tiles."""
    script = load_script("predict_edges")
    rng = np.random.default_rng(0)
    tiles = {}
    for split, n in (("train", 10), ("valid", 3), ("test", 3)):
        samples = []
        for i in range(n):
            mask = np.ones((256, 256), dtype=int)
            mask[:, rng.integers(40, 200):] = 2
            mask[240:] = 0  # unlabelled
            samples.append(make_tile([mask * 60] * 13, mask, f"x_{split}{i}_0"))
        tiles[split] = FakeGeobenchDataset(samples)
    monkeypatch.setattr(script, "find_task", lambda *a: type("T", (), {"get_dataset": lambda self, split: tiles[split]})())
    monkeypatch.setattr(script, "load_backbone", lambda *a, **k: FourBlocks())
    return script, tiles


def test_script_stores_edges_of_every_split_and_scores_them(tmp_path, monkeypatch):
    script, _ = script_with_made_up_tiles(monkeypatch)
    args = ["--task", TASK, "--weights", "w-eadcf0ff.pth", "--device", "cpu", "--workers", "0", "--epochs", "1",
            "--out", str(tmp_path / "features"), "--results", str(tmp_path / "results")]
    script.main(args)

    folder = tmp_path / "features" / "edges" / TASK / "dinov3_vitl16-w-eadcf0ff-size512"
    for split, n in (("train", 10), ("valid", 3), ("test", 3)):
        assert np.load(folder / split / "tokens.npy").shape == (n, 32, 32, 12)
        saved = np.load(folder / split / "edges.npy")
        assert saved.shape == (n, 256, 256) and saved.dtype == np.float16
        labels = np.load(folder / split / "labels.npz")
        assert labels["masks"].shape == (n, 256, 256) and (labels["masks"][:, 240:] == IGNORE).all()
        assert np.load(folder / split / "rgb.npy").shape == (n, 3, 256, 256)

    result = json.loads((tmp_path / "results" / f"{TASK}.json").read_text())
    for edges in ("all", "between classes"):
        for split in ("valid", "test"):
            for method in ("dino", "sobel"):
                scores = result["scores"][edges][split][method]
                assert set(scores) == {"ap", "cell_ap", "f1_1px", "f1_2px"}
                assert 0 <= scores["ap"] <= 100
            assert 0 < result["edge_share"][edges][split]["pixels"] < 10
    assert (tmp_path / "results" / f"{TASK}.md").is_file() and (tmp_path / "results" / f"{TASK}-maps.png").is_file()

    # A second run takes the stored tokens; --limit keeps its own folder.
    monkeypatch.setattr(script, "load_backbone", None)
    script.main(args)
    with pytest.raises(TypeError):
        script.main([*args, "--limit", "2"])


def test_script_compares_dino_and_resnet50_on_the_same_tiles(tmp_path, monkeypatch):
    script, tiles = script_with_made_up_tiles(monkeypatch)
    monkeypatch.setattr(script, "load_resnet50", lambda path, device: build_resnet50().eval().requires_grad_(False))
    common = ["--task", TASK, "--device", "cpu", "--workers", "0", "--epochs", "1", "--limit", "5",
              "--out", str(tmp_path / "features"), "--results", str(tmp_path / "results")]
    dino, resnet = [*common, "--weights", "w-eadcf0ff.pth"], [*common, "--resnet50"]
    script.main(dino)
    with pytest.raises(SystemExit, match="resnet50"):  # its edges are not there yet
        script.main([*dino, "--compare"])
    script.main(resnet)
    folder = tmp_path / "features" / "edges" / TASK / "resnet50_ssl4eo_dino-allbands-size512-first5"
    assert np.load(folder / "train" / "tokens.npy").shape == (5, 32, 32, 3840)
    assert np.load(folder / "test" / "edges.npy").shape == (3, 256, 256)
    alone = json.loads((tmp_path / "results" / f"{TASK}-resnet50-first5.json").read_text())

    script.main([*dino, "--compare"])
    both = json.loads((tmp_path / "results" / f"{TASK}-dino-vs-resnet50-first5.json").read_text())
    scores = both["scores"]["all"]["test"]
    assert set(scores) == {"dino", "resnet50", "sobel"}
    assert scores["resnet50"] == alone["scores"]["all"]["test"]["resnet50"]
    difference = both["f1_2px_difference"]["all"]["test"]
    assert difference["diff"] == pytest.approx(scores["resnet50"]["f1_2px"]["f1"] - scores["dino"]["f1_2px"]["f1"])
    assert difference["low"] <= difference["high"]
    assert (tmp_path / "results" / f"{TASK}-dino-vs-resnet50-first5-maps.png").is_file()

    with np.load(folder / "valid" / "labels.npz") as saved:
        np.savez(folder / "valid" / "labels.npz", masks=saved["masks"][::-1], places=saved["places"][::-1])
    with pytest.raises(ValueError, match="valid"):
        script.main([*dino, "--compare"])


def test_script_takes_one_model():
    script = load_script("predict_edges")
    for wrong in ([], ["--weights", "w.pth", "--resnet50"], ["--resnet50", "--compare"], ["--resnet50", "--norm", "imagenet"]):
        with pytest.raises(SystemExit):
            script.parse_args(["--task", TASK, *wrong])


def test_f1_difference_has_an_interval_over_places():
    script = load_script("predict_edges")
    rng = np.random.default_rng(0)
    predicted = np.full(40, 100)
    worse, better = (np.stack([hits, predicted, hits, predicted], axis=1)
                     for hits in (rng.integers(40, 60, 40), rng.integers(60, 80, 40)))
    places = np.repeat(np.arange(20), 2)
    same = script.bootstrap_f1(worse, worse, places)
    assert same == {"diff": 0, "low": 0, "high": 0}
    gain = script.bootstrap_f1(worse, better, places)
    assert gain["diff"] == pytest.approx(100 * (better[:, 0].sum() - worse[:, 0].sum()) / 4000)
    assert 0 < gain["low"] < gain["diff"] < gain["high"]
