"""The segmentation ResNet that also gets an edge map, on made-up tiles."""

import copy
import json

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from benchmarking import resnet_segmentation as rs
from benchmarking.dataset_specs import DATASETS, IGNORE
from benchmarking.edges import edge_labels, sobel_edges
from benchmarking.resnet import RESNET_BANDS, build_resnet50
from benchmarking.tests.test_data import FakeGeobenchDataset
from benchmarking.tests.test_edge_head import stored_tile
from benchmarking.tests.test_probes import load_script
from benchmarking.tests.test_segmentation import TASK, make_tile


@pytest.fixture(scope="module")
def backbone():
    torch.manual_seed(0)
    return build_resnet50()


# --- tiles ------------------------------------------------------------------


@pytest.mark.parametrize("task, missing", [(TASK, {"B10"}), ("pastis", {"B1", "B9", "B10"})])
def test_tiles_hold_the_bands_in_the_resnets_order_and_the_edges_last(task, missing):
    values, spec = np.arange(1, 14) * 10, DATASETS[task]
    tiles = FakeGeobenchDataset([stored_tile(task, values)])
    x, mask, place = rs.EdgeSegmentationTiles(tiles, task, np.full((1, 128, 128), 0.25, dtype=np.float16), size=64)[0]

    assert x.shape == (14, 64, 64) and x.dtype == torch.float32
    for channel, band in zip(x, RESNET_BANDS):
        want = 0 if band in missing else values[spec.storage_index(band)] * spec.to_reflectance / 10_000
        torch.testing.assert_close(channel, torch.full((64, 64), float(want)))
    torch.testing.assert_close(x[-1], torch.full((64, 64), 0.25))
    assert mask.shape == (128, 128) and mask.dtype == torch.uint8  # the stored size


def test_tiles_without_edges_have_an_empty_edge_channel():
    tiles = FakeGeobenchDataset([stored_tile(TASK, np.arange(1, 14))])
    assert not rs.EdgeSegmentationTiles(tiles, TASK, None, size=64)[0][0][-1].any()


def test_tiles_refuse_edges_of_another_number_of_tiles():
    tiles = FakeGeobenchDataset([stored_tile(TASK, np.arange(1, 14))])
    with pytest.raises(ValueError, match="2 edge maps for 1 tiles"):
        rs.EdgeSegmentationTiles(tiles, TASK, np.zeros((2, 128, 128)), size=64)


def test_flips_and_turns_move_image_edges_and_mask_together():
    marker = torch.arange(64.0).reshape(8, 8)
    x, mask = marker.repeat(14, 1, 1), marker.to(torch.uint8)
    seen = set()
    torch.manual_seed(0)
    for _ in range(100):
        new_x, new_mask = rs.flip_and_turn(x, mask)
        assert all(torch.equal(channel, new_mask.float()) for channel in new_x)
        seen.add(tuple(new_mask.flatten().tolist()))
    assert len(seen) == 8  # every way to put a square on itself


# --- model ------------------------------------------------------------------


@pytest.mark.parametrize("stored", [128, 256])
def test_model_gives_class_scores_at_the_stored_size(backbone, stored):
    model = rs.EdgeResNet(backbone, n_classes=5).eval()
    assert model(torch.rand(1, 14, 256, 256), size=stored).shape == (1, 5, stored, stored)


def test_model_starts_with_every_pretrained_weight_and_no_use_of_the_edges(backbone):
    model = rs.EdgeResNet(backbone, n_classes=5)
    ours = model.encoder.state_dict()
    assert ours.keys() == backbone.state_dict().keys()
    for name, value in backbone.state_dict().items():
        torch.testing.assert_close(ours[name], value)
    for block in model.up:
        assert not block[0].weight[:, -1].any() and block[0].weight[:, :-1].any()


@pytest.mark.parametrize("trained_stages, frozen", [
    (4, {"conv1", "bn1"}), (3, {"conv1", "bn1", "layer1"}), (1, {"conv1", "bn1", "layer1", "layer2", "layer3"})])
def test_only_the_last_stages_and_the_decoder_are_trained(backbone, trained_stages, frozen):
    model = rs.EdgeResNet(backbone, n_classes=5, trained_stages=trained_stages).train()
    for name, part in model.encoder.named_children():
        assert all(p.requires_grad == (name not in frozen) for p in part.parameters()), name
        assert all(m.training == (name not in frozen) for m in part.modules() if isinstance(m, torch.nn.BatchNorm2d)), name
    for part in (model.up, model.classify):
        assert all(p.requires_grad for p in part.parameters())


def test_model_refuses_a_number_of_stages_the_resnet_does_not_have(backbone):
    with pytest.raises(ValueError):
        rs.EdgeResNet(backbone, n_classes=5, trained_stages=5)


def test_a_thin_edge_survives_when_the_edge_map_is_made_smaller():
    edge = torch.zeros(1, 1, 256, 256)
    edge[..., 100] = 0.9
    small = rs.shrink_edges(edge, (16, 16))
    assert small.shape == (1, 1, 16, 16)
    torch.testing.assert_close(small[0, 0, :, 6], torch.full((16,), 0.9))  # column 100 is in cell 6
    assert small.sum() == pytest.approx(16 * 0.9)


def test_the_encoder_does_not_see_the_edges(backbone):
    model = rs.EdgeResNet(backbone, n_classes=3).eval()
    seen = []
    model.encoder.conv1.register_forward_hook(lambda module, inputs, output: seen.append(inputs[0]))
    x = torch.rand(1, 14, 64, 64)
    model(x, 64)
    assert torch.equal(seen[0], x[:, :13])


def test_edges_do_not_matter_at_the_start_and_do_after_a_training_step(backbone):
    torch.manual_seed(0)
    model = rs.EdgeResNet(backbone, n_classes=3).eval()
    x = torch.rand(2, 14, 64, 64)
    other = x.clone()
    other[:, 13] = torch.rand(2, 64, 64)
    torch.testing.assert_close(model(x, 64), model(other, 64), rtol=0, atol=0)

    optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    rs.masked_cross_entropy(model(x, 64), torch.randint(0, 3, (2, 64, 64))).backward()
    optimiser.step()
    assert all(block[0].weight[:, -1].any() for block in model.up)  # at every step of the decoder
    assert not torch.equal(model(x, 64), model(other, 64))


# --- training ---------------------------------------------------------------


def test_loss_ignores_unlabelled_pixels_and_is_zero_without_labels():
    scores = torch.randn(2, 3, 8, 8)
    target = torch.randint(0, 3, (2, 8, 8))
    target[:, 4:] = IGNORE
    want = torch.nn.functional.cross_entropy(scores[:, :, :4], target[:, :4])
    torch.testing.assert_close(rs.masked_cross_entropy(scores, target), want)
    assert rs.masked_cross_entropy(scores, torch.full((2, 8, 8), IGNORE)) == 0


class HalfTiles(Dataset):
    """Tiles of noise with two classes. Only the edge channel says where one ends and the other begins."""

    def __init__(self, n=8, with_edges=True):
        rng = torch.Generator().manual_seed(0)
        self.x = torch.rand(n, 14, 64, 64, generator=rng)
        self.x[:, 13] = 0
        self.mask = torch.zeros(n, 64, 64, dtype=torch.uint8)
        for i, column in enumerate(torch.randint(16, 48, (n,), generator=rng).tolist()):
            self.mask[i, :, column:] = 1
            if with_edges:
                self.x[i, 13, :, column - 1 : column + 1] = 1

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.mask[i], "place"


def test_training_fits_a_few_tiles_and_leaves_the_backbone_alone(backbone):
    before = copy.deepcopy(backbone.state_dict())
    tiles = HalfTiles()
    model = rs.train_segmenter(backbone, tiles, n_classes=2, lr=1e-3, epochs=25, seed=0, device="cpu", batch=4, workers=0)
    pred = rs.predict_classes(model, tiles, device="cpu", batch=4, workers=0)
    assert pred.shape == (8, 64, 64) and pred.dtype == np.uint8
    assert (pred == tiles.mask.numpy()).mean() > 0.9
    for name, value in backbone.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_training_changes_the_last_stages_and_not_the_frozen_ones(backbone):
    model = rs.train_segmenter(
        backbone, HalfTiles(), n_classes=2, lr=1e-3, epochs=1, seed=0, device="cpu", batch=4, workers=0, trained_stages=2)
    for name, value in backbone.state_dict().items():  # with the running means of the batch norms
        frozen = name.split(".")[0] in ("conv1", "bn1", "layer1", "layer2")
        assert torch.equal(model.encoder.state_dict()[name], value) == frozen, name


def test_the_same_seed_gives_the_same_model(backbone):
    options = dict(n_classes=2, lr=1e-3, epochs=1, device="cpu", batch=4, workers=0)
    a, b, other = (rs.train_segmenter(backbone, HalfTiles(), seed=s, **options).classify.weight for s in (0, 0, 1))
    assert torch.equal(a, b) and not torch.equal(a, other)


# --- script -----------------------------------------------------------------


@pytest.fixture
def prepared(tmp_path, monkeypatch, backbone):
    """(script, its arguments, folder with the edge maps): tiles of two classes, and what predict_edges.py stores for them."""
    script = load_script("segment_with_edges")
    rng, tiles, folder = np.random.default_rng(0), {}, tmp_path / "edges"
    for split, n in (("train", 10), ("valid", 4), ("test", 4)):
        samples, masks = [], []
        for i in range(n):
            stored = np.ones((256, 256), dtype=int)
            stored[:, rng.integers(60, 200):] = 2
            stored[250:] = 0  # unlabelled
            samples.append(make_tile([stored * 60] * 13, stored, f"x_{split}{i // 2}_{i}"))
            masks.append(DATASETS[TASK].to_classes(stored))
        tiles[split] = FakeGeobenchDataset(samples)
        (folder / split).mkdir(parents=True)
        np.savez(folder / split / "labels.npz", masks=np.stack(masks), places=[f"x_{split}{i // 2}" for i in range(n)])
        np.save(folder / split / "rgb.npy", rng.random((n, 3, 256, 256)).astype(np.float16))
        np.save(folder / split / "edges.npy", rng.random((n, 256, 256)).astype(np.float16))
    monkeypatch.setattr(script, "find_task", lambda *a: type("T", (), {"get_dataset": lambda self, split: tiles[split]})())
    monkeypatch.setattr(script, "load_resnet50", lambda path: backbone)
    monkeypatch.setattr(script, "LEARNING_RATES", (1e-3, 3e-3))
    args = ["--task", TASK, "--edges", str(folder), "--device", "cpu", "--workers", "0", "--epochs", "1", "--seeds", "0",
            "--batch-size", "4", "--bootstrap", "20", "--results", str(tmp_path / "results")]
    return script, args, folder


def test_each_variant_gets_its_own_edge_map(prepared):
    script, _, folder = prepared
    assert script.edge_maps(folder, "valid", "none") is None
    np.testing.assert_array_equal(script.edge_maps(folder, "valid", "dino"), np.load(folder / "valid" / "edges.npy"))
    rgb = np.load(folder / "valid" / "rgb.npy").astype(np.float32)
    np.testing.assert_allclose(script.edge_maps(folder, "valid", "sobel")[2], sobel_edges(rgb[2]), atol=1e-3)
    masks = np.load(folder / "valid" / "labels.npz")["masks"]
    np.testing.assert_array_equal(script.edge_maps(folder, "valid", "true"), edge_labels(masks)[0])


def test_script_stops_without_edge_maps_or_with_those_of_other_tiles(prepared):
    script, args, folder = prepared
    with np.load(folder / "valid" / "labels.npz") as saved:
        masks, places = saved["masks"], saved["places"]
    np.savez(folder / "valid" / "labels.npz", masks=masks[::-1], places=places)
    with pytest.raises(ValueError, match="valid"):
        script.main(args)
    (folder / "test" / "edges.npy").unlink()
    with pytest.raises(SystemExit, match="predict_edges.py"):
        script.main(args)


def test_learning_rate_is_picked_on_train_places_that_were_not_trained_on(prepared, monkeypatch):
    script, args, folder = prepared
    trained, scored = [], []

    def places_of(tiles):
        return {tiles[i][2] for i in range(len(tiles))}

    def train(backbone, tiles, n_classes, lr, *rest, **options):
        assert tiles.dataset.augment
        trained.append(places_of(tiles))
        return lr

    def predict(lr, tiles, *rest, **options):
        assert not tiles.dataset.augment
        scored.append(places_of(tiles))
        truth = np.stack([tiles[i][1].numpy() for i in range(len(tiles))])
        return np.where(truth == IGNORE, 0, truth) if lr == 3e-3 else np.zeros_like(truth)

    monkeypatch.setattr(script, "train_segmenter", train)
    monkeypatch.setattr(script, "predict_classes", predict)
    parsed = script.parse_args(args)
    lr, scores = script.choose_lr(None, script.load_task_tiles(parsed), folder, "dino", parsed)
    assert lr == 3e-3 and scores["0.003"] == pytest.approx(100) and len(trained) == len(scored) == 2
    for fit, holdout in zip(trained, scored):
        assert fit and holdout and not fit & holdout
        assert all(place.startswith("x_train") for place in fit | holdout)


def test_script_trains_and_compares_the_variants_and_continues_after_a_stop(prepared, tmp_path, monkeypatch):
    script, args, _ = prepared
    script.main([*args, "--variants", "none", "true"])
    result = json.loads((tmp_path / "results" / f"{TASK}.json").read_text())
    assert set(result["scores"]) == set(result["settings"]) == {"none", "true"}
    assert list(result["differences"]) == ["true - none"]
    for split in ("valid", "test"):
        scores = result["scores"]["true"][split]
        assert len(scores["miou_per_seed"]) == 1 and len(scores["iou"]) == 9
        assert set(scores["miou"]) == {"all pixels", "boundary", "interior"}
        difference = result["differences"]["true - none"][split]["all pixels"]
        assert difference["diff"] == pytest.approx(
            scores["miou"]["all pixels"] - result["scores"]["none"][split]["miou"]["all pixels"])
        assert difference["low"] <= difference["high"]
    assert (tmp_path / "results" / f"{TASK}.md").is_file() and (tmp_path / "results" / f"{TASK}-maps.png").is_file()

    # Finished runs are not trained again; only the new variant is: one run per learning rate and one per seed.
    runs, train = [], script.train_segmenter
    monkeypatch.setattr(script, "train_segmenter", lambda *a, **k: runs.append(1) or train(*a, **k))
    script.main([*args, "--variants", "none", "dino", "true"])
    assert len(runs) == 3
    again = json.loads((tmp_path / "results" / f"{TASK}.json").read_text())
    assert again["scores"]["true"] == result["scores"]["true"] and set(again["scores"]) == {"none", "dino", "true"}

    with pytest.raises(SystemExit, match="epochs"):  # stored runs with other settings are not mixed in
        script.main([*args, "--epochs", "2"])
