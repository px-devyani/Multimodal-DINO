"""The comparison of the models that name segments: choice of settings, scores, and a tiny run."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarking.dataset_specs import IGNORE
from benchmarking.segment_data import segment_table
from benchmarking.tests.test_data import FakeGeobenchDataset
from benchmarking.tests.test_probes import load_script
from benchmarking.tests.test_segmentation import TASK, make_tile

script = load_script("name_segments")
CROPS = 9


def quarters(a, b, c, d, size=32):
    """Four squares with these values."""
    return np.kron(np.array([[a, b], [c, d]]), np.ones((size // 2, size // 2), dtype=int))


# ---- scores ----


def made_up(segments, classes):
    saved = {"segments": np.stack(segments).astype(np.uint16), "classes": np.stack(classes).astype(np.uint8)}
    saved["places"] = np.array([f"p{i}" for i in range(len(segments))])
    return saved, segment_table(saved["segments"], saved["classes"], saved["places"], CROPS)


def test_perfect_names_score_100():
    saved, table = made_up([quarters(1, 2, 3, 4)] * 2, [quarters(0, 1, 2, 3), quarters(4, 5, 6, IGNORE)])
    scores = script.score(saved, table, table["crop"], CROPS)

    assert scores["macro_f1"] == scores["right"] == scores["miou"] == 100


def test_ground_without_a_name_counts_as_wrong_in_miou_but_not_in_the_scores_per_segment():
    saved, table = made_up([quarters(1, 2, 3, 0)], [quarters(0, 0, 1, 1)])  # half of crop 1 lies in no segment
    scores = script.score(saved, table, table["crop"], CROPS)

    assert scores["macro_f1"] == scores["right"] == 100
    assert scores["miou"] == pytest.approx((100 + 50) / 2)


def test_scores_match_a_hand_made_example():
    saved, table = made_up([quarters(1, 2, 3, 4)], [quarters(0, 0, 0, 1)])
    scores = script.score(saved, table, np.array([0, 0, 1, 1]), CROPS)

    # crop 0: 2 hits, 3 true, 2 named; crop 1: 1 hit, 1 true, 2 named
    assert scores["right"] == 75
    assert scores["macro_f1"] == pytest.approx(100 * (4 / 5 + 2 / 3) / 2)
    assert scores["miou"] == pytest.approx(100 * (2 / 3 + 1 / 2) / 2)
    assert scores["f1"][:2] == pytest.approx([80, 200 / 3]) and np.isnan(scores["f1"][2:]).all()


def test_equal_models_differ_by_0_and_a_better_one_is_ahead():
    truth = [quarters(*np.random.default_rng(i).integers(0, 3, 4)) for i in range(12)]
    saved, table = made_up([quarters(1, 2, 3, 4)] * 12, truth)
    wrong = (table["crop"] + (np.arange(len(table["crop"])) % 3 == 0)) % 3

    same = script.difference(saved, table, [wrong, wrong], [wrong, wrong], CROPS)
    assert all(same[name] == {"diff": 0, "low": 0, "high": 0} for name in ("macro_f1", "miou"))
    better = script.difference(saved, table, [wrong, wrong], [table["crop"]] * 2, CROPS)
    assert all(better[name]["low"] > 0 for name in ("macro_f1", "miou"))
    a, b = (script.score(saved, table, names, CROPS) for names in (wrong, table["crop"]))
    assert better["macro_f1"]["diff"] == pytest.approx(b["macro_f1"] - a["macro_f1"])


# ---- a tiny run ----


def make_split(seed, n=10):
    """n tiles with four segments each; every crop has its own colour."""
    rng = np.random.default_rng(seed)
    colours = np.random.default_rng(99).integers(20, 230, (CROPS, 13))
    tiles, classes = [], []
    for i in range(n):
        mask = quarters(*rng.integers(0, CROPS, 4))
        images = colours[mask].transpose(2, 0, 1) + rng.integers(0, 15, (13, 32, 32))
        tiles.append(make_tile(images, mask + 1, name=f"s{seed}p{i}_0"))
        classes.append(mask)
    saved = {
        "segments": np.stack([quarters(1, 2, 3, 4)] * n).astype(np.uint16),
        "classes": np.stack(classes).astype(np.uint8),
        "places": np.array([f"s{seed}p{i}" for i in range(n)]),
        "rows": np.arange(n),
    }
    return FakeGeobenchDataset(tiles), saved


@pytest.fixture
def run(tmp_path, monkeypatch):
    def run(name, *extra, change=lambda split, saved: None):
        splits = {split: make_split(seed) for seed, split in enumerate(("train", "valid", "test"))}
        folder = tmp_path / name / "segments" / TASK / "sam3-points16"
        folder.mkdir(parents=True)
        for split, (_, saved) in splits.items():
            change(split, saved)
            np.savez(folder / f"{split}.npz", **saved)
        task = SimpleNamespace(get_dataset=lambda split: splits[split][0])
        monkeypatch.setattr(script, "find_task", lambda *a: task)
        results = tmp_path / name / "results"
        script.main(["--task", TASK, "--device", "cpu", "--out", str(tmp_path / name), "--results", str(results),
                     "--seeds", "2", "--map-tiles", "1", "3", *extra])
        return json.loads((results / f"{TASK}.json").read_text()), results

    return run


def test_a_tiny_run_writes_scores_table_and_maps(run):
    result, results = run("a", "--lrs", "0.001", "--epochs", "1")

    assert list(result["models"]) == ["mean", "stats", "cnn", "transformer1", "transformer2"]
    for model in result["models"].values():
        assert set(model["scores"]) == {"valid", "test"} and len(model["scores"]["test"]["macro_f1"]) == 2
        assert len(model["half"]["test"]) == 2
    assert result["segments"]["train"] == {"all": 40, "for training": 40}
    text = (results / f"{TASK}.md").read_text()
    assert "macro F1" in text and "C, 2 layers" in text and "most common crop" in text
    assert (results / f"{TASK}-maps.png").stat().st_size > 10_000


def test_settings_are_picked_without_valid_and_test(run):
    def spoil(split, saved):
        if split != "train":
            saved["classes"][:] = 0

    options = ("--models", "stats", "--lrs", "0.0001", "0.01", "--epochs", "1", "30")
    normal, spoiled = run("a", *options)[0], run("b", *options, change=spoil)[0]

    assert normal["models"]["stats"]["holdout"] == spoiled["models"]["stats"]["holdout"]
    assert normal["models"]["stats"]["settings"] == spoiled["models"]["stats"]["settings"]
    assert normal["models"]["stats"]["scores"] != spoiled["models"]["stats"]["scores"]


def test_settings_are_scored_on_places_that_were_not_trained_on_and_the_best_wins(monkeypatch):
    places = np.repeat([f"p{i}" for i in range(20)], 3)
    purity = np.where(np.arange(60) % 3 == 0, 0.5, 1.0)  # a mixed segment in each place
    inputs = SimpleNamespace(table={"place": places, "purity": purity, "crop": np.arange(60) % CROPS})
    seen = []

    def train(kind, inputs, rows, n_classes, lr, epochs, seed, device):
        seen.append(set(places[rows]))
        assert (purity[rows] == 1).all()
        return lr, epochs

    def predict(model, kind, inputs, rows, device):
        assert not set(places[rows]) & seen[-1] and len(rows) == 12  # 4 places, the mixed segments too
        right = np.eye(CROPS)[inputs.table["crop"][rows]]
        return right if model == (0.01, 30) else np.roll(right, 1, axis=1)

    monkeypatch.setattr(script, "train", train)
    monkeypatch.setattr(script, "predict", predict)
    settings, scores = script.pick_settings("stats", inputs, CROPS, [0.001, 0.01], [10, 30], "cpu")

    assert settings == {"lr": 0.01, "epochs": 30} and len(scores) == 4 and max(scores.values()) == 100


def test_a_choice_at_the_edge_of_the_tried_settings_is_pointed_out():
    lrs, epochs = [0.001, 0.003, 0.01], [10, 30]

    assert script.at_the_edge({"lr": 0.01, "epochs": 10}, lrs, epochs)
    assert script.at_the_edge({"lr": 0.003, "epochs": 30}, lrs, epochs)
    assert not script.at_the_edge({"lr": 0.003, "epochs": 10}, lrs, epochs)
