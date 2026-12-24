"""evaluate.py with two feature folders (--features-b) and with --standardise."""

import csv
import json

import numpy as np
import pytest

from benchmarking.tests.test_probes import blobs, load_script

FAST = ["--lrs", "0.01", "0.1", "--iterations", "100", "--skip-knn"]


def save_features(folder, scale=1.0, flip_valid_labels=False):
    """Separable blobs as a feature folder; scale multiplies the features, as another model would differ."""
    folder.mkdir(parents=True)
    for split, (n, seed) in {"train": (30, 0), "valid": (10, 1), "test": (10, 2)}.items():
        x, y = blobs(n, seed=seed)
        if flip_valid_labels and split == "valid":
            y = y[::-1].copy()
        np.savez(folder / f"{split}.npz", cls=scale * x, patch_mean=scale * x[:, :4], labels=y)
    return folder


def summary_rows(out_dir):
    return list(csv.DictReader((out_dir / "summary.csv").open()))


def test_result_names():
    script = load_script("evaluate")

    assert script.features_name(script.parse_args(["--task", "t", "--features", "f/dino"])) == "dino"
    assert script.features_name(
        script.parse_args(["--task", "t", "--features", "f/dino", "--features-b", "f/pan"])) == "dino+pan"
    assert script.features_name(
        script.parse_args(["--task", "t", "--features", "f/dino", "--standardise"])) == "dino-std"
    assert script.features_name(
        script.parse_args(["--task", "t", "--features", "f/dino", "--features-b", "f/pan", "--standardise"])
    ) == "dino+pan-std"


def test_without_the_new_options_nothing_changes(tmp_path):
    a = save_features(tmp_path / "features" / "dino")
    out = tmp_path / "results"

    load_script("evaluate").main(["--task", "m-eurosat", "--features", str(a), "--out", str(out), *FAST])

    assert (out / "m-eurosat" / "dino.json").is_file()
    rows = summary_rows(out)
    assert [r["metric"] for r in rows] == ["accuracy", "macro_f1"]
    for row in rows:
        assert row["features"] == "dino" and row["method"] == "linear" and float(row["test_acc_pct"]) == 100.0


def test_a_class_without_test_tiles_is_null_in_the_json(tmp_path):
    a = save_features(tmp_path / "features" / "dino")
    test = dict(np.load(a / "test.npz"))
    np.savez(a / "test.npz", **{k: v[test["labels"] != 2] for k, v in test.items()})
    out = tmp_path / "results"

    load_script("evaluate").main(["--task", "m-eurosat", "--features", str(a), "--out", str(out), *FAST])

    text = (out / "m-eurosat" / "dino.json").read_text()
    assert "NaN" not in text  # not valid JSON
    assert json.loads(text)["results"][0]["per_class"]["test"]["accuracy"] == [1.0, 1.0, None]


def test_two_folders_are_scored_together_under_a_joined_name(tmp_path):
    a = save_features(tmp_path / "features" / "dino")
    b = save_features(tmp_path / "features" / "pan", scale=1000.0)
    out = tmp_path / "results"
    argv = ["--task", "m-eurosat", "--features", str(a), "--features-b", str(b), "--standardise", "--out", str(out)]

    load_script("evaluate").main([*argv, *FAST])
    load_script("evaluate").main([*argv, *FAST, "--seed", "1"])

    result = json.loads((out / "m-eurosat" / "dino+pan-std.json").read_text())
    assert result["config"]["features_b"] == str(b) and result["config"]["standardise"] is True
    assert (out / "m-eurosat" / "dino+pan-std-seed1.json").is_file()
    rows = summary_rows(out)
    assert [r["features"] for r in rows] == ["dino+pan-std"] * 4 and [r["seed"] for r in rows] == ["0", "0", "1", "1"]
    assert all(float(r["test_acc_pct"]) == 100.0 for r in rows)


def test_folders_whose_labels_differ_are_rejected(tmp_path):
    a = save_features(tmp_path / "features" / "dino")
    b = save_features(tmp_path / "features" / "pan", flip_valid_labels=True)

    with pytest.raises(ValueError, match="valid"):
        load_script("evaluate").main(
            ["--task", "m-eurosat", "--features", str(a), "--features-b", str(b), "--out", str(tmp_path / "r"), *FAST]
        )
