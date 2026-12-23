"""Ridge probe, unique parts, error overlap and paired bootstrap, on synthetic features."""

import json

import numpy as np
import pytest

from benchmarking import complementarity as comp
from benchmarking.tests.test_probes import load_script


def one_hot(labels, n_classes):
    return np.eye(n_classes)[labels]


# --- ridge ------------------------------------------------------------------


def test_ridge_recovers_a_linear_rule():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 5))
    y = x @ rng.normal(size=(5, 3)) + 2.0

    model = comp.fit_ridge(x[:500], y[:500], comp.total_r2)

    assert comp.total_r2(model.predict(x[500:]), y[500:]) > 0.999


def test_ridge_shrinks_more_when_the_features_are_noise():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 100))
    signal = comp.fit_ridge(x, x[:, :2], comp.total_r2)
    noise = comp.fit_ridge(x, rng.normal(size=(200, 2)), comp.total_r2)

    assert noise.alpha > signal.alpha


# --- unique part ------------------------------------------------------------


def splits_of(x, n_train=600):
    return {"train": x[:n_train], "valid": x[n_train:n_train + 100], "test": x[n_train + 100:]}


def test_unique_part_vanishes_for_a_linear_function_of_the_other_model():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(800, 6))
    b = a @ rng.normal(size=(6, 4))

    unique, r2 = comp.unique_part(splits_of(a), splits_of(b))

    assert r2["test"] > 0.999
    assert all(unique[s].var() < 1e-3 * b.var() for s in ("train", "valid", "test"))


def test_unique_part_is_kept_for_independent_features():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(800, 6)), rng.normal(size=(800, 4))

    unique, r2 = comp.unique_part(splits_of(a), splits_of(b))

    assert abs(r2["test"]) < 0.1
    assert unique["test"].var() == pytest.approx(b[700:].var(), rel=0.1)


def test_unique_part_of_train_is_not_overfitted():
    """With almost as many dimensions as tiles, an in-sample fit would leave a far smaller residual on train."""
    rng = np.random.default_rng(3)
    a = rng.normal(size=(800, 400))
    b = a[:, :4] + rng.normal(size=(800, 4))

    unique, _ = comp.unique_part(splits_of(a), splits_of(b))

    assert unique["train"].var() == pytest.approx(unique["test"].var(), rel=0.2)


# --- error overlap ----------------------------------------------------------


def test_error_overlap_by_hand():
    a = np.array([True, True, False, False, True])
    b = np.array([True, False, True, False, True])

    overlap = comp.error_overlap(a, b)

    assert overlap == {"both": 40.0, "only_a": 20.0, "only_b": 20.0, "neither": 20.0}
    assert sum(overlap.values()) == 100.0


# --- per-class scores and bootstrap -----------------------------------------


def test_class_scores_match_sklearn():
    from sklearn.metrics import average_precision_score, f1_score

    rng = np.random.default_rng(4)
    labels = rng.integers(0, 3, 200)
    y = one_hot(labels, 3)
    scores = y + rng.normal(size=(200, 3))
    ones = np.ones((1, 200))

    f1 = comp.class_f1(scores, y, ones)[0]
    ap = comp.class_ap(scores, y, ones)[0]

    assert f1 == pytest.approx(f1_score(labels, scores.argmax(axis=1), average=None))
    assert ap == pytest.approx([average_precision_score(y[:, c], scores[:, c]) for c in range(3)])


def test_a_weight_of_two_equals_the_tile_twice():
    from sklearn.metrics import average_precision_score, f1_score

    rng = np.random.default_rng(5)
    labels = rng.integers(0, 3, 40)
    y = one_hot(labels, 3)
    scores = y + rng.normal(size=(40, 3))
    weights = rng.integers(0, 3, 40)
    twice = np.repeat(np.arange(40), weights)

    f1 = comp.class_f1(scores, y, weights[None].astype(float))[0]
    ap = comp.class_ap(scores, y, weights[None].astype(float))[0]

    assert f1 == pytest.approx(f1_score(labels[twice], scores[twice].argmax(axis=1), average=None))
    assert ap == pytest.approx([average_precision_score(y[twice, c], scores[twice, c]) for c in range(3)])


def test_bootstrap_contains_zero_for_identical_models_and_repeats_with_a_seed():
    rng = np.random.default_rng(6)
    y = one_hot(rng.integers(0, 3, 100), 3)
    s1, s2 = (y + rng.normal(size=(100, 3)) for _ in range(2))

    same = comp.bootstrap_difference(comp.class_f1, s1, s1, y, seed=0)
    one, two = (comp.bootstrap_difference(comp.class_f1, s1, s2, y, seed=0) for _ in range(2))
    other = comp.bootstrap_difference(comp.class_f1, s1, s2, y, seed=1)

    # Paired: with other tiles for each model, two identical models would not give exactly 0.
    assert np.all(same["low"] == 0) and np.all(same["high"] == 0)
    assert np.array_equal(one["low"], two["low"]) and not np.array_equal(one["low"], other["low"])
    assert np.all(one["low"] <= one["diff"]) and np.all(one["diff"] <= one["high"])


def test_bootstrap_finds_a_clear_difference():
    rng = np.random.default_rng(7)
    y = one_hot(rng.integers(0, 2, 200), 2)
    good, bad = y + 0.1 * rng.normal(size=y.shape), rng.normal(size=y.shape)

    assert np.all(comp.bootstrap_difference(comp.class_f1, bad, good, y)["low"] > 0)  # B minus A


def test_owner_needs_the_valid_interval_and_the_test_sign():
    valid = {"diff": np.array([5.0, 5.0, 5.0, -5.0]), "low": np.array([1.0, 1.0, -1.0, -9.0]),
             "high": np.array([9.0, 9.0, 9.0, -1.0])}
    test_diff = np.array([2.0, -2.0, 2.0, -2.0])

    assert comp.class_owner(valid, test_diff) == ["B", "", "", "A"]


# --- the script -------------------------------------------------------------


def save_task(root, name, seed, multilabel=False, shuffle_eval_labels=False):
    """One model's features: classes 0 and 1 are readable for seed 0, classes 1 and 2 for another seed."""
    rng = np.random.default_rng(100)  # the same tiles for every model
    noise = np.random.default_rng(seed)
    folder = root / "features" / "toy" / name
    folder.mkdir(parents=True)
    for split, n in {"train": 300, "valid": 90, "test": 90}.items():
        labels = rng.integers(0, 3, n)
        y = one_hot(labels, 3)
        x = np.concatenate([y[:, [0, 1] if seed == 0 else [1, 2]], np.zeros((n, 4))], axis=1)
        x = x + 0.3 * noise.normal(size=x.shape)
        if shuffle_eval_labels and split != "train":
            labels = np.roll(labels, 7)
        stored = one_hot(labels, 3).astype(int) if multilabel else labels
        np.savez(folder / f"{split}.npz", cls=x, patch_mean=x[:, :2], labels=stored)


@pytest.mark.parametrize("multilabel", (False, True))
def test_script_writes_all_numbers(tmp_path, multilabel):
    script = load_script("diagnose_features")
    save_task(tmp_path, "a", 0, multilabel)
    save_task(tmp_path, "b", 1, multilabel)

    script.main(["--task", "toy", "--features-a", str(tmp_path / "features/toy/a"),
                 "--features-b", str(tmp_path / "features/toy/b"), "--out", str(tmp_path / "out")])

    r = json.loads((tmp_path / "out" / "toy-DINOv3+Panopticon.json").read_text())
    assert set(r["scores"]) == {"A", "B", "joined", "unique_A", "unique_B"}
    assert r["scores"]["joined"]["test"] > max(r["scores"]["A"]["test"], r["scores"]["B"]["test"])
    assert set(r["r2"]) == {"A_from_B", "B_from_A"}
    assert sum(r["overlap"]["valid"].values()) == pytest.approx(100, abs=0.1)
    assert len(r["classes"]) == 3
    assert (tmp_path / "out" / "toy-DINOv3+Panopticon.md").is_file()


def test_evaluation_labels_do_not_change_the_probe(tmp_path):
    script = load_script("diagnose_features")
    alphas = []
    for name, shuffled in (("plain", False), ("shuffled", True)):
        root = tmp_path / name
        save_task(root, "a", 0, shuffle_eval_labels=shuffled)
        save_task(root, "b", 1, shuffle_eval_labels=shuffled)
        script.main(["--task", "toy", "--features-a", str(root / "features/toy/a"),
                     "--features-b", str(root / "features/toy/b"), "--out", str(root / "out")])
        r = json.loads((root / "out" / "toy-DINOv3+Panopticon.json").read_text())
        alphas.append({k: v["alpha"] for k, v in r["scores"].items()})

    assert alphas[0] == alphas[1]


def test_a_side_can_be_two_models_joined(tmp_path):
    """A = model a, B = models a and b: B then scores exactly what "joined" scores for a against b."""
    script = load_script("diagnose_features")
    save_task(tmp_path, "a", 0)
    save_task(tmp_path, "b", 1)
    a, b = (str(tmp_path / "features/toy" / name) for name in "ab")

    script.main(["--task", "toy", "--features-a", a, "--features-b", b, "--out", str(tmp_path / "single")])
    script.main(["--task", "toy", "--features-a", a, "--features-b", a, b, "--names", "a", "both",
                 "--out", str(tmp_path / "double")])

    single = json.loads((tmp_path / "single" / "toy-DINOv3+Panopticon.json").read_text())
    double = json.loads((tmp_path / "double" / "toy-a+both.json").read_text())
    assert double["scores"]["B"] == single["scores"]["joined"]
    assert double["features"] == [[a], [a, b]]
