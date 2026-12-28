import numpy as np
import pytest

from benchmarking.probes import (
    LINEAR_LRS,
    knn_eval,
    linear_probe_eval,
    probe_input,
    scale_lr,
    select_on_val,
)


def blobs(n_per_class, n_classes=3, dim=16, seed=0, spread=0.1):
    """Well-separated Gaussian clusters: features and labels."""
    rng = np.random.default_rng(seed)
    centers = np.eye(n_classes, dim) * 5
    x = np.concatenate([c + spread * rng.normal(size=(n_per_class, dim)) for c in centers])
    y = np.repeat(np.arange(n_classes), n_per_class)
    return x.astype(np.float32), y


@pytest.fixture
def splits():
    return {
        "train": blobs(30, seed=0),
        "valid": blobs(10, seed=1),
        "test": blobs(10, seed=2),
    }


def test_probe_input_concatenates_cls_and_patch_mean():
    feats = {"cls": np.ones((2, 4)), "patch_mean": np.zeros((2, 3)), "labels": np.zeros(2)}
    x = probe_input(feats)
    assert x.shape == (2, 7) and x.dtype == np.float32
    np.testing.assert_array_equal(x[:, :4], 1)


def test_select_on_val_reports_test_of_best_val_not_best_test():
    runs = [
        {"hparam": 1, "val_acc": 0.9, "test_acc": 0.5},
        {"hparam": 2, "val_acc": 0.7, "test_acc": 0.99},
        {"hparam": 3, "val_acc": 0.9, "test_acc": 0.6},  # tie on val -> first one wins
    ]
    best = select_on_val(runs)
    assert best["hparam"] == 1 and best["test_acc"] == 0.5


def test_linear_lr_grid_spans_paper_range():
    # DINOv3 App. D.13: "select the best learning rate between 1e-5 and 1"
    assert min(LINEAR_LRS) == pytest.approx(1e-5)
    assert max(LINEAR_LRS) == pytest.approx(1.0)
    assert list(LINEAR_LRS) == sorted(LINEAR_LRS)


def test_scale_lr_follows_dinov3_linear_eval():
    assert scale_lr(0.1, batch_size=32) == pytest.approx(0.1 * 32 / 256)


def test_knn_separable_blobs(splits):
    out = knn_eval(*splits["train"], *splits["valid"], *splits["test"], ks=(1, 5))
    assert out["test_acc"] == 1.0 and out["val_acc"] == 1.0
    assert out["method"] == "knn" and out["hparam"] in (1, 5)
    assert len(out["sweep"]) == 2


def test_linear_probe_separable_blobs(splits):
    out = linear_probe_eval(
        *splits["train"], *splits["valid"], *splits["test"],
        lrs=(1e-3, 0.1), iterations=200, batch_size=32, seed=0,
    )
    assert out["test_acc"] == 1.0
    assert out["method"] == "linear" and out["hparam"] in (1e-3, 0.1)
    assert {"val_acc", "test_acc", "sweep"} <= set(out)


def test_linear_probe_is_reproducible_with_seed(splits):
    kwargs = dict(lrs=(1e-2,), iterations=50, batch_size=8, seed=3)
    a = linear_probe_eval(*splits["train"], *splits["valid"], *splits["test"], **kwargs)
    b = linear_probe_eval(*splits["train"], *splits["valid"], *splits["test"], **kwargs)
    assert a["sweep"] == b["sweep"]


# --- evaluate.py CLI ------------------------------------------------------

import csv  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "benchmarking" / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paper_numbers_for_vitl_sat():
    from benchmarking.paper_results import PAPER_VITL_SAT

    assert PAPER_VITL_SAT["m-eurosat"] == 94.1
    assert len(PAPER_VITL_SAT) == 12  # 6 classification + 6 segmentation tasks


def test_evaluate_cli_help():
    out = subprocess.run([sys.executable, "benchmarking/scripts/evaluate.py", "--help"],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    for flag in ("--task", "--features", "--out"):
        assert flag in out.stdout


def test_evaluate_main_writes_json_and_summary(tmp_path, splits):
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    for split, (x, y) in splits.items():
        np.savez(feat_dir / f"{split}.npz", cls=x, patch_mean=x[:, :4], labels=y)

    out_dir = tmp_path / "results"
    load_script("evaluate").main([
        "--task", "m-eurosat", "--features", str(feat_dir), "--out", str(out_dir),
        "--lrs", "0.01", "0.1", "--iterations", "100", "--ks", "1", "5",
    ])

    result = json.loads((out_dir / "m-eurosat" / "features.json").read_text())
    assert {r["method"] for r in result["results"]} == {"knn", "linear"}
    assert all(r["test_acc"] == 1.0 for r in result["results"])

    rows = list(csv.DictReader((out_dir / "summary.csv").open()))
    assert [(r["method"], r["metric"]) for r in rows] == [
        ("knn", "accuracy"), ("knn", "macro_f1"), ("linear", "accuracy"), ("linear", "macro_f1")]
    assert rows[0]["paper_vitl_sat"] == "94.1"
    assert float(rows[0]["test_acc_pct"]) == 100.0


# --- multi-label ----------------------------------------------------------

from benchmarking.probes import (  # noqa: E402
    knn_eval_multilabel,
    linear_probe_eval_multilabel,
    mean_average_precision,
    micro_f1,
)


def multilabel_blobs(n, n_classes=3, dim=16, seed=0, spread=0.1):
    """Each sample has a random non-empty set of classes; its feature is the sum of their axes."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=(n, n_classes))
    y[y.sum(1) == 0, 0] = 1
    x = y @ (np.eye(n_classes, dim) * 5) + spread * rng.normal(size=(n, dim))
    return x.astype(np.float32), y.astype(np.float32)


@pytest.fixture
def multilabel_splits():
    return {
        "train": multilabel_blobs(120, seed=0),
        "valid": multilabel_blobs(40, seed=1),
        "test": multilabel_blobs(40, seed=2),
    }


def test_micro_f1_counts_over_all_labels_together():
    y = np.array([[1, 0, 1], [0, 1, 0]])
    pred = np.array([[1, 1, 0], [0, 1, 0]])
    # tp = 2, fp = 1, fn = 1 -> 2*2 / (2*2 + 1 + 1)
    assert micro_f1(pred, y) == pytest.approx(4 / 6)


def test_micro_f1_is_zero_when_nothing_is_predicted():
    assert micro_f1(np.zeros((2, 3)), np.array([[1, 0, 0], [0, 1, 0]])) == 0.0


def test_map_is_the_mean_over_classes_of_average_precision():
    y = np.array([[1, 1], [0, 0], [1, 1], [0, 0]])
    scores = np.array([[0.9, 0.9], [0.8, 0.1], [0.7, 0.8], [0.1, 0.2]])
    # class 0: positives at ranks 1 and 3 -> (1/1 + 2/3) / 2; class 1: ranks 1 and 2 -> 1
    assert mean_average_precision(scores, y) == pytest.approx(((1 + 2 / 3) / 2 + 1) / 2)


def test_map_leaves_out_classes_without_a_positive():
    y = np.array([[1, 0], [0, 0]])
    scores = np.array([[0.9, 0.3], [0.1, 0.6]])
    assert mean_average_precision(scores, y) == pytest.approx(1.0)


def test_multilabel_knn_separable_blobs(multilabel_splits):
    s = multilabel_splits
    result = knn_eval_multilabel(*s["train"], *s["valid"], *s["test"], ks=(1, 5))
    assert result["method"] == "knn"
    assert result["metric"] == "micro_f1"
    assert result["test_acc"] == pytest.approx(1.0)
    assert result["test_map"] == pytest.approx(1.0)
    assert [r["hparam"] for r in result["sweep"]] == [1, 5]


def test_multilabel_linear_probe_separable_blobs(multilabel_splits):
    s = multilabel_splits
    result = linear_probe_eval_multilabel(*s["train"], *s["valid"], *s["test"], lrs=(0.1, 1.0), iterations=300)
    assert result["method"] == "linear"
    assert result["metric"] == "micro_f1"
    assert result["test_acc"] > 0.98
    assert result["test_map"] > 0.98


def test_multilabel_linear_probe_is_reproducible_with_seed(multilabel_splits):
    s = multilabel_splits
    kwargs = dict(lrs=(0.1,), iterations=50, seed=3)
    a = linear_probe_eval_multilabel(*s["train"], *s["valid"], *s["test"], **kwargs)
    b = linear_probe_eval_multilabel(*s["train"], *s["valid"], *s["test"], **kwargs)
    assert a["sweep"] == b["sweep"]


def test_evaluate_main_multilabel_writes_micro_f1_and_map_rows(tmp_path, multilabel_splits):
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    for split, (x, y) in multilabel_splits.items():
        np.savez(feat_dir / f"{split}.npz", cls=x, patch_mean=x[:, :4], labels=y)

    out_dir = tmp_path / "results"
    load_script("evaluate").main([
        "--task", "m-bigearthnet", "--features", str(feat_dir), "--out", str(out_dir), "--multilabel",
        "--lrs", "0.1", "1.0", "--iterations", "300", "--ks", "1", "5",
    ])

    result = json.loads((out_dir / "m-bigearthnet" / "features.json").read_text())
    assert {r["method"] for r in result["results"]} == {"knn", "linear"}
    assert all(r["metric"] == "micro_f1" for r in result["results"])

    rows = list(csv.DictReader((out_dir / "summary.csv").open()))
    assert [(r["method"], r["metric"]) for r in rows] == [
        ("knn", "micro_f1"), ("knn", "map"), ("knn", "macro_f1"),
        ("linear", "micro_f1"), ("linear", "map"), ("linear", "macro_f1")]
    assert float(rows[0]["test_acc_pct"]) == 100.0


def test_evaluate_single_label_rows_are_marked_as_accuracy_and_macro_f1(tmp_path, splits):
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    for split, (x, y) in splits.items():
        np.savez(feat_dir / f"{split}.npz", cls=x, patch_mean=x[:, :4], labels=y)
    out_dir = tmp_path / "results"
    load_script("evaluate").main(["--task", "m-eurosat", "--features", str(feat_dir), "--out", str(out_dir),
                                  "--lrs", "0.1", "--iterations", "50", "--ks", "1"])
    rows = list(csv.DictReader((out_dir / "summary.csv").open()))
    assert [r["metric"] for r in rows] == ["accuracy", "macro_f1", "accuracy", "macro_f1"]


# --- macro-F1 and per-class scores ----------------------------------------------

from sklearn.metrics import f1_score, recall_score  # noqa: E402

from benchmarking.probes import class_scores  # noqa: E402


def test_class_scores_equal_scikit_learn_for_one_label_per_tile():
    rng = np.random.default_rng(0)
    y, pred = rng.integers(0, 4, size=(2, 200))
    scores = class_scores(np.eye(4)[pred], np.eye(4)[y])
    assert scores["accuracy"] == pytest.approx(recall_score(y, pred, average=None))
    assert scores["f1"] == pytest.approx(f1_score(y, pred, average=None))
    assert scores["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro"))


def test_class_scores_equal_scikit_learn_for_several_labels_per_tile():
    rng = np.random.default_rng(0)
    y, pred = rng.integers(0, 2, size=(2, 200, 5))
    scores = class_scores(pred, y)
    assert scores["accuracy"] == pytest.approx(recall_score(y, pred, average=None))
    assert scores["f1"] == pytest.approx(f1_score(y, pred, average=None))
    assert scores["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro"))


def test_class_scores_of_an_absent_class_and_of_a_class_never_predicted():
    y = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0]])
    pred = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 1]])
    scores = class_scores(pred, y)
    assert scores["accuracy"] == [1.0, 0.0, None]  # class 2 has no tile: no score, not a score of 0
    assert scores["f1"] == [1.0, 0.0, None]
    assert scores["macro_f1"] == pytest.approx(0.5)  # over the two classes that have tiles


def overlapping_splits():
    """Blobs so wide that the settings of a sweep give different scores."""
    return [a for seed in range(3) for a in blobs(30, seed=seed, spread=5.0)]


def test_per_class_scores_are_those_of_the_chosen_setting():
    splits = overlapping_splits()
    y_test = splits[-1]
    for result in (knn_eval(*splits, ks=(1, 5, 20)), linear_probe_eval(*splits, lrs=(1e-5, 0.1), iterations=50)):
        assert len({r["test_acc"] for r in result["sweep"]}) > 1  # else this test could not tell the settings apart
        for split in ("val", "test"):
            # All classes have 30 tiles, so the mean of the per-class accuracies is the overall accuracy.
            per_class = result["per_class"][split]
            assert np.mean(per_class["accuracy"]) == pytest.approx(result[f"{split}_acc"])
            assert np.mean(per_class["f1"]) == pytest.approx(result[f"{split}_macro_f1"])
        assert len(result["per_class"]["test"]["f1"]) == y_test.max() + 1


def test_the_new_scores_leave_the_sweep_as_it_was(splits, multilabel_splits):
    s, m = splits, multilabel_splits
    single = knn_eval(*s["train"], *s["valid"], *s["test"], ks=(1,))
    multi = knn_eval_multilabel(*m["train"], *m["valid"], *m["test"], ks=(1,))
    assert set(single["sweep"][0]) == {"hparam", "val_acc", "test_acc"}
    assert set(multi["sweep"][0]) == {"hparam", "val_acc", "test_acc", "val_map", "test_map"}


def test_multilabel_probes_report_macro_f1_and_per_class_scores(multilabel_splits):
    s = multilabel_splits
    args = (*s["train"], *s["valid"], *s["test"])
    for result in (knn_eval_multilabel(*args, ks=(1,)), linear_probe_eval_multilabel(*args, lrs=(1.0,), iterations=300)):
        assert result["test_macro_f1"] > 0.98
        assert len(result["per_class"]["test"]["accuracy"]) == 3 and min(result["per_class"]["test"]["accuracy"]) > 0.95


# --- multi-label loss scale ----------------------------------------------------

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarking.probes import multilabel_loss  # noqa: E402


def test_multilabel_loss_is_summed_over_classes_and_averaged_over_tiles():
    torch.manual_seed(0)
    logits, y = torch.randn(6, 5), (torch.rand(6, 5) > 0.5).float()
    per_element = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    assert multilabel_loss(logits, y).item() == pytest.approx(per_element.sum(dim=1).mean().item())


def test_multilabel_loss_gradient_of_a_class_does_not_depend_on_the_number_of_classes():
    # Averaging over classes would shrink every gradient by the number of classes, and with it the
    # learning rate the probe needs (43 classes: the best rate was far above the grid).
    torch.manual_seed(0)
    logits, y = torch.randn(6, 5, requires_grad=True), (torch.rand(6, 5) > 0.5).float()
    (few,) = torch.autograd.grad(multilabel_loss(logits, y), logits)
    wide_logits, wide_y = torch.cat([logits, logits], dim=1), torch.cat([y, y], dim=1)
    (many,) = torch.autograd.grad(multilabel_loss(wide_logits, wide_y), logits)
    assert torch.allclose(many, 2 * few)  # each copy adds the same gradient; nothing is divided away


# --- standardising and joining the features of two models ------------------


def feature_set(dim, offset=0.0, scale=1.0, labels=None, sizes=(6, 3, 4)):
    """{split: feats} of one model: cls and patch_mean of width dim, values around offset with the given scale."""
    rng = np.random.default_rng(dim)
    out = {}
    for split, n in zip(("train", "valid", "test"), sizes):
        out[split] = {
            "cls": (offset + scale * rng.normal(size=(n, dim))).astype(np.float32),
            "patch_mean": (offset + scale * rng.normal(size=(n, dim))).astype(np.float32),
            "labels": np.arange(n) % 2 if labels is None else labels[split],
        }
    return out


def test_standardise_uses_the_train_split_for_every_split():
    from benchmarking.probes import standardise

    train = np.array([[0.0, 10.0], [2.0, 30.0]], dtype=np.float32)  # mean (1, 20), std (1, 10)
    valid = np.array([[1.0, 20.0], [3.0, 0.0]], dtype=np.float32)
    got_train, got_valid = standardise(train, valid)

    np.testing.assert_allclose(got_train, [[-1, -1], [1, 1]])
    np.testing.assert_allclose(got_valid, [[0, 0], [2, -2]])
    assert got_train.dtype == got_valid.dtype == np.float32


def test_standardise_leaves_a_constant_dimension_at_zero():
    from benchmarking.probes import standardise

    train = np.array([[5.0, 1.0], [5.0, 3.0]], dtype=np.float32)
    got_train, got_test = standardise(train, np.array([[7.0, 2.0]], dtype=np.float32))

    assert np.isfinite(got_train).all() and np.isfinite(got_test).all()
    np.testing.assert_allclose(got_train[:, 0], 0)
    np.testing.assert_allclose(got_test[0], [2, 0])  # the constant dimension is only centred


def test_one_feature_set_without_standardising_is_the_plain_probe_input():
    from benchmarking.probes import fused_probe_input

    a = feature_set(4)
    x = fused_probe_input([a])

    assert set(x) == {"train", "valid", "test"}
    for split in x:
        np.testing.assert_array_equal(x[split], probe_input(a[split]))


def test_two_feature_sets_are_joined_and_each_is_standardised_by_itself():
    from benchmarking.probes import fused_probe_input

    a, b = feature_set(4, offset=100.0, scale=50.0), feature_set(3, offset=-1.0, scale=0.01)
    x = fused_probe_input([a, b], standardised=True)

    assert x["train"].shape == (6, 2 * 4 + 2 * 3) and x["test"].shape == (4, 14)
    # Both blocks end up on the same scale, whatever scale the model's features had.
    np.testing.assert_allclose(x["train"].mean(axis=0), 0, atol=1e-4)
    np.testing.assert_allclose(x["train"].std(axis=0), 1, atol=1e-4)
    # A block is what standardising that model alone gives.
    alone = fused_probe_input([b], standardised=True)
    np.testing.assert_allclose(x["valid"][:, 8:], alone["valid"], atol=1e-5)

    raw = fused_probe_input([a, b])  # not standardised: the two probe inputs side by side
    np.testing.assert_array_equal(raw["test"], np.concatenate([probe_input(a["test"]), probe_input(b["test"])], axis=1))


def test_features_without_a_cls_token_are_used_as_they_are_and_can_be_joined():
    """A ResNet has no CLS token: its folders hold only patch_mean."""
    from benchmarking.probes import fused_probe_input

    resnet = {split: {k: v for k, v in f.items() if k != "cls"} for split, f in feature_set(5).items()}
    np.testing.assert_array_equal(probe_input(resnet["test"]), resnet["test"]["patch_mean"])

    dino = feature_set(4)
    x = fused_probe_input([dino, resnet], standardised=True)
    assert x["train"].shape == (6, 2 * 4 + 5)
    np.testing.assert_allclose(x["test"][:, 8:], fused_probe_input([resnet], standardised=True)["test"], atol=1e-6)


def test_feature_sets_with_different_labels_are_rejected_with_the_split_named():
    from benchmarking.probes import fused_probe_input

    a = feature_set(4)
    swapped = {split: (1 - a[split]["labels"] if split == "valid" else a[split]["labels"]) for split in a}
    with pytest.raises(ValueError, match="valid"):
        fused_probe_input([a, feature_set(3, labels=swapped)])
    with pytest.raises(ValueError, match="train"):
        fused_probe_input([a, feature_set(3, sizes=(5, 3, 4))])  # another number of tiles
