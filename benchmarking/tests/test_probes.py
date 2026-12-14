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
    assert len(rows) == 2
    assert rows[0]["paper_vitl_sat"] == "94.1"
    assert float(rows[0]["test_acc_pct"]) == 100.0
