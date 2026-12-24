"""compare_segmentation.py on made-up tokens."""

import json

import numpy as np
import pytest

from benchmarking.tests.test_probes import load_script
from benchmarking.tests.test_segmentation import TASK


@pytest.fixture
def cached(tmp_path):
    """Tokens that name the class of their patch: "noisy", "same" (a copy of it) and "clean"."""
    rng = np.random.default_rng(0)
    folder = tmp_path / "segmentation" / TASK
    (folder / "labels").mkdir(parents=True)
    for split, n in (("train", 24), ("valid", 24), ("test", 4)):
        classes = rng.integers(0, 9, size=(n, 16, 16))
        masks = classes.repeat(16, 1).repeat(16, 2).astype(np.uint8)
        np.savez(folder / "labels" / f"{split}.npz", masks=masks, places=[f"{split}{i // 2}" for i in range(n)])
        noisy, clean = (np.eye(9)[classes] + noise * rng.normal(size=(n, 16, 16, 9)) for noise in (1.0, 0.1))
        for tag, tokens in (("noisy", noisy), ("same", noisy), ("clean", clean)):
            (folder / tag).mkdir(exist_ok=True)
            np.save(folder / tag / f"{split}.npy", tokens.astype(np.float16))
    return tmp_path


def run(cached, *tags):
    script = load_script("compare_segmentation")
    script.main(["--task", TASK, "--features", *tags, "--device", "cpu", "--out", str(cached), "--results",
                 str(cached / "results"), "--epochs", "5", "--seeds", "0", "1", "--bootstrap", "50"])
    return json.loads((cached / "results" / f"{TASK}.json").read_text())


def test_the_same_tokens_differ_by_zero_and_better_tokens_score_higher(cached):
    saved = run(cached, "noisy", "same", "clean")

    assert list(saved["differences"]) == ["same - noisy", "clean - noisy", "clean - same"]
    same, better = (saved["differences"][k]["valid"]["all pixels"] for k in ("same - noisy", "clean - noisy"))
    assert (same["diff"], same["low"], same["high"]) == (0, 0, 0)
    assert 0 < better["low"] <= better["diff"] <= better["high"]
    scores = {tag: saved["scores"][tag]["valid"] for tag in ("noisy", "clean")}
    assert len(scores["clean"]["miou_per_seed"]) == 2 and len(scores["clean"]["iou"]) == 9
    gain = scores["clean"]["miou"]["all pixels"] - scores["noisy"]["miou"]["all pixels"]
    assert better["diff"] == pytest.approx(gain)


def test_there_is_no_interval_from_too_few_places(cached):
    saved = run(cached, "noisy", "clean")

    assert saved["places"] == {"valid": 12, "test": 2}
    on_test = saved["differences"]["clean - noisy"]["test"]["all pixels"]
    assert on_test["diff"] > 0 and on_test["low"] is None and on_test["high"] is None
    report = (cached / "results" / f"{TASK}.md").read_text()
    assert "clean − noisy" in report and "too few places" in report


def test_it_needs_two_different_feature_sets(cached):
    script = load_script("compare_segmentation")
    for tags in (["noisy"], ["noisy", "noisy"]):
        with pytest.raises(SystemExit):
            script.parse_args(["--task", TASK, "--features", *tags])
