import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from finetuning.model import build_model, load_trainable_state_dict
from misc.backbone import load_backbone

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "finetuning" / "scripts" / "train.py"

N_CELLS, SIZE = 20, 32
N_TILES = 2 * N_CELLS


def load_script():
    spec = importlib.util.spec_from_file_location("train", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def train():
    return load_script()


@pytest.fixture
def data_dir(tmp_path):
    """A tiny folder laid out like MMEarth: 40 random L2A tiles of 32x32, two in each of 20
    10-degree cells. The default 5% hold-out takes one cell, so 38 tiles train and 2 are held out."""
    rng = np.random.default_rng(0)
    root = tmp_path / "data"
    root.mkdir()
    s2 = rng.integers(1, 4000, size=(N_TILES, 13, SIZE, SIZE)).astype(np.uint16)
    with h5py.File(root / "data_fake.h5", "w") as f:
        f.create_dataset("sentinel2", data=s2)
        f.create_dataset("metadata", data=np.array([[f"t{row}".encode()] for row in range(N_TILES)]))

    tile_info = {
        f"t{row}": {"S2_type": "l2a", "lat": 5.0, "lon": -95.0 + 10.0 * (row // 2)} for row in range(N_TILES)
    }
    band_stats = {"sentinel2_l2a": {"mean": [2000.0] * 13, "std": [1000.0] * 13}}
    (root / "data_fake_tile_info.json").write_text(json.dumps(tile_info))
    (root / "data_fake_band_stats.json").write_text(json.dumps(band_stats))
    (root / "data_fake_splits.json").write_text(json.dumps({"train": list(range(N_TILES)), "val": [], "test": []}))
    return root


def run_args(data_dir, out, *extra):
    base = ["--data", str(data_dir), "--model", "dinov3_vits16", "--out", str(out), "--batch-size", "4"]
    return base + ["--workers", "0", "--eval-every", "0", "--save-every", "100", *extra]


def read_log(out):
    return [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]


def test_help_lists_the_main_options():
    out = subprocess.run([sys.executable, str(SCRIPT), "--help"], cwd=ROOT, capture_output=True, text=True, check=True)
    for flag in ("--weights", "--out", "--steps", "--batch-size", "--lr", "--resume", "--eval-every"):
        assert flag in out.stdout


def test_lr_warms_up_then_decays_to_zero(train):
    rates = [train.lr_at(step, base_lr=1.0, warmup=4, total=20) for step in range(20)]

    assert rates[:4] == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert rates[4] == pytest.approx(1.0)
    assert all(a > b for a, b in zip(rates[4:], rates[5:]))
    assert 0 < rates[-1] < 0.05
    assert train.lr_at(20, base_lr=1.0, warmup=4, total=20) == pytest.approx(0.0, abs=1e-12)


def test_step_batches_depend_only_on_seed_and_step(train):
    whole = list(train.StepBatches(n_items=10, batch_size=4, start=0, total=6, seed=0))
    resumed = list(train.StepBatches(n_items=10, batch_size=4, start=3, total=6, seed=0))

    assert len(whole) == 6 and all(len(batch) == 4 for batch in whole)
    assert resumed == whole[3:]
    assert len(set(whole[0] + whole[1])) == 8  # no tile twice within one pass over the data
    assert whole[0] != whole[2]  # a new shuffle for the next pass


def test_three_steps_write_config_log_and_an_adapter_only_checkpoint(train, data_dir, tmp_path):
    out = tmp_path / "run"
    train.main(run_args(data_dir, out, "--steps", "3"))

    config = json.loads((out / "config.json").read_text())
    assert config["steps"] == 3 and config["rank"] == 16

    log = read_log(out)
    assert [line["step"] for line in log] == [1, 2, 3]
    assert {"loss", "cls", "patch", "koleo", "anchor", "lr", "seconds"} <= set(log[0])
    assert log[0]["anchor"] == pytest.approx(0.0, abs=1e-6)

    checkpoint = torch.load(out / "checkpoint.pt")
    assert checkpoint["step"] == 3
    torch.manual_seed(0)
    fresh = build_model(load_backbone("dinov3_vits16"), n_extra=9)
    expected = {name for name, p in fresh.named_parameters() if p.requires_grad}
    assert set(checkpoint["student"]) == expected
    assert set(checkpoint["teacher"]) == expected
    load_trainable_state_dict(fresh, checkpoint["teacher"])

    kernel = "patch_embed.extra.weight"
    assert torch.count_nonzero(checkpoint["student"][kernel]) > 0  # it started at zero
    assert not torch.equal(checkpoint["student"][kernel], checkpoint["teacher"][kernel])  # the teacher lags


def test_the_same_seed_gives_the_same_losses(train, data_dir, tmp_path):
    train.main(run_args(data_dir, tmp_path / "a", "--steps", "3"))
    train.main(run_args(data_dir, tmp_path / "b", "--steps", "3"))

    assert [line["loss"] for line in read_log(tmp_path / "a")] == [line["loss"] for line in read_log(tmp_path / "b")]


def test_holdout_check_is_logged_and_starts_with_no_extra_band_effect(train, data_dir, tmp_path):
    out = tmp_path / "run"
    train.main(run_args(data_dir, out, "--steps", "4", "--lr", "0", "--weight-decay", "0", "--eval-every", "2"))

    checks = [line for line in read_log(out) if "holdout" in line]
    assert [line["step"] for line in checks] == [2, 4]
    first = checks[0]["holdout"]
    assert {"loss", "cls", "patch", "koleo", "anchor"} <= set(first)
    # With a learning rate of 0 nothing has moved: the model is still plain DINOv3 on RGB.
    assert first["anchor"] == pytest.approx(0.0, abs=1e-6)
    assert first["extra_band_effect_student"] == pytest.approx(0.0, abs=1e-6)
    assert first["extra_band_effect_teacher"] == pytest.approx(0.0, abs=1e-6)
    assert checks[1]["holdout"] == first  # fixed tiles and masks: identical numbers


def test_holdout_check_sees_the_extra_bands_once_trained(train, data_dir, tmp_path):
    out = tmp_path / "run"
    train.main(run_args(data_dir, out, "--steps", "4", "--lr", "1e-3", "--eval-every", "4"))

    check = [line for line in read_log(out) if "holdout" in line][-1]["holdout"]
    # The student uses the extra bands at once; the teacher follows it slowly (moving average).
    assert check["extra_band_effect_student"] > 1e-4
    assert check["extra_band_effect_teacher"] < check["extra_band_effect_student"]


def test_resume_matches_an_uninterrupted_run(train, data_dir, tmp_path):
    train.main(run_args(data_dir, tmp_path / "whole", "--steps", "4"))

    out = tmp_path / "resumed"
    train.main(run_args(data_dir, out, "--steps", "4", "--stop-at", "2"))
    assert torch.load(out / "checkpoint.pt")["step"] == 2
    train.main(run_args(data_dir, out, "--steps", "4", "--resume"))

    assert [line["step"] for line in read_log(out)] == [1, 2, 3, 4]
    whole, resumed = torch.load(tmp_path / "whole" / "checkpoint.pt"), torch.load(out / "checkpoint.pt")
    assert resumed["step"] == 4
    for part in ("student", "teacher"):
        for name, value in whole[part].items():
            assert torch.allclose(resumed[part][name], value, atol=1e-6), (part, name)


def test_resume_rejects_changed_settings_and_a_missing_checkpoint(train, data_dir, tmp_path):
    with pytest.raises(FileNotFoundError, match="no checkpoint.pt"):
        train.main(run_args(data_dir, tmp_path / "empty", "--steps", "4", "--resume"))

    out = tmp_path / "run"
    train.main(run_args(data_dir, out, "--steps", "4", "--stop-at", "2"))
    with pytest.raises(ValueError, match="rank"):
        train.main(run_args(data_dir, out, "--steps", "4", "--rank", "8", "--resume"))
