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
    # LoRA in 2 blocks, so that these tests also train LoRA matrices; the script's default is none.
    return base + ["--workers", "0", "--eval-every", "0", "--save-every", "100", "--lora-blocks", "2", *extra]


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
    fresh = build_model(load_backbone("dinov3_vits16"), n_extra=9, lora_blocks=[0, 1])
    expected = {name for name, p in fresh.named_parameters() if p.requires_grad}
    assert len(expected) == 1 + 2 * 2 * 2  # kernel + (A, B) for qkv and proj in blocks 0 and 1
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



def test_lora_blocks_default_to_none(train, data_dir, tmp_path):
    assert train.parse_args(["--out", "x"]).lora_blocks == 0

    out = tmp_path / "run"
    train.main(run_args(data_dir, out, "--steps", "2", "--lora-blocks", "0"))

    assert json.loads((out / "config.json").read_text())["lora_blocks"] == 0
    checkpoint = torch.load(out / "checkpoint.pt")
    assert set(checkpoint["student"]) == {"patch_embed.extra.weight"}
    assert torch.count_nonzero(checkpoint["student"]["patch_embed.extra.weight"]) > 0


def test_lora_blocks_can_be_any_number_up_to_the_blocks_of_the_model(train, data_dir, tmp_path):
    out = tmp_path / "all"
    train.main(run_args(data_dir, out, "--steps", "1", "--lora-blocks", "12"))  # the tiny model has 12 blocks
    names = set(torch.load(out / "checkpoint.pt")["student"])
    assert len(names) == 1 + 2 * 2 * 12
    assert any(name.startswith("blocks.11.") for name in names)

    with pytest.raises(ValueError, match="outside 0..11"):
        train.main(run_args(data_dir, tmp_path / "too_many", "--steps", "1", "--lora-blocks", "13"))
    with pytest.raises(SystemExit):
        train.parse_args(["--out", "x", "--lora-blocks", "-1"])


def test_resume_rejects_a_changed_number_of_lora_blocks(train, data_dir, tmp_path):
    out = tmp_path / "run"
    train.main(run_args(data_dir, out, "--steps", "4", "--stop-at", "2"))
    with pytest.raises(ValueError, match="lora_blocks"):
        train.main(run_args(data_dir, out, "--steps", "4", "--lora-blocks", "3", "--resume"))


def test_resume_of_a_run_from_before_lora_blocks_keeps_lora_in_every_block(train, data_dir, tmp_path):
    # A run folder as the script wrote it before --lora-blocks existed: LoRA in all blocks, no such setting saved.
    out = tmp_path / "old"
    out.mkdir()
    args = train.parse_args(run_args(data_dir, out, "--steps", "4"))
    newer = ("lora_blocks", "train_rgb", "band_dropout")
    old_config = {k: v for k, v in vars(args).items() if k in train.RESUME_KEYS and k not in newer}
    (out / "config.json").write_text(json.dumps(old_config))
    torch.manual_seed(0)
    student = build_model(load_backbone("dinov3_vits16"), n_extra=9)
    optimiser = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=1e-3)
    train.save_checkpoint(out / "checkpoint.pt", student, student, optimiser, step=2)

    train.main(run_args(data_dir, out, "--steps", "4", "--resume"))

    assert [line["step"] for line in read_log(out)] == [3, 4]
    checkpoint = torch.load(out / "checkpoint.pt")
    assert checkpoint["step"] == 4
    assert len(checkpoint["student"]) == 1 + 2 * 2 * 12  # still LoRA in all 12 blocks
    assert "lora_blocks" not in json.loads((out / "config.json").read_text())  # so it resumes again the same way


def test_train_rgb_trains_the_rgb_kernel_and_the_teacher_follows(train, data_dir, tmp_path):
    out = tmp_path / "run"
    train.main(run_args(data_dir, out, "--steps", "3", "--lr", "1e-3", "--train-rgb"))

    assert json.loads((out / "config.json").read_text())["train_rgb"] is True
    checkpoint = torch.load(out / "checkpoint.pt")
    torch.manual_seed(0)
    original = load_backbone("dinov3_vits16").patch_embed.proj  # the run started from these values (seed 0)
    for name, start in (("patch_embed.rgb.proj.weight", original.weight), ("patch_embed.rgb.proj.bias", original.bias)):
        student, teacher = checkpoint["student"][name], checkpoint["teacher"][name]
        assert not torch.equal(student, start), name
        # The teacher is a moving average: it has left the start, but less far than the student.
        assert 0 < (teacher - start).abs().max() < (student - start).abs().max(), name

    frozen = tmp_path / "frozen"
    train.main(run_args(data_dir, frozen, "--steps", "1"))
    assert json.loads((frozen / "config.json").read_text())["train_rgb"] is False
    assert not any("patch_embed.rgb" in name for name in torch.load(frozen / "checkpoint.pt")["student"])


def test_train_rgb_resume_matches_an_uninterrupted_run_and_cannot_be_switched(train, data_dir, tmp_path):
    train.main(run_args(data_dir, tmp_path / "whole", "--steps", "4", "--train-rgb"))
    out = tmp_path / "resumed"
    train.main(run_args(data_dir, out, "--steps", "4", "--stop-at", "2", "--train-rgb"))
    with pytest.raises(ValueError, match="train_rgb"):
        train.main(run_args(data_dir, out, "--steps", "4", "--resume"))
    train.main(run_args(data_dir, out, "--steps", "4", "--resume", "--train-rgb"))

    whole, resumed = torch.load(tmp_path / "whole" / "checkpoint.pt"), torch.load(out / "checkpoint.pt")
    for part in ("student", "teacher"):
        assert set(resumed[part]) == set(whole[part])
        for name, value in whole[part].items():
            assert torch.allclose(resumed[part][name], value, atol=1e-6), (part, name)


def test_band_dropout_changes_training_and_resumes_exactly(train, data_dir, tmp_path):
    with pytest.raises(SystemExit):
        train.parse_args(["--out", "x", "--band-dropout", "1.5"])
    assert train.parse_args(["--out", "x"]).band_dropout == 0.0

    train.main(run_args(data_dir, tmp_path / "plain", "--steps", "4", "--lr", "1e-3"))
    train.main(run_args(data_dir, tmp_path / "whole", "--steps", "4", "--lr", "1e-3", "--band-dropout", "0.5"))
    plain, whole = read_log(tmp_path / "plain"), read_log(tmp_path / "whole")
    assert json.loads((tmp_path / "whole" / "config.json").read_text())["band_dropout"] == 0.5
    assert whole[0]["loss"] == pytest.approx(plain[0]["loss"], abs=1e-6)  # step 1: the extra-band kernel is still zero
    assert whole[-1]["loss"] != pytest.approx(plain[-1]["loss"], abs=1e-6)

    out = tmp_path / "resumed"
    train.main(run_args(data_dir, out, "--steps", "4", "--lr", "1e-3", "--band-dropout", "0.5", "--stop-at", "2"))
    with pytest.raises(ValueError, match="band_dropout"):
        train.main(run_args(data_dir, out, "--steps", "4", "--lr", "1e-3", "--band-dropout", "0.25", "--resume"))
    train.main(run_args(data_dir, out, "--steps", "4", "--lr", "1e-3", "--band-dropout", "0.5", "--resume"))

    assert [line["loss"] for line in read_log(out)] == pytest.approx([line["loss"] for line in whole], abs=1e-6)
    a, b = torch.load(tmp_path / "whole" / "checkpoint.pt"), torch.load(out / "checkpoint.pt")
    for part in ("student", "teacher"):
        for name, value in a[part].items():
            assert torch.allclose(b[part][name], value, atol=1e-6), (part, name)


def test_holdout_check_uses_all_bands_also_with_band_dropout(train, data_dir, tmp_path):
    out = tmp_path / "run"
    train.main(
        run_args(data_dir, out, "--steps", "4", "--lr", "0", "--weight-decay", "0", "--eval-every", "2", "--band-dropout", "0.5")
    )

    checks = [line["holdout"] for line in read_log(out) if "holdout" in line]
    assert len(checks) == 2 and checks[0] == checks[1]  # no random bands dropped in the check


# ---- patch size and the anchor weight ----


def test_patch_size_8_trains_8_px_kernels_and_starts_at_the_reference(train, data_dir, tmp_path):
    out = tmp_path / "run"
    train.main(run_args(data_dir, out, "--steps", "3", "--patch-size", "8", "--train-rgb", "--eval-every", "3"))

    assert json.loads((out / "config.json").read_text())["patch_size"] == 8
    checkpoint = torch.load(out / "checkpoint.pt")
    for part in ("student", "teacher"):
        assert checkpoint[part]["patch_embed.rgb.proj.weight"].shape == (384, 3, 8, 8)
        assert checkpoint[part]["patch_embed.extra.weight"].shape == (384, 9, 8, 8)
    log = read_log(out)
    # Step 1 is measured before any update: the student still equals the reference on the enlarged tile.
    assert log[0]["anchor"] == pytest.approx(0.0, abs=1e-5)
    assert log[0]["patch"] > 0  # 32 px tiles at patch 8: a 4 x 4 grid with masked patches
    assert "holdout" in log[-1] and "anchor" in log[-1]["holdout"]  # the hold-out check runs at patch 8 too

    default = tmp_path / "default"
    train.main(run_args(data_dir, default, "--steps", "1"))
    assert json.loads((default / "config.json").read_text())["patch_size"] is None  # the backbone's own
    assert torch.load(default / "checkpoint.pt")["student"]["patch_embed.extra.weight"].shape == (384, 9, 16, 16)


def test_resume_rejects_a_changed_patch_size_and_matches_an_uninterrupted_run(train, data_dir, tmp_path):
    train.main(run_args(data_dir, tmp_path / "whole", "--steps", "4", "--patch-size", "8"))
    out = tmp_path / "resumed"
    train.main(run_args(data_dir, out, "--steps", "4", "--stop-at", "2", "--patch-size", "8"))
    with pytest.raises(ValueError, match="patch_size"):
        train.main(run_args(data_dir, out, "--steps", "4", "--resume"))
    train.main(run_args(data_dir, out, "--steps", "4", "--resume", "--patch-size", "8"))

    assert [line["step"] for line in read_log(out)] == [1, 2, 3, 4]
    whole, resumed = torch.load(tmp_path / "whole" / "checkpoint.pt"), torch.load(out / "checkpoint.pt")
    for part in ("student", "teacher"):
        for name, value in whole[part].items():
            assert torch.allclose(resumed[part][name], value, atol=1e-6), (part, name)


def test_resume_of_a_run_from_before_patch_size_keeps_the_backbones_patch_size(train, data_dir, tmp_path):
    out = tmp_path / "old"
    train.main(run_args(data_dir, out, "--steps", "4", "--stop-at", "2"))
    config = json.loads((out / "config.json").read_text())
    del config["patch_size"]  # as the script wrote it before --patch-size existed
    (out / "config.json").write_text(json.dumps(config))

    train.main(run_args(data_dir, out, "--steps", "4", "--resume"))

    assert [line["step"] for line in read_log(out)] == [1, 2, 3, 4]
    assert torch.load(out / "checkpoint.pt")["student"]["patch_embed.extra.weight"].shape == (384, 9, 16, 16)
    with pytest.raises(ValueError, match="patch_size"):
        train.main(run_args(data_dir, out, "--steps", "4", "--resume", "--patch-size", "8"))


def test_anchor_weight_defaults_to_zero_and_cannot_change_on_resume(train, data_dir, tmp_path):
    assert train.parse_args(["--out", "x"]).anchor_weight == 0.0

    out = tmp_path / "run"
    train.main(run_args(data_dir, out, "--steps", "4", "--stop-at", "2", "--anchor-weight", "1"))
    assert json.loads((out / "config.json").read_text())["anchor_weight"] == 1.0
    with pytest.raises(ValueError, match="anchor_weight"):  # the default would silently drop the anchor
        train.main(run_args(data_dir, out, "--steps", "4", "--resume"))
    train.main(run_args(data_dir, out, "--steps", "4", "--resume", "--anchor-weight", "1"))
    assert [line["step"] for line in read_log(out)] == [1, 2, 3, 4]


def test_norm_reaches_the_training_holdout_and_monitor_tiles_and_is_saved(train, data_dir, tmp_path, monkeypatch):
    used = []

    def spy(name):
        original = getattr(train, name)

        def wrapped(*args, **kwargs):
            used.append((name, kwargs.get("split"), kwargs["norm"]))
            return original(*args, **kwargs)

        monkeypatch.setattr(train, name, wrapped)

    spy("MMEarthS2")
    spy("Monitor")
    out = tmp_path / "run"
    train.main(run_args(data_dir, out, "--steps", "1", "--norm", "imagenet", "--eval-every", "1", "--monitor-every", "1"))

    assert used == [("MMEarthS2", "train", "imagenet"), ("MMEarthS2", "holdout", "imagenet"), ("Monitor", None, "imagenet")]
    assert json.loads((out / "config.json").read_text())["norm"] == "imagenet"
    assert train.parse_args(["--out", "x"]).norm == "sat"


def test_web_weights_need_the_imagenet_norm(train, capsys):
    web = ["--out", "x", "--weights", "weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"]
    with pytest.raises(SystemExit):
        train.parse_args(web)
    assert "--norm imagenet" in capsys.readouterr().err
    assert train.parse_args([*web, "--norm", "imagenet"]).norm == "imagenet"
    assert train.parse_args(["--out", "x", "--weights", "weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"]).norm == "sat"


def test_norm_cannot_change_on_resume_and_runs_from_before_it_are_sat(train, data_dir, tmp_path):
    out = tmp_path / "old"
    train.main(run_args(data_dir, out, "--steps", "4", "--stop-at", "2"))
    config = json.loads((out / "config.json").read_text())
    del config["norm"]  # as the script wrote it before --norm existed
    (out / "config.json").write_text(json.dumps(config))

    with pytest.raises(ValueError, match="norm"):
        train.main(run_args(data_dir, out, "--steps", "4", "--resume", "--norm", "imagenet"))
    train.main(run_args(data_dir, out, "--steps", "4", "--resume"))
    assert [line["step"] for line in read_log(out)] == [1, 2, 3, 4]


def test_patch_size_must_be_positive(train):
    with pytest.raises(SystemExit):
        train.parse_args(["--out", "x", "--patch-size", "0"])


# ---- gradient accumulation (--micro-batch) ----


def assert_same_checkpoints(a, b, atol):
    a, b = torch.load(a / "checkpoint.pt"), torch.load(b / "checkpoint.pt")
    for part in ("student", "teacher"):
        assert set(a[part]) == set(b[part])
        for name, value in a[part].items():
            assert torch.allclose(b[part][name], value, atol=atol), (part, name)


def test_a_micro_batch_of_the_whole_batch_changes_nothing(train, data_dir, tmp_path):
    assert train.parse_args(["--out", "x"]).micro_batch is None

    train.main(run_args(data_dir, tmp_path / "whole", "--steps", "3"))
    train.main(run_args(data_dir, tmp_path / "micro", "--steps", "3", "--micro-batch", "4"))  # the batch size

    assert json.loads((tmp_path / "micro" / "config.json").read_text())["micro_batch"] == 4
    assert_same_checkpoints(tmp_path / "whole", tmp_path / "micro", atol=0)
    assert [line["loss"] for line in read_log(tmp_path / "micro")] == [line["loss"] for line in read_log(tmp_path / "whole")]


def test_micro_batches_give_the_gradient_of_the_whole_batch_without_koleo(train, data_dir, tmp_path):
    # KoLeo compares the tiles of one pass with each other, so it is the only part that depends on how
    # the batch is split. Without it, two passes of 2 tiles are one update on the same 4 tiles.
    common = ("--steps", "3", "--koleo-weight", "0", "--train-rgb")
    train.main(run_args(data_dir, tmp_path / "whole", *common))
    train.main(run_args(data_dir, tmp_path / "micro", *common, "--micro-batch", "2"))

    whole, micro = read_log(tmp_path / "whole"), read_log(tmp_path / "micro")
    assert [line["step"] for line in micro] == [1, 2, 3]
    for name in ("loss", "cls", "patch", "anchor"):
        assert micro[0][name] == pytest.approx(whole[0][name], abs=1e-5), name
    assert_same_checkpoints(tmp_path / "whole", tmp_path / "micro", atol=1e-4)


def test_micro_batches_that_do_not_divide_the_batch_use_every_tile(train, data_dir, tmp_path):
    common = ("--steps", "2", "--koleo-weight", "0")
    train.main(run_args(data_dir, tmp_path / "whole", *common))
    train.main(run_args(data_dir, tmp_path / "micro", *common, "--micro-batch", "3"))  # passes of 3 and 1 tiles

    assert_same_checkpoints(tmp_path / "whole", tmp_path / "micro", atol=1e-4)


def test_micro_batch_resumes_exactly_and_cannot_change_on_resume(train, data_dir, tmp_path):
    train.main(run_args(data_dir, tmp_path / "whole", "--steps", "4", "--micro-batch", "2"))
    out = tmp_path / "resumed"
    train.main(run_args(data_dir, out, "--steps", "4", "--stop-at", "2", "--micro-batch", "2"))
    with pytest.raises(ValueError, match="micro_batch"):
        train.main(run_args(data_dir, out, "--steps", "4", "--resume"))
    train.main(run_args(data_dir, out, "--steps", "4", "--resume", "--micro-batch", "2"))

    assert_same_checkpoints(tmp_path / "whole", out, atol=1e-6)
    with pytest.raises(SystemExit):
        train.parse_args(["--out", "x", "--micro-batch", "0"])


def test_resume_of_a_run_from_before_micro_batch_uses_the_whole_batch(train, data_dir, tmp_path):
    out = tmp_path / "old"
    train.main(run_args(data_dir, out, "--steps", "4", "--stop-at", "2"))
    config = json.loads((out / "config.json").read_text())
    del config["micro_batch"]  # as the script wrote it before --micro-batch existed
    (out / "config.json").write_text(json.dumps(config))

    train.main(run_args(data_dir, out, "--steps", "4", "--resume"))

    assert [line["step"] for line in read_log(out)] == [1, 2, 3, 4]


def tracked_args(data_dir, out, uri, *extra):
    return run_args(data_dir, out, "--mlflow-experiment", "exp", "--mlflow-uri", uri, *extra)


def tracked_runs(uri):
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=uri)
    return client, client.search_runs([client.get_experiment_by_name("exp").experiment_id])


def test_tracked_run_logs_settings_and_every_step_to_mlflow(train, data_dir, tmp_path):
    out, uri = tmp_path / "run", f"sqlite:///{tmp_path / 'mlflow.db'}"
    train.main(tracked_args(data_dir, out, uri, "--steps", "3"))

    client, runs = tracked_runs(uri)
    assert len(runs) == 1
    run = runs[0]
    assert run.info.run_name == "run" and run.info.status == "FINISHED"  # the name defaults to the --out folder
    config = json.loads((out / "config.json").read_text())
    assert run.data.params == {name: str(value) for name, value in config.items()}
    assert run.data.params["steps"] == "3" and run.data.params["anchor_weight"] == "0.0"
    assert run.data.tags["out"] == str(out)
    assert [f.path for f in client.list_artifacts(run.info.run_id)] == ["config.json"]

    log = read_log(out)
    for name in ("loss", "cls", "patch", "koleo", "anchor", "lr"):
        history = client.get_metric_history(run.info.run_id, name)
        assert [m.step for m in history] == [1, 2, 3], name
        assert [m.value for m in history] == pytest.approx([line[name] for line in log]), name


def test_tracked_run_logs_holdout_checks_under_their_own_names(train, data_dir, tmp_path):
    out, uri = tmp_path / "run", f"sqlite:///{tmp_path / 'mlflow.db'}"
    train.main(tracked_args(data_dir, out, uri, "--steps", "4", "--eval-every", "2", "--run-name", "named"))

    client, runs = tracked_runs(uri)
    assert runs[0].info.run_name == "named"
    checks = [line for line in read_log(out) if "holdout" in line]
    for name in ("loss", "anchor", "extra_band_effect_student", "extra_band_effect_teacher"):
        history = client.get_metric_history(runs[0].info.run_id, f"holdout/{name}")
        assert [m.step for m in history] == [2, 4], name
        assert [m.value for m in history] == pytest.approx([line["holdout"][name] for line in checks]), name


def test_resume_continues_the_same_mlflow_run(train, data_dir, tmp_path):
    out, uri = tmp_path / "run", f"sqlite:///{tmp_path / 'mlflow.db'}"
    train.main(tracked_args(data_dir, out, uri, "--steps", "4", "--stop-at", "2"))
    train.main(tracked_args(data_dir, out, uri, "--steps", "4", "--resume"))

    client, runs = tracked_runs(uri)
    assert len(runs) == 1
    assert [m.step for m in client.get_metric_history(runs[0].info.run_id, "loss")] == [1, 2, 3, 4]
    assert runs[0].info.status == "FINISHED"


def test_untracked_run_does_not_import_mlflow_or_write_a_store(data_dir, tmp_path):
    args = run_args(data_dir, tmp_path / "run", "--steps", "1")
    code = (
        "import runpy, sys\n"
        f"sys.argv = {[str(SCRIPT), *args]!r}\n"
        f"runpy.run_path({str(SCRIPT)!r}, run_name='__main__')\n"
        "print('mlflow imported:', 'mlflow' in sys.modules)\n"
    )
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    result = subprocess.run([sys.executable, "-c", code], cwd=cwd, capture_output=True, text=True, check=True)

    assert "mlflow imported: False" in result.stdout
    assert list(cwd.iterdir()) == []
    assert not (tmp_path / "run" / "mlflow_run_id.txt").exists()


def monitor_lines(out):
    return [line for line in read_log(out) if "monitor" in line]


def test_monitoring_is_off_by_default(train, data_dir, tmp_path):
    out = tmp_path / "run"
    train.main(run_args(data_dir, out, "--steps", "1"))
    assert monitor_lines(out) == []


def test_monitoring_logs_erank_from_step_0_and_does_not_change_the_training(train, data_dir, tmp_path):
    train.main(run_args(data_dir, tmp_path / "plain", "--steps", "4"))
    out = tmp_path / "monitored"
    train.main(run_args(data_dir, out, "--steps", "4", "--monitor-every", "2"))

    lines = monitor_lines(out)
    assert [line["step"] for line in lines] == [0, 2, 4]
    for line in lines:
        # no kNN without --knn-dir
        assert set(line["monitor"]) == {"erank_cls", "erank_cls_pct", "erank_patch", "erank_patch_pct"}
        assert line["monitor"]["erank_patch"] > 1

    losses = lambda run: [line["loss"] for line in read_log(run) if "loss" in line]  # noqa: E731
    assert losses(out) == losses(tmp_path / "plain")
    assert_same_checkpoints(tmp_path / "plain", out, atol=0)


def test_a_resumed_run_does_not_repeat_the_step_0_check(train, data_dir, tmp_path):
    out = tmp_path / "run"
    args = ["--steps", "4", "--monitor-every", "2"]
    train.main(run_args(data_dir, out, *args, "--stop-at", "2"))
    train.main(run_args(data_dir, out, *args, "--resume"))
    assert [line["step"] for line in monitor_lines(out)] == [0, 2, 4]


def test_monitoring_with_knn_goes_to_the_log_and_to_mlflow(train, data_dir, tmp_path, monkeypatch):
    import finetuning.monitor
    from benchmarking.tests.test_data import FakeGeobenchDataset
    from finetuning.tests.test_monitor import so2sat_sample

    class FakeTask:
        def get_dataset(self, split):
            assert split in ("train", "valid")  # never the test split
            return FakeGeobenchDataset([so2sat_sample(label) for label in (0, 1, 2)])

    monkeypatch.setattr(finetuning.monitor, "find_knn_task", lambda name, folder: FakeTask())
    out, uri = tmp_path / "run", f"sqlite:///{tmp_path / 'mlflow.db'}"
    train.main(tracked_args(data_dir, out, uri, "--steps", "2", "--monitor-every", "2", "--knn-dir", "x", "--knn-k", "1"))

    lines = monitor_lines(out)
    eranks = {"erank_cls", "erank_patch", "erank_cls_knn"}
    names = eranks | {f"{name}_pct" for name in eranks} | {"knn_val_acc"}
    assert all(set(line["monitor"]) == names for line in lines)
    assert all(0 <= line["monitor"]["knn_val_acc"] <= 1 for line in lines)  # its value: test_monitor.py
    client, runs = tracked_runs(uri)
    for name in names:
        history = client.get_metric_history(runs[0].info.run_id, f"monitor/{name}")
        assert [m.step for m in history] == [0, 2], name
        assert [m.value for m in history] == pytest.approx([line["monitor"][name] for line in lines]), name


@pytest.mark.parametrize(
    "extra", [["--monitor-every", "-1"], ["--knn-task", "m-bigearthnet"], ["--knn-k", "0"], ["--knn-dir", "x"]]
)
def test_bad_monitor_settings_are_rejected(train, extra):
    with pytest.raises(SystemExit):
        train.parse_args(["--out", "x", *extra])
