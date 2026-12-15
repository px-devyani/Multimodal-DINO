# Draft code: Finetuning Phase 4 (training script)
- **Date:** 2026-12-15
- **Plan:** `docs/plans/finetuning-phase4-training-script.md` (approved 2026-12-15)
- **Status:** Draft for review. **Neither file exists in the project yet.**

Run outside the project (scratchpad) on 2026-12-15:
- All 9 draft tests pass, twice in a row (about 6.5 s).
- Real ViT-L SAT-493M on MPS, real MMEarth, batch 16, 2 workers: 10 steps with `--stop-at 10`, then
  `--resume` to 20. About 2 s per step; `checkpoint.pt` is 75.6 MB; the log has 20 step lines and 2 hold-out
  lines. Step 1: `cls` 0.070, `patch` 0.327, `koleo` -0.066, `anchor` 0.000.
- Hold-out check (32 tiles) at step 10 and step 20: `loss` 0.508 → 0.474; `extra_band_effect_student`
  0.346 → 0.290; `extra_band_effect_teacher` 0.0026 → 0.0101.

Found while drafting, and how the draft differs from the plan:
- **Reproducibility needed more than the plan said.** DINOv3's mask generator also uses numpy's random
  generator, and a shuffling DataLoader cannot be resumed mid-way. The draft seeds `random`, numpy and torch
  from `seed + step` before each step's masks, and takes each step's batch from `StepBatches`, which depends
  only on (seed, step). With that, a resumed run matches an uninterrupted one in the test.
- **New option `--stop-at`** (not in the plan): stop after a given step and resume later. Needed to test
  resume with an unchanged schedule; also useful for time-limited sessions.
- **Extra-band effect is reported for the student and the teacher**, on CLS + patch features (the plan had
  the teacher's CLS only). The teacher lags far behind the student early on, and the tiny random test model's
  CLS token does not depend on the image at all, so the plan's version could not be tested.
- **The learning rate reaches 0 only after the last step**; the last step itself has a small positive rate.
- **Observation, not fixed:** in the 20 real steps the student started using the extra bands very quickly
  (effect 0.35 after 10 steps) while the training `cls` distance to the teacher rose from 0.07 to 0.31. A
  likely cause is that AdamW moves every element of the zero-initialised kernel by about the learning rate
  per step, whatever the gradient size. This bears on open question 2 of the plan (DINO trains its patch
  embedding at 0.2× the rate); to be judged in the smoke run.

## `finetuning/scripts/train.py` (new file)
```python
"""Finetune DINOv3 on MMEarth Sentinel-2 with LoRA and a zero-initialised extra-band patch embedding.

Three models, all built from the same DINOv3 weights:
    reference  plain frozen DINOv3 on RGB, never updated
    student    adapted model; its LoRA matrices and extra-band kernel are the only tensors that train
    teacher    copy of the student whose adapter tensors follow the student's by a moving average

The loss is finetuning.objective.compute_loss (first version: one view, all bands, no band dropout).

Output in <out>/:
    checkpoint.pt  adapter tensors of the student and the teacher, optimiser state, step
    config.json    the settings of the run
    log.jsonl      one line per training step, plus one line per hold-out check

Example:
    python finetuning/scripts/train.py --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
        --device mps --out weights/finetuned/smoke
"""

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `finetuning` and `misc` import when run as a script

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from finetuning.data import EXTRA_BANDS, MMEarthS2  # noqa: E402
from finetuning.model import build_model, load_trainable_state_dict, trainable_state_dict  # noqa: E402
from finetuning.objective import anchor_distance, compute_loss, ema_update, sample_patch_masks  # noqa: E402
from misc.backbone import load_backbone  # noqa: E402

# A resumed run must use the same values for these as the run it continues.
RESUME_KEYS = ("model", "rank", "alpha", "steps", "batch_size", "lr", "weight_decay", "warmup", "ema", "seed")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / "data" / "mmearth" / "data_100k_v001"))
    p.add_argument("--model", default="dinov3_vitl16")
    p.add_argument("--weights", default=None, help="DINOv3 .pth file; omit for random weights (tests only)")
    p.add_argument("--out", required=True, help="output folder, e.g. weights/finetuned/<run>")
    p.add_argument("--device", default="cpu")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.04)
    p.add_argument("--warmup", type=int, default=None, help="warmup steps; default 10%% of --steps")
    p.add_argument("--clip-grad", type=float, default=3.0)
    p.add_argument("--ema", type=float, default=0.994, help="teacher momentum")
    p.add_argument("--koleo-weight", type=float, default=0.1)
    p.add_argument("--anchor-weight", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=100, help="steps between hold-out checks; 0 = never")
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue from <out>/checkpoint.pt")
    p.add_argument("--stop-at", type=int, default=None, help="stop after this step (resume later); default --steps")
    args = p.parse_args(argv)
    if args.warmup is None:
        args.warmup = args.steps // 10
    return args


def lr_at(step: int, base_lr: float, warmup: int, total: int) -> float:
    """Learning rate for 0-based step: linear warmup to base_lr, then cosine decay towards 0."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


def seed_everything(seed: int) -> None:
    random.seed(seed)  # DINOv3's MaskingGenerator uses `random` and `np.random`
    np.random.seed(seed)
    torch.manual_seed(seed)


class StepBatches:
    """Tile indices for each step from `start` to `total`. The batch of a step depends only on
    (seed, step), so a resumed run sees the same batches as an uninterrupted one."""

    def __init__(self, n_items: int, batch_size: int, start: int, total: int, seed: int):
        self.n_items, self.batch_size, self.start, self.total, self.seed = n_items, batch_size, start, total, seed

    def __len__(self) -> int:
        return self.total - self.start

    def __iter__(self):
        per_epoch = self.n_items // self.batch_size
        order, order_epoch = None, None
        for step in range(self.start, self.total):
            epoch, i = divmod(step, per_epoch)
            if epoch != order_epoch:  # a new shuffle of the tiles for every pass over the data
                generator = torch.Generator().manual_seed(self.seed + epoch)
                order, order_epoch = torch.randperm(self.n_items, generator=generator).tolist(), epoch
            yield order[i * self.batch_size : (i + 1) * self.batch_size]


@torch.no_grad()
def evaluate(student, teacher, reference, batches: list, masks: list, koleo_weight: float, anchor_weight: float) -> dict:
    """Loss parts on fixed hold-out batches, and how much the extra bands change the features of the
    student and of the teacher: the cosine distance (CLS + patches) between the features with the
    extra bands and with the extra bands zeroed. 0 means the extra bands are ignored."""
    device = next(student.parameters()).device
    totals = {}
    for x, m in zip(batches, masks):
        x = x.to(device)
        parts = compute_loss(student, teacher, reference, x, m, koleo_weight=koleo_weight, anchor_weight=anchor_weight)

        rgb_only = x.clone()
        rgb_only[:, 3:] = 0
        for name, model in (("student", student), ("teacher", teacher)):
            effect = anchor_distance(model.forward_features(x), model.forward_features(rgb_only))
            parts[f"extra_band_effect_{name}"] = effect

        for name, value in parts.items():
            totals[name] = totals.get(name, 0.0) + value.item() / len(batches)
    return totals


def save_checkpoint(path: Path, student, teacher, optimiser, step: int) -> None:
    checkpoint = {
        "student": trainable_state_dict(student),
        "teacher": trainable_state_dict(teacher),
        "optimiser": optimiser.state_dict(),
        "step": step,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    os.replace(tmp, path)  # a crash while saving cannot leave a half-written checkpoint


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items() if k not in ("resume", "stop_at")}

    seed_everything(args.seed)  # also fixes the random LoRA A matrices
    reference = load_backbone(args.model, args.weights, device=args.device)
    student = build_model(copy.deepcopy(reference), len(EXTRA_BANDS), args.rank, args.alpha)
    # The teacher keeps the student's requires_grad flags so that trainable_state_dict works on it;
    # it only ever runs under no_grad and is never given to the optimiser.
    teacher = copy.deepcopy(student)

    params = [p for p in student.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    print(f"trainable parameters: {sum(p.numel() for p in params):,}")

    start = 0
    if args.resume:
        if not (out / "checkpoint.pt").is_file():
            raise FileNotFoundError(f"--resume: no checkpoint.pt in {out}")
        saved = json.loads((out / "config.json").read_text())
        changed = [k for k in RESUME_KEYS if saved[k] != config[k]]
        if changed:
            raise ValueError(f"--resume: these settings differ from the saved run: {changed}")
        checkpoint = torch.load(out / "checkpoint.pt")
        load_trainable_state_dict(student, checkpoint["student"])
        load_trainable_state_dict(teacher, checkpoint["teacher"])
        optimiser.load_state_dict(checkpoint["optimiser"])
        start = checkpoint["step"]
        print(f"resumed from step {start}")
    (out / "config.json").write_text(json.dumps(config, indent=2))

    train_set = MMEarthS2(args.data, split="train")
    batches = StepBatches(len(train_set), args.batch_size, start, args.steps, args.seed)
    loader = DataLoader(train_set, batch_sampler=batches, num_workers=args.workers)

    eval_batches, eval_masks = [], []
    if args.eval_every:
        holdout = MMEarthS2(args.data, split="holdout")
        n_eval = min(len(holdout), args.eval_batches * args.batch_size)
        tiles = [holdout[i] for i in range(n_eval)]
        eval_batches = [torch.stack(tiles[i : i + args.batch_size]) for i in range(0, n_eval, args.batch_size)]
        seed_everything(args.seed)  # the same masks at every check, also after a resume
        for x in eval_batches:
            grid = (x.shape[2] // student.patch_size, x.shape[3] // student.patch_size)
            eval_masks.append(sample_patch_masks(x.shape[0], grid))

    stop = args.steps if args.stop_at is None else min(args.stop_at, args.steps)
    step, began = start, time.time()
    with open(out / "log.jsonl", "a") as log:
        for x in loader:  # (B, 3 + 9, H, W): R, G, B, then the extra bands
            if step >= stop:
                break
            x = x.to(args.device)
            seed_everything(args.seed + step)  # the masks of a step depend only on (seed, step)
            grid = (x.shape[2] // student.patch_size, x.shape[3] // student.patch_size)
            masks = sample_patch_masks(x.shape[0], grid)

            parts = compute_loss(
                student, teacher, reference, x, masks, koleo_weight=args.koleo_weight, anchor_weight=args.anchor_weight
            )
            lr = lr_at(step, args.lr, args.warmup, args.steps)
            for group in optimiser.param_groups:
                group["lr"] = lr
            optimiser.zero_grad()
            parts["loss"].backward()
            torch.nn.utils.clip_grad_norm_(params, args.clip_grad)
            optimiser.step()
            ema_update(teacher, student, args.ema)
            step += 1

            record = {"step": step, **{k: v.item() for k, v in parts.items()}, "lr": lr}
            record["seconds"] = round(time.time() - began, 1)
            log.write(json.dumps(record) + "\n")
            if step == 1 or step % 10 == 0:
                print(record)

            if eval_batches and step % args.eval_every == 0:
                result = evaluate(
                    student, teacher, reference, eval_batches, eval_masks, args.koleo_weight, args.anchor_weight
                )
                log.write(json.dumps({"step": step, "holdout": result}) + "\n")
                print({"step": step, "holdout": result})
            log.flush()

            if step % args.save_every == 0 or step == stop:
                save_checkpoint(out / "checkpoint.pt", student, teacher, optimiser, step)


if __name__ == "__main__":
    main()
```

## `finetuning/tests/test_train.py` (new file)
```python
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
```
