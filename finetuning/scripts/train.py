"""Finetune DINOv3 on MMEarth Sentinel-2 with LoRA and a zero-initialised extra-band patch embedding.

Three models, all built from the same DINOv3 weights:
    reference  plain frozen DINOv3 on RGB, never updated
    student    adapted model; its extra-band kernel and its LoRA matrices (--lora-blocks: in the first
               N blocks, default 0 = no LoRA) are the only tensors that train; with --train-rgb the
               RGB patch-embedding kernel and bias train too; with --patch-size 8 its RGB and
               extra-band patches are 8 px instead of DINOv3's 16 (finetuning.model.set_patch_size)
    teacher    copy of the student whose adapter tensors follow the student's by a moving average

The loss is finetuning.objective.compute_loss (one view; --band-dropout zeroes extra bands for the student).
The anchor to plain DINOv3 is off by default (--anchor-weight 0): its distance is logged, not trained on.
With --micro-batch M a step runs its batch in passes of M tiles and adds up their gradients before the one
update (less memory). The update is that of the whole batch except for KoLeo, which then compares M tiles.

Output in <out>/:
    checkpoint.pt  adapter tensors of the student and the teacher, optimiser state, step
    config.json    the settings of the run
    log.jsonl      one line per training step, plus one line per hold-out check and per monitor check

With --monitor-every the effective rank and, with --knn-dir, the kNN accuracy of the teacher's features are
measured during the run (finetuning/monitor.py).

With --mlflow-experiment the settings and the numbers of log.jsonl also go to MLflow (finetuning/tracking.py).

Example:
    python finetuning/scripts/train.py --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
        --device mps --out weights/finetuned/smoke
The web weights (dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth) need --norm imagenet.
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

from benchmarking.data import RGB_NORMS  # noqa: E402
from finetuning.data import EXTRA_BANDS, MMEarthS2  # noqa: E402
from finetuning.model import build_model, load_trainable_state_dict, trainable_state_dict  # noqa: E402
from finetuning.monitor import KNN_TASKS, Monitor  # noqa: E402
from finetuning.objective import anchor_distance, compute_loss, ema_update, sample_patch_masks  # noqa: E402
from finetuning.tracking import NullTracker, start_run  # noqa: E402
from misc.backbone import load_backbone  # noqa: E402

# A resumed run must use the same values for these as the run it continues.
RESUME_KEYS = ("model", "norm", "lora_blocks", "train_rgb", "patch_size", "band_dropout", "anchor_weight", "rank", "alpha", "steps", "batch_size", "micro_batch", "lr", "weight_decay", "warmup", "ema", "seed")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / "data" / "mmearth" / "data_100k_v001"))
    p.add_argument("--model", default="dinov3_vitl16")
    p.add_argument("--weights", default=None, help="DINOv3 .pth file; omit for random weights (tests only)")
    p.add_argument("--norm", default="sat", choices=tuple(RGB_NORMS),
                   help="RGB normalisation: sat for the satellite (SAT-493M) weights, imagenet for the web (LVD-1689M) weights")
    p.add_argument("--out", required=True, help="output folder, e.g. weights/finetuned/<run>")
    p.add_argument("--device", default="cpu")
    p.add_argument("--lora-blocks", type=int, default=0, help="LoRA in the first N blocks; 0 = none, up to all")
    p.add_argument("--train-rgb", action="store_true", help="also train the RGB patch-embedding kernel and bias")
    p.add_argument("--patch-size", type=int, default=None, help="patch size in px for all bands; default the backbone's (16)")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--micro-batch", type=int, default=None, help="tiles per forward/backward pass; default the whole batch")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.04)
    p.add_argument("--warmup", type=int, default=None, help="warmup steps; default 10%% of --steps")
    p.add_argument("--clip-grad", type=float, default=3.0)
    p.add_argument("--ema", type=float, default=0.994, help="teacher momentum")
    p.add_argument("--band-dropout", type=float, default=0.0, help="probability that the student loses an extra band")
    p.add_argument("--koleo-weight", type=float, default=0.1)
    p.add_argument("--anchor-weight", type=float, default=0.0, help="0 = the anchor is measured, not trained on")
    p.add_argument("--eval-every", type=int, default=100, help="steps between hold-out checks; 0 = never")
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--monitor-every", type=int, default=0, help="steps between effective-rank and kNN checks of the teacher, from step 0; 0 = never")
    p.add_argument("--knn-dir", default=None, help="GEO-Bench folder .../classification_v1.0 for the kNN check; omit for effective rank only")
    p.add_argument("--knn-task", default="m-so2sat", choices=KNN_TASKS)
    p.add_argument("--knn-k", type=int, default=20, help="neighbours of the kNN check")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue from <out>/checkpoint.pt")
    p.add_argument("--stop-at", type=int, default=None, help="stop after this step (resume later); default --steps")
    p.add_argument("--mlflow-experiment", default=None, help="track the run in this MLflow experiment; omit for no tracking")
    p.add_argument("--mlflow-uri", default=None, help="MLflow store; default sqlite:///<repo>/mlflow.db")
    p.add_argument("--run-name", default=None, help="name of the MLflow run; default the name of the --out folder")
    args = p.parse_args(argv)
    if args.weights and "lvd1689m" in Path(args.weights).name and args.norm != "imagenet":
        p.error("the web (LVD-1689M) weights need --norm imagenet")
    if args.lora_blocks < 0:
        p.error("--lora-blocks must be 0 or more")
    if args.patch_size is not None and args.patch_size < 1:
        p.error("--patch-size must be 1 or more")
    if args.micro_batch is not None and args.micro_batch < 1:
        p.error("--micro-batch must be 1 or more")
    if not 0 <= args.band_dropout <= 1:
        p.error("--band-dropout must be between 0 and 1")
    if args.monitor_every < 0:
        p.error("--monitor-every must be 0 or more")
    if args.knn_dir and not args.monitor_every:
        p.error("--knn-dir needs --monitor-every")
    if args.knn_k < 1:
        p.error("--knn-k must be 1 or more")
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
    untracked = ("resume", "stop_at", "mlflow_experiment", "mlflow_uri", "run_name")
    config = {k: v for k, v in vars(args).items() if k not in untracked}

    lora_blocks = range(args.lora_blocks)  # the first N blocks
    if args.resume:
        if not (out / "checkpoint.pt").is_file():
            raise FileNotFoundError(f"--resume: no checkpoint.pt in {out}")
        saved = json.loads((out / "config.json").read_text())
        if "lora_blocks" not in saved:
            # A run from before --lora-blocks existed has LoRA in every block; it continues that way.
            lora_blocks = None
            del config["lora_blocks"]
        saved.setdefault("norm", "sat")  # runs from before --norm existed
        saved.setdefault("train_rgb", False)  # runs from before --train-rgb existed had it frozen
        saved.setdefault("band_dropout", 0.0)  # and no band dropout
        saved.setdefault("patch_size", None)  # and the backbone's own patch size
        saved.setdefault("micro_batch", None)  # and the whole batch in one pass
        changed = [k for k in RESUME_KEYS if saved.get(k) != config.get(k)]
        if changed:
            raise ValueError(f"--resume: these settings differ from the saved run: {changed}")

    seed_everything(args.seed)  # also fixes the random LoRA A matrices
    reference = load_backbone(args.model, args.weights, device=args.device)
    student = build_model(
        copy.deepcopy(reference),
        len(EXTRA_BANDS),
        args.rank,
        args.alpha,
        lora_blocks=lora_blocks,
        train_rgb=args.train_rgb,
        patch_size=args.patch_size,
    )
    # The teacher keeps the student's requires_grad flags so that trainable_state_dict works on it;
    # it only ever runs under no_grad and is never given to the optimiser.
    teacher = copy.deepcopy(student)

    params = [p for p in student.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    print(f"trainable parameters: {sum(p.numel() for p in params):,}")

    start = 0
    if args.resume:
        checkpoint = torch.load(out / "checkpoint.pt")
        load_trainable_state_dict(student, checkpoint["student"])
        load_trainable_state_dict(teacher, checkpoint["teacher"])
        optimiser.load_state_dict(checkpoint["optimiser"])
        start = checkpoint["step"]
        print(f"resumed from step {start}")
    (out / "config.json").write_text(json.dumps(config, indent=2))

    tracker = NullTracker()
    if args.mlflow_experiment:
        tracker = start_run(args.mlflow_experiment, args.run_name or out.name, out, args.mlflow_uri, args.resume)
        if start == 0:  # MLflow refuses to change a setting it already holds, so a resumed run logs none
            tracker.log_params(config)
            tracker.log_file(out / "config.json")

    train_set = MMEarthS2(args.data, split="train", norm=args.norm)
    batches = StepBatches(len(train_set), args.batch_size, start, args.steps, args.seed)
    loader = DataLoader(train_set, batch_sampler=batches, num_workers=args.workers)

    eval_batches, eval_masks = [], []
    if args.eval_every:
        holdout = MMEarthS2(args.data, split="holdout", norm=args.norm)
        n_eval = min(len(holdout), args.eval_batches * args.batch_size)
        tiles = [holdout[i] for i in range(n_eval)]
        eval_batches = [torch.stack(tiles[i : i + args.batch_size]) for i in range(0, n_eval, args.batch_size)]
        seed_everything(args.seed)  # the same masks at every check, also after a resume
        for x in eval_batches:
            grid = (x.shape[2] // student.patch_size, x.shape[3] // student.patch_size)
            eval_masks.append(sample_patch_masks(x.shape[0], grid))

    monitor = None
    if args.monitor_every:
        monitor = Monitor(
            args.data, args.device, args.knn_dir, args.knn_task, args.knn_k, args.workers, norm=args.norm
        )

    stop = args.steps if args.stop_at is None else min(args.stop_at, args.steps)
    step, began = start, time.time()
    with tracker, open(out / "log.jsonl", "a") as log:

        def check_features(step: int) -> None:
            result = monitor.measure(teacher)
            log.write(json.dumps({"step": step, "monitor": result}) + "\n")
            log.flush()
            tracker.log_metrics(result, step, prefix="monitor/")
            print({"step": step, "monitor": result})

        if monitor and start == 0:
            check_features(0)  # plain DINOv3 on RGB: the value the training starts from
        for x in loader:  # (B, 3 + 9, H, W): R, G, B, then the extra bands
            if step >= stop:
                break
            x = x.to(args.device)
            seed_everything(args.seed + step)  # the masks of a step depend only on (seed, step)
            grid = (x.shape[2] // student.patch_size, x.shape[3] // student.patch_size)
            masks = sample_patch_masks(x.shape[0], grid)

            # One update per step. The batch runs in passes of --micro-batch tiles (default: one pass);
            # each pass adds its gradient, weighted by its share of the batch, so only one pass's
            # activations are in memory at a time.
            optimiser.zero_grad()
            micro = args.micro_batch or x.shape[0]
            parts = {}
            for i in range(0, x.shape[0], micro):
                part = compute_loss(
                    student,
                    teacher,
                    reference,
                    x[i : i + micro],
                    masks[i : i + micro],
                    koleo_weight=args.koleo_weight,
                    anchor_weight=args.anchor_weight,
                    band_dropout=args.band_dropout,
                )
                share = x[i : i + micro].shape[0] / x.shape[0]
                (share * part["loss"]).backward()
                for name, value in part.items():
                    parts[name] = parts.get(name, 0.0) + share * value.detach()
            lr = lr_at(step, args.lr, args.warmup, args.steps)
            for group in optimiser.param_groups:
                group["lr"] = lr
            torch.nn.utils.clip_grad_norm_(params, args.clip_grad)
            optimiser.step()
            ema_update(teacher, student, args.ema)
            step += 1

            record = {"step": step, **{k: v.item() for k, v in parts.items()}, "lr": lr}
            record["seconds"] = round(time.time() - began, 1)
            log.write(json.dumps(record) + "\n")
            tracker.log_metrics({k: v for k, v in record.items() if k != "step"}, step)
            if step == 1 or step % 10 == 0:
                print(record)

            if eval_batches and step % args.eval_every == 0:
                result = evaluate(
                    student, teacher, reference, eval_batches, eval_masks, args.koleo_weight, args.anchor_weight
                )
                log.write(json.dumps({"step": step, "holdout": result}) + "\n")
                tracker.log_metrics(result, step, prefix="holdout/")
                print({"step": step, "holdout": result})
            if monitor and step % args.monitor_every == 0:
                check_features(step)
            log.flush()

            if step % args.save_every == 0 or step == stop:
                save_checkpoint(out / "checkpoint.pt", student, teacher, optimiser, step)


if __name__ == "__main__":
    main()
