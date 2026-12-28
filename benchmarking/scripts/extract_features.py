"""Extract frozen DINOv3 features for one GEO-Bench task and cache them on disk.

Output layout:
    <out>/<task>/stats.json              per-band percentile stats from the train split
    <out>/<task>/<tag>/{train,valid,test}.npz   cls, patch_mean, labels

Example:
    python benchmarking/scripts/extract_features.py --task m-eurosat \
        --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth --device mps

A finetuned model (folder written by finetuning/scripts/train.py) is given with --adapter. It gets all
Sentinel-2 bands, preprocessed as in finetuning (benchmarking/data_s2.py); features go to
<out>/<task>/<run>-<teacher|student>-step<N>/. With a --size other than 224 the folder name ends in
-size<S>, and with --window in -win<W>. --adapter-bands rgb sets the extra bands to 0, to see what the
model does with RGB alone (<run>-<teacher|student>-step<N>-rgbonly). --fixed-rgb gives the plain backbone the RGB channels of
that same preprocessing, as the baseline to compare a finetuned model with:
    python benchmarking/scripts/extract_features.py --task m-eurosat --adapter weights/finetuned/<run>
    python benchmarking/scripts/extract_features.py --task m-eurosat --fixed-rgb \
        --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth

--panopticon runs the Panopticon foundation model instead of DINOv3, on all bands the task has (Sentinel-2;
Landsat 8 for m-forestnet; aerial RGB for m-pv4ger), each z-scored with its mean and std over the task's train
split (<out>/<task>/panopticon_band_stats.json).
Features go to <out>/<task>/panopticon_vitb14-allbands/:
    python benchmarking/scripts/extract_features.py --task m-eurosat --panopticon
--panopticon-bands rgb or nonrgb gives it only those bands, with the same statistics; the folder is then
panopticon_vitb14-rgb/ or panopticon_vitb14-nonrgb/.

--resnet50 runs a ResNet-50 pretrained with DINO on 13-band Sentinel-2 (SSL4EO-S12; benchmarking/resnet.py). One pass
gives five folders, <out>/<task>/resnet50_ssl4eo_dino-allbands-<set>/, with <set> stage1, stage2, stage3, stage4 (the
last layer) or stage234 (stages 2 to 4 side by side). The files hold patch_mean and labels: a ResNet has no CLS token.
    python benchmarking/scripts/extract_features.py --task m-eurosat --resnet50

A GEO-Bench-2 task (benv2, treesatai) is read from --gb2-dir and only works with --adapter, --fixed-rgb, --panopticon
or --resnet50.
"""

import argparse
import functools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `benchmarking` and `misc` import when run as a script

import numpy as np  # noqa: E402
import torch  # noqa: E402

from misc.backbone import default_device, load_backbone, use_full_precision_convolutions  # noqa: E402
from benchmarking.data import RGB_NORMS, GeoBenchRGB, sample_to_rgb  # noqa: E402
from benchmarking.data_gb2 import GB2_TASKS, find_gb2_task  # noqa: E402
from benchmarking.data_s2 import S2_LAYOUTS, GeoBenchS2, RGBOnly, ZeroExtraBands  # noqa: E402
from benchmarking.features import cached_extract, extract_split, load_or_compute_stats  # noqa: E402
from benchmarking.panopticon import (  # noqa: E402
    BAND_SUBSETS, PANOPTICON_TASKS, PATCH_SIZE as PANOPTICON_PATCH_SIZE, GeoBenchS2Bands, load_or_compute_band_stats,
    load_panopticon, panopticon_extract, task_bands,
)
from benchmarking.resnet import (  # noqa: E402
    WEIGHTS_FILE as RESNET_WEIGHTS_FILE, GeoBenchS2Raw13, load_resnet50,
    resnet_extract,
)
from finetuning.data import EXTRA_BANDS, extra_band_stats  # noqa: E402
from finetuning.model import build_model, load_trainable_state_dict  # noqa: E402

SPLITS = ("train", "valid", "test")
DEFAULT_SIZE = 224
# The feature sets of --resnet50: folder name ending -> the stages it holds, side by side.
RESNET_SETS = {
    "stage1": ("stage1",), "stage2": ("stage2",), "stage3": ("stage3",), "stage4": ("stage4",),
    "stage234": ("stage2", "stage3", "stage4"),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, help="GEO-Bench dataset name, e.g. m-eurosat")
    p.add_argument("--benchmark", default="classification_v1.0")
    p.add_argument("--benchmark-dir", default=None, help="defaults to $GEO_BENCH_DIR/<benchmark>")
    p.add_argument("--weights", default=None, help="weights .pth path or URL; omit for random init (pipeline check)")
    p.add_argument("--model", default="dinov3_vitl16")
    p.add_argument("--device", default=default_device())
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--size", type=int, default=DEFAULT_SIZE, help="input resolution (multiple of 16)")
    p.add_argument("--window", type=int, default=None,
                   help="cut the resized image into windows of this many pixels, run the model on each and "
                        "average the features (multiple of 16 that divides --size)")
    p.add_argument("--out", type=Path, default=ROOT / "features")
    p.add_argument("--adapter", type=Path, default=None, help="finetuned run folder (config.json, checkpoint.pt)")
    p.add_argument("--which", default="teacher", choices=("teacher", "student"), help="with --adapter")
    p.add_argument("--adapter-bands", default="all", choices=("all", "rgb"),
                   help="with --adapter: every band, or RGB with the extra bands set to 0")
    p.add_argument("--fixed-rgb", action="store_true", help="plain backbone on the RGB of the finetuning preprocessing")
    p.add_argument("--norm", default="sat", choices=tuple(RGB_NORMS),
                   help="with --fixed-rgb: RGB normalisation; imagenet for the web (LVD-1689M) weights. "
                        "A finetuned model gets the one it was trained with")
    p.add_argument("--mmearth", default=str(ROOT / "data" / "mmearth" / "data_100k_v001"),
                   help="folder with MMEarth's band statistics; with --adapter the run's own data folder is used")
    p.add_argument("--panopticon", action="store_true",
                   help="the Panopticon model on all bands of the task, instead of DINOv3")
    p.add_argument("--panopticon-bands", default="all", choices=BAND_SUBSETS,
                   help="with --panopticon: every band of the task, only RGB, or every band but RGB")
    p.add_argument("--resnet50", action="store_true",
                   help="the SSL4EO-S12 DINO ResNet-50 on all bands of the task, one folder per stage, instead of DINOv3")
    p.add_argument("--gb2-dir", type=Path, default=Path.home() / "dataset" / "geobench2",
                   help="folder with the GEO-Bench-2 downloads (for --task benv2 or treesatai)")
    args = p.parse_args(argv)
    if args.task in GB2_TASKS and not (args.adapter or args.fixed_rgb or args.panopticon or args.resnet50):
        p.error("a GEO-Bench-2 task needs --adapter, --fixed-rgb, --panopticon or --resnet50")
    if args.resnet50:
        if args.adapter or args.fixed_rgb or args.panopticon or args.weights or args.window:
            p.error("--resnet50 cannot be combined with --adapter, --fixed-rgb, --panopticon, --weights or --window")
        if args.task not in S2_LAYOUTS:
            p.error(f"--resnet50 needs one of these tasks: {sorted(S2_LAYOUTS)}")
    if args.panopticon:
        if args.adapter or args.fixed_rgb or args.weights or args.window:
            p.error("--panopticon cannot be combined with --adapter, --fixed-rgb, --weights or --window")
        if args.task not in PANOPTICON_TASKS:
            p.error(f"--panopticon needs one of these tasks: {sorted(PANOPTICON_TASKS)}")
        try:
            task_bands(args.task, args.panopticon_bands)
        except ValueError as error:  # an RGB-only task has no nonrgb set
            p.error(str(error))
        if args.size % PANOPTICON_PATCH_SIZE:
            p.error(f"with --panopticon, --size must be a multiple of {PANOPTICON_PATCH_SIZE}")
    if args.panopticon_bands != "all" and not args.panopticon:
        p.error("--panopticon-bands only applies to --panopticon")
    if args.adapter_bands != "all" and not args.adapter:
        p.error("--adapter-bands only applies to --adapter")
    if args.norm != "sat" and not args.fixed_rgb:
        p.error("--norm only applies to --fixed-rgb")
    if args.adapter and (args.weights or args.fixed_rgb):
        p.error("--adapter takes the backbone from the run; do not combine it with --weights or --fixed-rgb")
    if args.window is not None and (args.window <= 0 or args.window % 16 or args.size % args.window):
        p.error("--window must be a multiple of 16 that divides --size")
    return args


def size_suffix(args) -> str:
    """End of the feature folder name for another input size or a window. Empty at the default size without
    a window, so those folders keep the name they always had."""
    suffix = f"-size{args.size}" if args.size != DEFAULT_SIZE else ""
    return suffix + (f"-win{args.window}" if args.window else "")


def find_task(name, benchmark, benchmark_dir, gb2_dir=None):
    if name in GB2_TASKS:
        return find_gb2_task(name, gb2_dir)
    import geobench

    tasks = list(geobench.task_iterator(benchmark_name=benchmark, benchmark_dir=benchmark_dir))
    for task in tasks:
        if task.dataset_name == name:
            return task
    found = sorted(t.dataset_name for t in tasks)
    raise SystemExit(f"Task {name!r} not found in {benchmark}. Available: {found}")


def load_adapted(run: Path, which: str = "teacher", device: str = "cpu") -> tuple[torch.nn.Module, dict, int]:
    """Rebuild the finetuned model of a training run: (model, the run's settings, the checkpoint's step)."""
    config = json.loads((run / "config.json").read_text())
    weights = config["weights"]
    if weights is not None and not Path(weights).is_absolute():
        weights = str(ROOT / weights)  # train.py is started from the repository root
    torch.manual_seed(config["seed"])  # only matters without weights (tests): the same random backbone as in training
    backbone = load_backbone(config["model"], weights, device=device)
    # A run from before --lora-blocks existed has LoRA in every block.
    lora_blocks = range(config["lora_blocks"]) if "lora_blocks" in config else None
    model = build_model(
        backbone,
        len(EXTRA_BANDS),
        config["rank"],
        config["alpha"],
        lora_blocks=lora_blocks,
        train_rgb=config.get("train_rgb", False),
        patch_size=config.get("patch_size"),  # absent in runs from before --patch-size: the backbone's own
    )
    checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu")
    load_trainable_state_dict(model, checkpoint[which])
    return model.requires_grad_(False), config, checkpoint["step"]


def extract_all_bands(args, task) -> None:
    """--adapter and --fixed-rgb: the finetuning preprocessing instead of the percentile-scaled RGB."""
    if args.adapter:
        # The step is part of the name, so features cached before the run trained further are not reused.
        model, config, step = load_adapted(args.adapter, args.which, args.device)
        tag = f"{args.adapter.name}-{args.which}-step{step}"
        if args.adapter_bands == "rgb":
            tag += "-rgbonly"
        mean, std = extra_band_stats(config["data"])
        norm = config.get("norm", "sat")  # absent in runs from before train.py had --norm
        get_model = lambda: model  # noqa: E731
    else:
        tag = f"{args.model}-{Path(args.weights).stem if args.weights else 'random'}-fixedrgb"
        if args.norm != "sat":  # the default keeps the folder name it always had
            tag += f"-{args.norm}norm"
        mean, std = extra_band_stats(args.mmearth)
        norm = args.norm
        get_model = functools.cache(lambda: load_backbone(args.model, weights=args.weights, device=args.device))
    tag += size_suffix(args)

    rgb_mean, rgb_std = RGB_NORMS[norm]
    for split in SPLITS:
        dataset = GeoBenchS2(
            task.get_dataset(split=split), args.task, mean, std, size=args.size, rgb_mean=rgb_mean, rgb_std=rgb_std
        )
        if args.fixed_rgb:
            dataset = RGBOnly(dataset)
        elif args.adapter_bands == "rgb":
            dataset = ZeroExtraBands(dataset)
        path = args.out / args.task / tag / f"{split}.npz"
        feats = cached_extract(
            path, get_model, dataset, batch_size=args.batch_size, device=args.device, window=args.window
        )
        print(f"[{args.task}] {split}: {feats['cls'].shape[0]} samples, dim {feats['cls'].shape[1]} -> {path}")


def panopticon_tag(args) -> str:
    bands = "allbands" if args.panopticon_bands == "all" else args.panopticon_bands
    return f"panopticon_vitb14-{bands}" + size_suffix(args)


def extract_panopticon(args, task) -> None:
    """--panopticon: the task's bands, z-scored with the statistics of its train split."""
    task_dir = args.out / args.task
    mean, std = load_or_compute_band_stats(
        task_dir / "panopticon_band_stats.json", lambda: task.get_dataset(split="train"), args.task
    )
    get_model = functools.cache(lambda: load_panopticon(args.device))
    for split in SPLITS:
        dataset = GeoBenchS2Bands(
            task.get_dataset(split=split), args.task, mean, std, size=args.size, bands=args.panopticon_bands
        )
        path = task_dir / panopticon_tag(args) / f"{split}.npz"
        feats = cached_extract(
            path, get_model, dataset, batch_size=args.batch_size, device=args.device,
            extract_fn=functools.partial(panopticon_extract, chn_ids=dataset.chn_ids),
        )
        print(f"[{args.task}] {split}: {feats['cls'].shape[0]} samples, dim {feats['cls'].shape[1]} -> {path}")


def extract_resnet50(args, task) -> None:
    """--resnet50: one pass per split, saved as one folder per entry of RESNET_SETS."""
    weights = ROOT / "weights" / RESNET_WEIGHTS_FILE
    get_model = functools.cache(lambda: load_resnet50(weights, args.device))
    for split in SPLITS:
        paths = {
            name: args.out / args.task / f"resnet50_ssl4eo_dino-allbands{size_suffix(args)}-{name}" / f"{split}.npz"
            for name in RESNET_SETS
        }
        if all(path.is_file() for path in paths.values()):
            print(f"[{args.task}] {split}: cached")
            continue
        dataset = GeoBenchS2Raw13(task.get_dataset(split=split), args.task, size=args.size)
        feats = extract_split(
            get_model(), dataset, batch_size=args.batch_size, device=args.device, extract_fn=resnet_extract
        )
        for name, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            x = np.concatenate([feats[stage] for stage in RESNET_SETS[name]], axis=1)
            np.savez(path, patch_mean=x, labels=feats["labels"])
            print(f"[{args.task}] {split}: {x.shape[0]} samples, dim {x.shape[1]} -> {path}")


def main(argv=None):
    args = parse_args(argv)
    use_full_precision_convolutions()
    task = find_task(args.task, args.benchmark, args.benchmark_dir, args.gb2_dir)
    if args.panopticon:
        return extract_panopticon(args, task)
    if args.resnet50:
        return extract_resnet50(args, task)
    if args.adapter or args.fixed_rgb:
        return extract_all_bands(args, task)
    tag = f"{args.model}-{Path(args.weights).stem if args.weights else 'random'}" + size_suffix(args)
    task_dir = args.out / args.task

    train_raw = task.get_dataset(split="train")
    lo, hi = load_or_compute_stats(
        task_dir / "stats.json", lambda: (sample_to_rgb(s) for s in train_raw)
    )
    print(f"[{args.task}] RGB percentile stats lo={lo.round(1)} hi={hi.round(1)}")

    get_model = functools.cache(
        lambda: load_backbone(args.model, weights=args.weights, device=args.device)
    )
    for split in SPLITS:
        dataset = GeoBenchRGB(task.get_dataset(split=split), lo, hi, size=args.size)
        path = task_dir / tag / f"{split}.npz"
        feats = cached_extract(
            path, get_model, dataset, batch_size=args.batch_size, device=args.device, window=args.window
        )
        print(f"[{args.task}] {split}: {feats['cls'].shape[0]} samples, dim {feats['cls'].shape[1]} -> {path}")


if __name__ == "__main__":
    main()
