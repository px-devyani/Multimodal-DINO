"""Extract frozen DINOv3 features for one GEO-Bench task and cache them on disk.

Output layout:
    <out>/<task>/stats.json              per-band percentile stats from the train split
    <out>/<task>/<tag>/{train,valid,test}.npz   cls, patch_mean, labels

Example:
    python benchmarking/scripts/extract_features.py --task m-eurosat \
        --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth --device mps
"""

import argparse
import functools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `benchmarking` and `misc` import when run as a script

import torch  # noqa: E402

from misc.backbone import load_backbone  # noqa: E402
from benchmarking.data import GeoBenchRGB, sample_to_rgb  # noqa: E402
from benchmarking.features import cached_extract, load_or_compute_stats  # noqa: E402

SPLITS = ("train", "valid", "test")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, help="GEO-Bench dataset name, e.g. m-eurosat")
    p.add_argument("--benchmark", default="classification_v1.0")
    p.add_argument("--benchmark-dir", default=None, help="defaults to $GEO_BENCH_DIR/<benchmark>")
    p.add_argument("--weights", default=None, help="weights .pth path or URL; omit for random init (pipeline check)")
    p.add_argument("--model", default="dinov3_vitl16")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--size", type=int, default=224, help="input resolution (multiple of 16)")
    p.add_argument("--out", type=Path, default=ROOT / "features")
    return p.parse_args(argv)


def find_task(name, benchmark, benchmark_dir):
    import geobench

    tasks = list(geobench.task_iterator(benchmark_name=benchmark, benchmark_dir=benchmark_dir))
    for task in tasks:
        if task.dataset_name == name:
            return task
    found = sorted(t.dataset_name for t in tasks)
    raise SystemExit(f"Task {name!r} not found in {benchmark}. Available: {found}")


def main(argv=None):
    args = parse_args(argv)
    task = find_task(args.task, args.benchmark, args.benchmark_dir)
    tag = f"{args.model}-{Path(args.weights).stem if args.weights else 'random'}"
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
        feats = cached_extract(path, get_model, dataset, batch_size=args.batch_size, device=args.device)
        print(f"[{args.task}] {split}: {feats['cls'].shape[0]} samples, dim {feats['cls'].shape[1]} -> {path}")


if __name__ == "__main__":
    main()
