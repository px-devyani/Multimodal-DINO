"""Outlines of the fields in each tile from SAM 3, without training and without names.

SAM 3 is asked what lies at each of 16 x 16 points of the RGB tile. Its masks become one segment number per pixel: smaller
masks on top, each connected area of at least 64 px its own segment, 0 where there is none.

The tiles are done in parts, which are kept, so a stopped run continues where it was. Splits are independent and can run at
the same time. On a machine with many cores, set OMP_NUM_THREADS to 8: without it, the run is slower.

Output, with <tag> = sam3-points16[-random<limit>]:
    <out>/segments/<task>/<tag>/<split>.npz: segments (N, H, W) uint16, classes (N, H, W) uint8 with 255 for no label,
                                             places (N,), rows (N,) = the tile's number in the split
    <out>/segments/<task>/<tag>/parts/       can be deleted once the split's file is there

Example:
    python benchmarking/scripts/predict_sam3_segments.py --task m-SA-crop-type --splits valid
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `benchmarking` and `misc` import when run as a script

import numpy as np  # noqa: E402

from benchmarking.dataset_specs import DATASETS  # noqa: E402
from benchmarking.sam3 import OUTLINE_SETTINGS, load_sam3_generator, masks_to_segments, sam3_masks  # noqa: E402
from benchmarking.scripts.extract_features import find_task  # noqa: E402
from benchmarking.segmentation import raw_bands  # noqa: E402
from finetuning.data import rgb_to_unit  # noqa: E402
from misc.backbone import default_device, use_full_precision_convolutions  # noqa: E402

SPLITS = ("train", "valid", "test")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="m-SA-crop-type", choices=tuple(DATASETS))
    p.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    p.add_argument("--limit", type=int, default=None, help="only this many tiles of each split, drawn at random")
    p.add_argument("--benchmark-dir", default=None, help="defaults to $GEO_BENCH_DIR/segmentation_v1.0")
    p.add_argument("--gb2-dir", type=Path, default=Path.home() / "dataset" / "geobench2",
                   help="folder with the GEO-Bench-2 downloads")
    p.add_argument("--device", default=default_device())
    p.add_argument("--points-per-batch", type=int, default=64, help="for speed and memory; the outlines hardly change")
    p.add_argument("--part-size", type=int, default=50, help="tiles per part")
    p.add_argument("--out", type=Path, default=ROOT / "features")
    return p.parse_args(argv)


def chosen_rows(n: int, limit: int | None) -> np.ndarray:
    """The tiles to do: all, or `limit` random ones, always the same."""
    return np.arange(n) if limit is None else np.sort(np.random.default_rng(0).permutation(n)[:limit])


def save(path: Path, **arrays):
    """Write next to the file first, so that a stopped run never leaves half a file under its name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(f"unfinished-{path.name}")
    np.savez_compressed(unfinished, **arrays)
    unfinished.replace(path)


def outline_tiles(dataset, rows, generator, args) -> dict[str, np.ndarray]:
    spec = DATASETS[args.task]
    segments, classes, places = [], [], []
    for row in rows:
        sample = dataset[int(row)]
        rgb = rgb_to_unit(raw_bands(sample, args.task, spec.rgb))
        segments.append(masks_to_segments(sam3_masks(generator, rgb, args.points_per_batch), rgb.shape[1:]))
        classes.append(spec.to_classes(np.asarray(sample.label.data)))
        places.append(spec.place_of(sample.sample_name))
    return {"segments": np.stack(segments), "classes": np.stack(classes), "places": np.array(places), "rows": rows}


def main(argv=None):
    args = parse_args(argv)
    use_full_precision_convolutions()
    task = find_task(args.task, "segmentation_v1.0", args.benchmark_dir, args.gb2_dir)
    tag = f"sam3-points{OUTLINE_SETTINGS['points_per_crop']}" + (f"-random{args.limit}" if args.limit else "")
    folder = args.out / "segments" / args.task / tag
    generator = None
    for split in args.splits:
        path = folder / f"{split}.npz"
        if path.is_file():
            print(f"[{args.task}] {split}: already at {path}")
            continue
        dataset = task.get_dataset(split=split)
        rows = chosen_rows(len(dataset), args.limit)
        parts = []
        for start in range(0, len(rows), args.part_size):
            part = folder / "parts" / f"{split}-{start:05d}-of-{len(rows)}-by-{args.part_size}.npz"
            parts.append(part)
            if part.is_file():
                continue
            generator = generator or load_sam3_generator(args.device)
            begin, now = time.time(), rows[start : start + args.part_size]
            save(part, **outline_tiles(dataset, now, generator, args))
            print(f"[{args.task}] {split}: {start + len(now)} of {len(rows)} tiles, "
                  f"{(time.time() - begin) / len(now):.2f} s per tile", flush=True)
        loaded = [dict(np.load(part)) for part in parts]
        whole = {name: np.concatenate([part[name] for part in loaded]) for name in loaded[0]}
        save(path, **whole)
        per_tile = whole["segments"].reshape(len(rows), -1).max(axis=1).mean()
        print(f"[{args.task}] {split}: {per_tile:.1f} segments per tile, "
              f"{(whole['segments'] > 0).mean():.0%} of the ground -> {path}")


if __name__ == "__main__":
    main()
