"""Compare feature sets on a segmentation task: a linear head on each one's frozen patch tokens.

The tokens and labels come from diagnose_segmentation.py --features. The head's settings are picked on 20% of the
train places, then it is trained on all of them, once per seed. Every later feature set is compared with every
earlier one: mIoU on all pixels, within 3 pixels of a boundary and away from it, with a 95% interval from a paired
bootstrap over places. With fewer than 10 places there is no interval.

Output: <results>/<task>.{json,md}

Example, a finetuned run against the DINOv3 it started from (names of folders in features/segmentation/<task>/):
    python benchmarking/scripts/compare_segmentation.py --task m-SA-crop-type --features \\
        dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb-size256 \\
        <run>-teacher-step<N>-rgbonly-size256 <run>-teacher-step<N>-size256
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `benchmarking` and `misc` import when run as a script

import numpy as np  # noqa: E402

from benchmarking.dataset_specs import DATASETS, IGNORE  # noqa: E402
from benchmarking.segmentation import (  # noqa: E402
    EVAL_SPLITS, bootstrap_iou, cell, fit_and_predict, iou_per_class, load_labels, mean_iou, pixel_groups, table,
    tile_confusions,
)
from misc.backbone import default_device  # noqa: E402

GROUPS = ("all pixels", "boundary", "interior")
MIN_PLACES = 10


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=tuple(DATASETS))
    p.add_argument("--features", nargs="+", required=True, help="token folders, the baseline first")
    p.add_argument("--out", type=Path, default=ROOT / "features", help="where the tokens are")
    p.add_argument("--results", type=Path, default=ROOT / "results" / "segmentation-compare")
    p.add_argument("--device", default=default_device())
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seeds", type=int, nargs="+", default=(0, 1, 2), help="order of the tiles while training the head")
    p.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args(argv)
    if len(args.features) < 2 or len(set(args.features)) < len(args.features):
        p.error("--features needs at least two different feature sets")
    return args


def score(confusions: dict) -> dict:
    """{group: (seeds, N, C, C)} -> scores in %, means over the seeds."""
    total = {g: c.sum(axis=1) for g, c in confusions.items()}
    return {
        "miou": {g: 100 * float(mean_iou(c).mean()) for g, c in total.items()},
        "miou_per_seed": (100 * mean_iou(total["all pixels"])).tolist(),
        "iou": (100 * iou_per_class(total["all pixels"]).mean(axis=0)).tolist(),
    }


def difference(a, b, places, n: int) -> dict:
    """mIoU of b minus a. Without an interval if there are too few places to resample."""
    d = {k: float(v) for k, v in bootstrap_iou(a, b, places, n)["miou"].items()}
    return d if len(np.unique(places)) >= MIN_PLACES else {**d, "low": None, "high": None}


def compare(predictions: dict, labels: dict, n_classes: int, resamples: int) -> dict:
    """Scores and differences from {feature set: {split: (seeds, N, H, W) classes}}."""
    pairs = list(combinations(predictions, 2))
    out = {"places": {}, "scores": {s: {} for s in predictions}, "differences": {f"{b} - {a}": {} for a, b in pairs}}
    for split in EVAL_SPLITS:
        masks, places = labels[split]["masks"], labels[split]["places"]
        out["places"][split] = len(np.unique(places))
        groups = {"all pixels": masks != IGNORE, **pixel_groups(masks)}
        confusions = {
            s: {g: np.stack([tile_confusions(p, masks, n_classes, groups[g]) for p in runs[split]]) for g in GROUPS}
            for s, runs in predictions.items()
        }
        for s in predictions:
            out["scores"][s][split] = score(confusions[s])
        for a, b in pairs:
            out["differences"][f"{b} - {a}"][split] = {
                g: difference(confusions[a][g], confusions[b][g], places, resamples) for g in GROUPS}
    return out


def to_markdown(result: dict, task: str) -> str:
    def both(values) -> str:
        return " / ".join(f"{v:.1f}" for v in values)

    def shown(d: dict) -> str:
        return cell(d) if d["low"] is not None else f"{d['diff']:+.1f} (too few places)"

    scores = result["scores"]
    parts = [f"# {task}: linear head on patch tokens", "Cells with two numbers: valid / test. Means over the seeds.",
             "## mIoU (%)", table(["Features", *GROUPS], [
                 [s, *(both(v[split]["miou"][g] for split in EVAL_SPLITS) for g in GROUPS)] for s, v in scores.items()])]
    for split in EVAL_SPLITS:
        parts += [f"## Differences in mIoU, {split} (points, 95% interval over {result['places'][split]} places)", table(
            ["Difference", *GROUPS],
            [[k.replace(" - ", " − "), *(shown(v[split][g]) for g in GROUPS)] for k, v in result["differences"].items()])]
    parts += ["## IoU per class (%)", table(["Class", *scores], [
        [name, *(both(v[split]["iou"][c] for split in EVAL_SPLITS) for v in scores.values())]
        for c, name in enumerate(DATASETS[task].class_names)])]
    return "\n\n".join(parts) + "\n"


def main(argv=None):
    args = parse_args(argv)
    folder = args.out / "segmentation" / args.task
    labels = load_labels(folder)
    n_classes = len(DATASETS[args.task].class_names)

    predictions, settings = {}, {}
    for tag in args.features:
        predictions[tag], settings[tag] = fit_and_predict(
            tag, lambda split: np.load(folder / tag / f"{split}.npy"), labels, n_classes, args.epochs, args.seeds,
            args.device)
    result = {"settings": settings, "seeds": list(args.seeds), "epochs": args.epochs}
    result |= compare(predictions, labels, n_classes, args.bootstrap)

    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / f"{args.task}.json").write_text(json.dumps(result, indent=2))
    (args.results / f"{args.task}.md").write_text(to_markdown(result, args.task))
    print(f"-> {args.results}/{args.task}.json, .md")


if __name__ == "__main__":
    main()
