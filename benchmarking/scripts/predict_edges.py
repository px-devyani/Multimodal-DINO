"""How well a small head on a frozen model finds the edges between classes, and the edge maps it gives.

The model is DINOv3 on RGB (--weights) or the Sentinel-2 ResNet-50 on all bands of the task (--resnet50).

1. Stores the model's tokens of every tile, unless they are there already.
2. Trains the head. Valid and test edges come from a head trained on all train tiles; the edges of a train tile come from
   a head that did not see its place, so that another model can be trained on them.
3. Scores valid and test, next to the Sobel gradient of the RGB image: average precision (AP) per pixel and on cells of
   4 x 4 px, and F1 within 1 and 2 px. Once for all edges and once only for edges between two labelled classes.

The learning rate and the thresholds are picked on 20% of the train places.

--compare then puts both models and Sobel in one table, with the F1 difference and its 95% interval (paired bootstrap over
places), and draws their maps side by side. It needs the edges of both models, and trains nothing.

Output, with <tag> = <model>-<weights>[-<norm>norm]-size512[-first<limit>], or resnet50_ssl4eo_dino-allbands-size512...:
    <out>/edges/<task>/<tag>/<split>/tokens.npy   (N, 32, 32, D) float16: about 20 GB for pastis, 40 GB for m-SA-crop-type
    <out>/edges/<task>/<tag>/<split>/edges.npy    (N, H, W) float16, probability of an edge
    <out>/edges/<task>/<tag>/<split>/{rgb.npy,labels.npz}
    <results>/<task>[-resnet50 or -dino-vs-resnet50].{json,md} and -maps.png

Example:
    python benchmarking/scripts/predict_edges.py --task m-SA-crop-type \
        --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
    python benchmarking/scripts/predict_edges.py --task m-SA-crop-type --resnet50
    python benchmarking/scripts/predict_edges.py --task m-SA-crop-type \
        --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth --compare
"""

import argparse
import functools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `benchmarking` and `misc` import when run as a script

import numpy as np  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from benchmarking.data import RGB_NORMS  # noqa: E402
from benchmarking.dataset_specs import DATASETS, IGNORE  # noqa: E402
from benchmarking.edge_head import (  # noqa: E402
    INPUT_SIZE, EdgeTiles, block_tokens, choose_lr, cross_fitted_edges, predict_edges, resnet_tokens,
)
from benchmarking.edges import (  # noqa: E402
    THRESHOLDS, average_precision, best_threshold, class_edge_labels, edge_labels, f1_scores, match_counts, sobel_edges,
    thin, to_cells,
)
from benchmarking.resnet import WEIGHTS_FILE as RESNET_WEIGHTS_FILE, load_resnet50  # noqa: E402
from benchmarking.scripts.extract_features import find_task  # noqa: E402
from benchmarking.segmentation import EVAL_SPLITS, SPLITS, cell, holdout_places, table  # noqa: E402
from misc.backbone import default_device, load_backbone, use_full_precision_convolutions  # noqa: E402

EDGE_KINDS = {"all": edge_labels, "between classes": class_edge_labels}
NAMES = {"dino": "DINOv3", "resnet50": "ResNet-50", "sobel": "Sobel"}
# Sobel gives the height of a step in brightness, which is small for most edges.
SOBEL_THRESHOLDS = tuple(np.arange(0.025, 0.5, 0.025).round(3))
TOLERANCES = (1, 2)
SCORE_NAMES = {"ap": "AP", "cell_ap": "AP, 4 x 4 px", "f1_1px": "F1 within 1 px", "f1_2px": "F1 within 2 px"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=tuple(DATASETS))
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", help="DINOv3 weights")
    source.add_argument("--resnet50", action="store_true",
                        help="the SSL4EO-S12 DINO ResNet-50 on all bands of the task, instead of DINOv3")
    p.add_argument("--compare", action="store_true",
                   help="compare the stored edges of the DINOv3 of --weights with those of --resnet50")
    p.add_argument("--model", default="dinov3_vitl16")
    p.add_argument("--norm", default="sat", choices=tuple(RGB_NORMS),
                   help="RGB normalisation; imagenet for the web (LVD-1689M) weights")
    p.add_argument("--benchmark-dir", default=None, help="defaults to $GEO_BENCH_DIR/segmentation_v1.0")
    p.add_argument("--gb2-dir", type=Path, default=Path.home() / "dataset" / "geobench2",
                   help="folder with the GEO-Bench-2 downloads (pastis)")
    p.add_argument("--device", default=default_device())
    p.add_argument("--batch-size", type=int, default=16, help="tiles per batch for the frozen model")
    p.add_argument("--workers", type=int, default=4, help="processes that read the tiles")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="only the first tiles of each split, for a quick check")
    p.add_argument("--out", type=Path, default=ROOT / "features")
    p.add_argument("--results", type=Path, default=ROOT / "results" / "edges")
    args = p.parse_args(argv)
    if args.resnet50 and (args.compare or args.norm != "sat"):
        p.error("--compare and --norm go with --weights")
    return args


def tag(args, resnet50: bool) -> str:
    """Name of the folder with a model's tokens and edges."""
    norm = f"-{args.norm}norm" if args.norm != "sat" else ""
    name = "resnet50_ssl4eo_dino-allbands" if resnet50 else f"{args.model}-{Path(args.weights).stem}{norm}"
    return f"{name}-size{INPUT_SIZE}" + (f"-first{args.limit}" if args.limit else "")


def extract_split(tokens_of, dataset, folder: Path, args):
    """Write tokens, RGB, masks and places of one split. The tokens are written tile by tile: they may not fit in memory."""
    folder.mkdir(parents=True, exist_ok=True)
    unfinished = folder / "tokens-unfinished.npy"
    tokens, rgbs, masks, places, done = None, [], [], [], 0
    for images, rgb, mask, place in DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers):
        x = tokens_of(images.to(args.device)).float().cpu().numpy()
        if tokens is None:
            tokens = np.lib.format.open_memmap(unfinished, "w+", dtype=np.float16, shape=(len(dataset), *x.shape[1:]))
        tokens[done : done + len(x)] = x
        done += len(x)
        rgbs.append(rgb.numpy().astype(np.float16))
        masks.append(mask.numpy())
        places.extend(place)
    tokens.flush()
    np.save(folder / "rgb.npy", np.concatenate(rgbs))
    np.savez_compressed(folder / "labels.npz", masks=np.concatenate(masks), places=np.array(places))
    unfinished.rename(folder / "tokens.npy")  # last, so that this file means the split is complete


def extract_missing(folder: Path, args):
    missing = [split for split in SPLITS if not (folder / split / "tokens.npy").is_file()]
    if not missing:
        return
    task = find_task(args.task, "segmentation_v1.0", args.benchmark_dir, args.gb2_dir)
    use_full_precision_convolutions()
    if args.resnet50:
        model = load_resnet50(ROOT / "weights" / RESNET_WEIGHTS_FILE, args.device)
        tokens_of = functools.partial(resnet_tokens, model)
    else:
        model = load_backbone(args.model, weights=args.weights, device=args.device)
        tokens_of = functools.partial(block_tokens, model)
    for split in missing:
        dataset = EdgeTiles(task.get_dataset(split=split), args.task, norm=args.norm, model="resnet50" if args.resnet50 else "dinov3")
        if args.limit:
            dataset = Subset(dataset, range(min(args.limit, len(dataset))))
        start = time.time()
        extract_split(tokens_of, dataset, folder / split, args)
        print(f"[{args.task}] {split}: {len(dataset)} tiles in {time.time() - start:.0f} s", flush=True)


def load_labels(folder: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(folder / split / "labels.npz") as saved:
        return saved["masks"], saved["places"]


def train_and_predict(folder: Path, args) -> dict:
    """Write edges.npy of every split; returns the chosen settings."""
    masks, places = load_labels(folder, "train")
    edge, scored = edge_labels(masks)
    tokens = {split: np.load(folder / split / "tokens.npy", mmap_mode="r") for split in SPLITS}
    options = {"epochs": args.epochs, "seed": args.seed, "device": args.device}
    start = time.time()
    lr, holdout_ap = choose_lr(tokens["train"], edge, scored, places, **options)
    train_edges, head = cross_fitted_edges(tokens["train"], edge, scored, places, lr=lr, **options)
    np.save(folder / "train" / "edges.npy", train_edges)
    for split in EVAL_SPLITS:
        np.save(folder / split / "edges.npy", predict_edges(head, tokens[split], args.device))
    print(f"[{args.task}] heads trained in {time.time() - start:.0f} s, learning rate {lr}", flush=True)
    return {"lr": lr, "holdout_ap": {str(k): 100 * v for k, v in holdout_ap.items()}, "epochs": args.epochs, "seed": args.seed}


def edge_scores(folder: Path, split: str, method: str, chosen=slice(None)) -> np.ndarray:
    """(N, H, W) float32 score per pixel of the chosen tiles."""
    if method != "sobel":
        return np.load(folder / split / "edges.npy")[chosen].astype(np.float32)
    return np.stack([sobel_edges(rgb.astype(np.float32)) for rgb in np.load(folder / split / "rgb.npy")[chosen]])


def check_same_tiles(a: Path, b: Path):
    for split in SPLITS:
        if not all(np.array_equal(x, y) for x, y in zip(load_labels(a, split), load_labels(b, split))):
            raise ValueError(f"The tiles of {split} differ between {a.name} and {b.name}")


def bootstrap_f1(counts_a: np.ndarray, counts_b: np.ndarray, places: np.ndarray, n: int = 1000, seed: int = 0) -> dict:
    """F1 of B minus A in points with a 95% interval from n resamples of the places. counts: match_counts' (N, 4)."""
    names, index = np.unique(places, return_inverse=True)
    weights = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=n)

    def f1(weight):
        a, b = (f1_scores((weight[index, None] * counts).sum(axis=0))["f1"] for counts in (counts_a, counts_b))
        return 100 * (b - a)

    low, high = np.percentile([f1(weight) for weight in weights], [2.5, 97.5])
    return {"diff": f1(np.ones(len(names))), "low": float(low), "high": float(high)}


def score_all(folders: dict[str, Path]) -> dict:
    """Shares of edge pixels and scores of every method, in %, and the thresholds. folders: method -> its folder. With both
    models also the difference in F1, ResNet-50 minus DINOv3."""
    folder = next(iter(folders.values()))  # the tiles and their labels are the same in all
    out = {"scores": {kind: {split: {} for split in EVAL_SPLITS} for kind in EDGE_KINDS},
           "edge_share": {kind: {} for kind in EDGE_KINDS}, "thresholds": {kind: {} for kind in EDGE_KINDS}}
    masks, places = load_labels(folder, "train")
    holdout = holdout_places(places, seed=0)
    labels = {kind: label(masks[holdout]) for kind, label in EDGE_KINDS.items()}
    for method, source in folders.items():
        thresholds = SOBEL_THRESHOLDS if method == "sobel" else THRESHOLDS
        thinned = thin(edge_scores(source, "train", method, holdout))
        for kind, (edge, scored) in labels.items():
            out["thresholds"][kind][method] = {
                f"{t}px": best_threshold(thinned, edge, scored, t, thresholds) for t in TOLERANCES}

    for split in EVAL_SPLITS:
        masks, places = load_labels(folder, split)
        maps = {method: edge_scores(source, split, method) for method, source in folders.items()}
        thinned = {method: thin(score) for method, score in maps.items()}
        for kind, label in EDGE_KINDS.items():
            edge, scored = label(masks)
            tile_counts = {}
            for method, score in maps.items():
                cells, cell_edge, cell_scored = to_cells(score, edge, scored)
                result = {"ap": 100 * average_precision(score, edge, scored),
                          "cell_ap": 100 * average_precision(cells, cell_edge, cell_scored)}
                for t in TOLERANCES:
                    found = thinned[method] > out["thresholds"][kind][method][f"{t}px"]
                    counts = match_counts(found, edge, scored, t)
                    tile_counts[method, t] = counts
                    result[f"f1_{t}px"] = {k: 100 * v for k, v in f1_scores(counts.sum(axis=0)).items()}
                out["scores"][kind][split][method] = result
            if {"dino", "resnet50"} <= set(folders):
                for t in TOLERANCES:
                    out.setdefault(f"f1_{t}px_difference", {}).setdefault(kind, {})[split] = bootstrap_f1(
                        tile_counts["dino", t], tile_counts["resnet50", t], places)
            out["edge_share"][kind][split] = {"pixels": 100 * float(edge[scored].mean()),
                                              "cells": 100 * float(cell_edge[cell_scored].mean())}
    return out


def report(result: dict, task: str) -> str:
    lines = [f"# Edges between classes: {task}\n\nValid / test, %.\n"]
    for kind, by_split in result["scores"].items():
        share = result["edge_share"][kind]
        lines.append(f"## Edges: {kind}\n")
        lines.append("Guessing gives an AP of {} per pixel and {} on cells.\n".format(
            *(" / ".join(f"{share[split][unit]:.1f}" for split in EVAL_SPLITS) for unit in ("pixels", "cells"))))
        rows = []
        for method in by_split["valid"]:
            values = [[by_split[split][method][score] for split in EVAL_SPLITS] for score in SCORE_NAMES]
            rows.append([NAMES[method], *(" / ".join(f"{v['f1'] if isinstance(v, dict) else v:.1f}" for v in pair) for pair in values)])
        lines.append(table(["Method", *SCORE_NAMES.values()], rows) + "\n")
        if "f1_2px_difference" in result:
            rows = [[f"within {t} px", *(cell(result[f"f1_{t}px_difference"][kind][split]) for split in EVAL_SPLITS)]
                    for t in TOLERANCES]
            lines.append(table(["F1, ResNet-50 minus DINOv3", *EVAL_SPLITS], rows) + "\n")
    return "\n".join(lines)


def draw_maps(path: Path, folders: dict[str, Path], thresholds: dict, n: int = 6):
    """n valid tiles that are at least half labelled, evenly spaced over the split."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = next(iter(folders.values()))
    masks, _ = load_labels(folder, "valid")
    candidates = np.flatnonzero((masks != IGNORE).mean(axis=(1, 2)) >= 0.5)
    tiles = candidates[np.unique(np.linspace(0, len(candidates) - 1, n).round().astype(int))]
    edge, _ = edge_labels(masks[tiles])
    columns = {
        "RGB": np.load(folder / "valid" / "rgb.npy")[tiles].astype(np.float32).transpose(0, 2, 3, 1), "True edges": edge,
    }
    for method, source in folders.items():
        score = edge_scores(source, "valid", method, tiles)
        if method == "sobel":
            columns["Sobel"] = score
        else:
            columns[f"{NAMES[method]}, probability"] = score
            columns[f"{NAMES[method]}, thinned"] = thin(score) > thresholds[method]["2px"]
    figure, axes = plt.subplots(len(tiles), len(columns), figsize=(3 * len(columns), 3 * len(tiles)), squeeze=False)
    for column, (title, images) in zip(axes.T, columns.items()):
        column[0].set_title(title)
        for axis, image in zip(column, images):
            axis.imshow(image, cmap="gray", vmin=0, vmax=0.5 if title == "Sobel" else 1, interpolation="nearest")
            axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=80)
    plt.close(figure)


def main(argv=None):
    args = parse_args(argv)
    root = args.out / "edges" / args.task
    if args.compare:
        folders = {"dino": root / tag(args, resnet50=False), "resnet50": root / tag(args, resnet50=True)}
        if missing := [str(f) for f in folders.values() if not all((f / s / "edges.npy").is_file() for s in SPLITS)]:
            raise SystemExit(f"No edges yet in {', '.join(missing)}. Run this script without --compare first")
        check_same_tiles(*folders.values())
        result = {"features": {method: folder.name for method, folder in folders.items()}}
        kind = "-dino-vs-resnet50"
    else:
        method = "resnet50" if args.resnet50 else "dino"
        folders = {method: root / tag(args, args.resnet50)}
        extract_missing(folders[method], args)
        result = {"features": folders[method].name, "settings": train_and_predict(folders[method], args)}
        kind = "-resnet50" if args.resnet50 else ""
    folders["sobel"] = next(iter(folders.values()))  # made from the RGB that every folder holds

    start = time.time()
    result |= score_all(folders)
    print(f"[{args.task}] scored in {time.time() - start:.0f} s", flush=True)

    args.results.mkdir(parents=True, exist_ok=True)
    norm = f"-{args.norm}norm" if args.norm != "sat" else ""
    name = f"{args.task}{kind}{norm}" + (f"-first{args.limit}" if args.limit else "")
    (args.results / f"{name}.json").write_text(json.dumps(result, indent=2))
    text = report(result, args.task)
    (args.results / f"{name}.md").write_text(text)
    draw_maps(args.results / f"{name}-maps.png", folders, result["thresholds"]["all"])
    print(text)


if __name__ == "__main__":
    main()
