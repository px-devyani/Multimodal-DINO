"""Does a finetuned Sentinel-2 ResNet-50 segment better when its decoder also gets an edge map?

Four variants, identical except for the edge map:
    none   zeros: the baseline
    dino   DINOv3's edge probability; for a train tile from a head that did not see its place
    sobel  the Sobel gradient of the RGB image: does it take DINOv3, or will any edge filter do?
    true   the edges of the true mask: the most that perfect edges could give, not a usable model

For each variant the learning rate is picked on 20% of the train places. Then one model per seed is trained on all train tiles
and predicts valid and test. Compared are mIoU on all pixels, within 3 px of a boundary and away from it, with 95% intervals from a
paired bootstrap over places. Findings are to be picked on valid; test only confirms them.

Needs the output of predict_edges.py. Finished runs are stored and not repeated, so a stopped run can be continued, and
variants or seeds can be added later.

Output:
    <results>/<task>[-first<limit>]-runs/    config.json, <variant>-lr.json, <variant>-seed<seed>.npz (predicted classes)
    <results>/<task>[-first<limit>].{json,md} and -maps.png

Example, first only the baseline and the best case:
    python benchmarking/scripts/segment_with_edges.py --task m-SA-crop-type --variants none true --seeds 0 \
        --edges features/edges/m-SA-crop-type/dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-size512
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `benchmarking` and `misc` import when run as a script

import numpy as np  # noqa: E402
from torch.utils.data import Subset  # noqa: E402

from benchmarking.dataset_specs import DATASETS, IGNORE  # noqa: E402
from benchmarking.edges import edge_labels, sobel_edges  # noqa: E402
from benchmarking.resnet import WEIGHTS_FILE, load_resnet50  # noqa: E402
from benchmarking.resnet_segmentation import (  # noqa: E402
    INPUT_SIZE, TRAINED_STAGES, EdgeSegmentationTiles, predict_classes, train_segmenter,
)
from benchmarking.scripts.diagnose_segmentation import class_colours  # noqa: E402
from benchmarking.scripts.extract_features import find_task  # noqa: E402
from benchmarking.segmentation import (  # noqa: E402
    EVAL_SPLITS, SPLITS, bootstrap_iou, cell, holdout_places, iou_per_class, mean_iou, pixel_groups, table, tile_confusions,
)
from misc.backbone import default_device  # noqa: E402

VARIANTS = {"none": "No edges", "dino": "DINOv3 edges", "sobel": "Sobel edges", "true": "True edges"}
COMPARISONS = (("none", "dino"), ("none", "sobel"), ("sobel", "dino"), ("none", "true"), ("dino", "true"))  # B minus A
LEARNING_RATES = (1e-4, 3e-4, 1e-3)
GROUPS = ("all pixels", "boundary", "interior")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=tuple(DATASETS))
    p.add_argument("--edges", type=Path, required=True, help="folder with DINOv3's edges, written by predict_edges.py")
    p.add_argument("--variants", nargs="+", default=tuple(VARIANTS), choices=tuple(VARIANTS))
    p.add_argument("--seeds", type=int, nargs="+", default=(0, 1, 2))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=None,
                   help="only the first tiles of each split, for a quick check; needs edges made with the same --limit")
    p.add_argument("--benchmark-dir", default=None, help="defaults to $GEO_BENCH_DIR/segmentation_v1.0")
    p.add_argument("--gb2-dir", type=Path, default=Path.home() / "dataset" / "geobench2",
                   help="folder with the GEO-Bench-2 downloads (pastis)")
    p.add_argument("--device", default=default_device())
    p.add_argument("--workers", type=int, default=4, help="processes that read the tiles")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--results", type=Path, default=ROOT / "results" / "edge_segmentation")
    return p.parse_args(argv)


# --- tiles and edge maps ----------------------------------------------------


def load_labels(folder: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(folder / split / "labels.npz") as saved:
        return saved["masks"], saved["places"]


def edge_maps(folder: Path, split: str, variant: str) -> np.ndarray | None:
    """(N, H, W) float16 values from 0 to about 1, or None for no edges."""
    if variant == "none":
        return None
    if variant == "dino":
        return np.load(folder / split / "edges.npy")
    if variant == "sobel":
        return np.stack([sobel_edges(rgb.astype(np.float32)).astype(np.float16)
                         for rgb in np.load(folder / split / "rgb.npy")])
    return edge_labels(load_labels(folder, split)[0])[0].astype(np.float16)


def load_task_tiles(args) -> dict:
    """{split: dataset}, after a check on a few tiles that the edge maps belong to them."""
    missing = [split for split in SPLITS if not (args.edges / split / "edges.npy").is_file()]
    if missing:
        raise SystemExit(f"No edges of {', '.join(missing)} in {args.edges}. Make them with predict_edges.py first")
    task, spec, datasets = find_task(args.task, "segmentation_v1.0", args.benchmark_dir, args.gb2_dir), DATASETS[args.task], {}
    for split in SPLITS:
        dataset = task.get_dataset(split=split)
        if args.limit:
            dataset = Subset(dataset, range(min(args.limit, len(dataset))))
        masks, _ = load_labels(args.edges, split)
        some = np.unique(np.linspace(0, len(dataset) - 1, 5).round().astype(int))
        if len(masks) != len(dataset) or not all(
            np.array_equal(spec.to_classes(np.asarray(dataset[i].label.data)), masks[i]) for i in some
        ):
            raise ValueError(f"The tiles of {split} are not those of {args.edges}")
        datasets[split] = dataset
    return datasets


# --- training ---------------------------------------------------------------


def choose_lr(backbone, datasets: dict, folder: Path, variant: str, args) -> tuple[float, dict]:
    """The learning rate with the highest mIoU on 20% of the train places, and the score of each."""
    masks, places = load_labels(folder, "train")
    holdout, edges = holdout_places(places, seed=0), edge_maps(folder, "train", variant)
    n_classes = len(DATASETS[args.task].class_names)
    fit_tiles = Subset(EdgeSegmentationTiles(datasets["train"], args.task, edges, augment=True), np.flatnonzero(~holdout))
    holdout_tiles = Subset(EdgeSegmentationTiles(datasets["train"], args.task, edges), np.flatnonzero(holdout))
    options = {"device": args.device, "batch": args.batch_size, "workers": args.workers}
    scores = {}
    for lr in LEARNING_RATES:
        model = train_segmenter(backbone, fit_tiles, n_classes, lr, args.epochs, seed=0, **options)
        confusion = tile_confusions(predict_classes(model, holdout_tiles, **options), masks[holdout], n_classes).sum(axis=0)
        scores[lr] = 100 * float(mean_iou(confusion))
        print(f"[{args.task}] {variant}: learning rate {lr}, holdout mIoU {scores[lr]:.1f}", flush=True)
    return max(scores, key=scores.get), {str(lr): score for lr, score in scores.items()}


def check_config(runs: Path, args):
    """Stored runs can only be continued with the settings they were made with."""
    config = {"edges": args.edges.name, "epochs": args.epochs, "batch_size": args.batch_size, "input_size": INPUT_SIZE,
              "trained_stages": TRAINED_STAGES, "learning_rates": list(LEARNING_RATES)}
    path = runs / "config.json"
    if path.is_file():
        stored = json.loads(path.read_text())
        if other := [f"{k} {stored.get(k)}, not {v}" for k, v in config.items() if stored.get(k) != v]:
            raise SystemExit(f"The runs in {runs} were made with {'; '.join(other)}. Use another --results folder")
    runs.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2))


def run_missing(runs: Path, args):
    """Train every variant and seed that is not stored yet."""
    todo = [v for v in args.variants if not all((runs / f"{v}-seed{seed}.npz").is_file() for seed in args.seeds)]
    datasets = load_task_tiles(args)
    if not todo:
        return
    backbone = load_resnet50(ROOT / "weights" / WEIGHTS_FILE)
    options = {"device": args.device, "batch": args.batch_size, "workers": args.workers}
    for variant in todo:
        lr_file = runs / f"{variant}-lr.json"
        if not lr_file.is_file():
            lr, scores = choose_lr(backbone, datasets, args.edges, variant, args)
            lr_file.write_text(json.dumps({"lr": lr, "holdout_miou": scores}))
        lr = json.loads(lr_file.read_text())["lr"]
        tiles = {split: EdgeSegmentationTiles(
            datasets[split], args.task, edge_maps(args.edges, split, variant), augment=split == "train") for split in SPLITS}
        for seed in args.seeds:
            path = runs / f"{variant}-seed{seed}.npz"
            if path.is_file():
                continue
            start = time.time()
            model = train_segmenter(
                backbone, tiles["train"], len(DATASETS[args.task].class_names), lr, args.epochs, seed, **options)
            predictions = {split: predict_classes(model, tiles[split], **options) for split in EVAL_SPLITS}
            unfinished = runs / f"unfinished-{path.name}"
            np.savez_compressed(unfinished, **predictions)
            unfinished.rename(path)
            print(f"[{args.task}] {variant}, seed {seed}: {(time.time() - start) / 60:.1f} min", flush=True)


# --- comparison -------------------------------------------------------------


def load_predictions(runs: Path, args) -> dict:
    """{variant: {split: (seeds, N, H, W)}}"""
    out = {}
    for variant in (v for v in VARIANTS if v in args.variants):
        saved = [np.load(runs / f"{variant}-seed{seed}.npz") for seed in args.seeds]
        out[variant] = {split: np.stack([s[split] for s in saved]) for split in EVAL_SPLITS}
    return out


def compare(predictions: dict, folder: Path, args) -> dict:
    n_classes = len(DATASETS[args.task].class_names)
    pairs = [(a, b) for a, b in COMPARISONS if a in predictions and b in predictions]
    out = {"scores": {v: {} for v in predictions}, "differences": {f"{b} - {a}": {} for a, b in pairs},
           "class_differences": {f"{b} - {a}": {} for a, b in pairs}}
    for split in EVAL_SPLITS:
        masks, places = load_labels(folder, split)
        parts = pixel_groups(masks)
        chosen = {"all pixels": None, "boundary": parts["boundary"], "interior": parts["interior"]}
        confusions = {(v, g): np.stack([tile_confusions(p, masks, n_classes, chosen[g]) for p in by_split[split]])
                      for v, by_split in predictions.items() for g in GROUPS}  # (seeds, N, C, C)
        for v in predictions:
            total = {g: confusions[v, g].sum(axis=1) for g in GROUPS}
            out["scores"][v][split] = {
                "miou": {g: 100 * float(mean_iou(c).mean()) for g, c in total.items()},
                "miou_per_seed": (100 * mean_iou(total["all pixels"])).tolist(),
                "iou": (100 * iou_per_class(total["all pixels"]).mean(axis=0)).tolist(),
            }
        for a, b in pairs:
            results = {g: bootstrap_iou(confusions[a, g], confusions[b, g], places, args.bootstrap) for g in GROUPS}
            out["differences"][f"{b} - {a}"][split] = {
                g: {k: float(v) for k, v in result["miou"].items()} for g, result in results.items()}
            out["class_differences"][f"{b} - {a}"][split] = {
                k: v.tolist() for k, v in results["all pixels"]["iou"].items()}
    return out


def report(result: dict, args) -> str:
    def both(value):
        return " / ".join(f"{value(split):.1f}" for split in EVAL_SPLITS)

    scores, names = result["scores"], DATASETS[args.task].class_names
    lines = [f"# ResNet-50 with edges: {args.task}\n\nSeeds: {', '.join(map(str, args.seeds))}. Valid / test, %.\n\n## mIoU\n"]
    lines.append(table(["Edges", *GROUPS, "learning rate"], [
        [VARIANTS[v], *(both(lambda split: scores[v][split]["miou"][g]) for g in GROUPS), str(result["settings"][v]["lr"])]
        for v in scores]))
    lines.append("\n## Differences in mIoU points, 95% interval over places\n")
    lines.append(table(["Difference", "split", *GROUPS], [
        [name, split, *(cell(by_split[split][g]) for g in GROUPS)]
        for name, by_split in result["differences"].items() for split in EVAL_SPLITS]))
    lines.append("\n## IoU per class\n")
    lines.append(table(["Class", *(VARIANTS[v] for v in scores)], [
        [name, *(both(lambda split: scores[v][split]["iou"][c]) for v in scores)] for c, name in enumerate(names)]))
    return "\n".join(lines) + "\n"


def draw_maps(path: Path, predictions: dict, args, n: int = 6):
    """n valid tiles that are at least half labelled, evenly spaced over the split; predictions of the first seed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    masks, _ = load_labels(args.edges, "valid")
    candidates = np.flatnonzero((masks != IGNORE).mean(axis=(1, 2)) >= 0.5)
    tiles = candidates[np.unique(np.linspace(0, len(candidates) - 1, n).round().astype(int))]
    rgb = np.load(args.edges / "valid" / "rgb.npy")[tiles].astype(np.float32).transpose(0, 2, 3, 1)
    dino = np.load(args.edges / "valid" / "edges.npy")[tiles].astype(np.float32)
    names = DATASETS[args.task].class_names
    colours = class_colours(len(names))
    unlabelled = masks[tiles] == IGNORE  # white in every class map: not scored
    classes = {"Truth": masks[tiles]} | {VARIANTS[v]: p["valid"][0][tiles] for v, p in predictions.items()}
    figure, axes = plt.subplots(
        len(tiles), 2 + len(classes), figsize=(3 * (2 + len(classes)), 3 * len(tiles) + 1), squeeze=False)
    for row, i in zip(axes, range(len(tiles))):
        row[0].imshow(rgb[i])
        row[1].imshow(dino[i], cmap="gray", vmin=0, vmax=1)
        for axis, image in zip(row[2:], classes.values()):
            axis.imshow(np.ma.masked_where(unlabelled[i], image[i]), cmap=colours, vmin=-0.5, vmax=len(names) - 0.5,
                        interpolation="nearest")
    for axis, title in zip(axes[0], ("RGB", "DINOv3's edges", *classes)):
        axis.set_title(title)
    for axis in axes.flat:
        axis.axis("off")
    figure.legend(handles=[Patch(color=colours(c), label=name) for c, name in enumerate(names)], loc="lower center", ncols=5)
    figure.tight_layout(rect=(0, 1 / (3 * len(tiles) + 1), 1, 1))
    figure.savefig(path, dpi=80)
    plt.close(figure)


def main(argv=None):
    args = parse_args(argv)
    name = args.task + (f"-first{args.limit}" if args.limit else "")
    runs = args.results / f"{name}-runs"
    check_config(runs, args)
    run_missing(runs, args)

    predictions = load_predictions(runs, args)
    settings = {v: json.loads((runs / f"{v}-lr.json").read_text()) for v in predictions}
    result = {"config": json.loads((runs / "config.json").read_text()), "seeds": list(args.seeds), "settings": settings,
              **compare(predictions, args.edges, args)}
    (args.results / f"{name}.json").write_text(json.dumps(result, indent=2))
    text = report(result, args)
    (args.results / f"{name}.md").write_text(text)
    draw_maps(args.results / f"{name}-maps.png", predictions, args)
    print(text)


if __name__ == "__main__":
    main()
