"""Which small model names the crop of a SAM 3 segment best, from the Sentinel-2 bands inside it?

A: mean and spread of each band (and the mean alone, as a reference). B: CNN on the masked crop. C: transformer over 256
random pixels, with 1 or 2 layers. All get the same segments, scaling, loss and optimiser. Learning rate and epochs are
picked per model on a fifth of the train places; then each seed trains on all train places. Valid and test are only scored.

Needs the segments of all three splits, from predict_sam3_segments.py.

Output:
    <results>/<task>.json, <task>.md: scores, differences with 95% intervals over places, chosen settings
    <results>/<task>-maps.png:        named segments of some test tiles

Example:
    python benchmarking/scripts/name_segments.py --task m-SA-crop-type
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `benchmarking` and `misc` import when run as a script

import numpy as np  # noqa: E402

from benchmarking.dataset_specs import DATASETS, IGNORE  # noqa: E402
from benchmarking.scripts.diagnose_segmentation import class_colours  # noqa: E402
from benchmarking.scripts.extract_features import find_task  # noqa: E402
from benchmarking.segment_data import band_scaling, fit_for_training, load_segment_inputs, scale  # noqa: E402
from benchmarking.segment_models import KINDS, build_model, predict, train  # noqa: E402
from benchmarking.segmentation import (  # noqa: E402
    _interval, _per_place, _place_weights, cell, holdout_places, raw_bands, table as markdown_table, tile_confusions,
)
from finetuning.data import rgb_to_unit  # noqa: E402
from misc.backbone import default_device, use_full_precision_convolutions  # noqa: E402

LABELS = {"mean": "A, mean only", "stats": "A, mean + spread", "cnn": "B, masked CNN",
          "transformer1": "C, 1 layer", "transformer2": "C, 2 layers"}
PAIRS = (("mean", "stats"), ("stats", "cnn"), ("stats", "transformer1"), ("stats", "transformer2"),
         ("cnn", "transformer2"), ("transformer1", "transformer2"))
SIZES = {"under 256 px": (0, 256), "256 to 1,023 px": (256, 1024), "1,024 px or more": (1024, np.inf)}
EVAL_SPLITS = ("valid", "test")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="m-SA-crop-type", choices=tuple(DATASETS))
    p.add_argument("--models", nargs="+", default=KINDS, choices=KINDS)
    p.add_argument("--lrs", nargs="+", type=float, default=[3e-4, 1e-3, 3e-3])
    p.add_argument("--epochs", nargs="+", type=int, default=[10, 30])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--limit", type=int, default=None, help="only this many random tiles of each split, for a trial")
    p.add_argument("--map-tiles", nargs="+", type=int, default=[185, 419, 743, 603], help="test tiles to draw")
    p.add_argument("--benchmark-dir", default=None, help="defaults to $GEO_BENCH_DIR/segmentation_v1.0")
    p.add_argument("--gb2-dir", type=Path, default=Path.home() / "dataset" / "geobench2",
                   help="folder with the GEO-Bench-2 downloads")
    p.add_argument("--segments", default="sam3-points16", help="folder name of the segments under <out>/segments/<task>")
    p.add_argument("--device", default=default_device())
    p.add_argument("--out", type=Path, default=ROOT / "features")
    p.add_argument("--results", type=Path, default=ROOT / "results" / "segments")
    return p.parse_args(argv)


# --- scores -----------------------------------------------------------------


def named_map(saved, table, names, n_classes: int) -> np.ndarray:
    """(N, H, W) uint8: the name of the segment each pixel is in, or n_classes where there is none."""
    segments = saved["segments"]
    lookup = np.full((len(segments), int(segments.max()) + 1), n_classes, dtype=np.uint8)
    lookup[table["tile"], table["number"]] = names
    return lookup[np.arange(len(segments))[:, None, None], segments]


def confusions(saved, table, names, n_classes: int) -> dict[str, np.ndarray]:
    """Per tile, rows the true crop and columns the name: counts of segments for macro_f1, of labelled pixels for miou.

    The pixels have one more column, for ground without a name.
    """
    n = len(saved["segments"])
    cells = (table["tile"] * n_classes + table["crop"]) * n_classes + names
    segments = np.bincount(cells, minlength=n * n_classes**2).reshape(n, n_classes, n_classes)
    pixels = tile_confusions(named_map(saved, table, names, n_classes), saved["classes"], n_classes + 1)
    return {"macro_f1": segments, "miou": pixels[:, :n_classes]}


def per_crop(confusion, metric: str) -> np.ndarray:
    """(..., C, C or C + 1) -> (..., C) F1 or IoU in points. NaN for a crop that is neither there nor named."""
    hits = np.diagonal(confusion, axis1=-2, axis2=-1).astype(np.float64)
    both = confusion.sum(axis=-1) + confusion.sum(axis=-2)[..., : hits.shape[-1]]
    top, bottom = (2 * hits, both) if metric == "macro_f1" else (hits, both - hits)
    return 100 * np.divide(top, bottom, out=np.full_like(hits, np.nan), where=bottom > 0)


def score(saved, table, names, n_classes: int) -> dict:
    counts = {metric: c.sum(axis=0) for metric, c in confusions(saved, table, names, n_classes).items()}
    f1 = per_crop(counts["macro_f1"], "macro_f1")
    return {"macro_f1": float(np.nanmean(f1)), "right": 100 * float((names == table["crop"]).mean()),
            "miou": float(np.nanmean(per_crop(counts["miou"], "miou"))), "f1": f1.tolist()}


def score_by_size(table, names, n_classes: int) -> dict[str, float]:
    """Macro F1 of the segments of each size."""
    out = {}
    for size, (low, high) in SIZES.items():
        chosen = (table["area"] >= low) & (table["area"] < high)
        cells = table["crop"][chosen] * n_classes + names[chosen]
        confusion = np.bincount(cells, minlength=n_classes**2).reshape(n_classes, n_classes)
        out[size] = float(np.nanmean(per_crop(confusion, "macro_f1"))) if chosen.any() else float("nan")
    return out


def difference(saved, table, names_a, names_b, n_classes: int, n: int = 1000) -> dict:
    """Macro F1 and mIoU of B minus A, averaged over the seeds, with a 95% interval from n resamples of the places."""
    index, weights = _place_weights(saved["places"], n, seed=0)

    def resampled(names, metric):
        counts = _per_place(confusions(saved, table, names, n_classes)[metric], index, weights.shape[1])
        return np.nanmean(per_crop(np.tensordot(weights, counts, axes=1), metric), axis=1)

    out = {}
    for metric in ("macro_f1", "miou"):
        a, b = (np.mean([resampled(names, metric) for names in seeds], axis=0) for seeds in (names_a, names_b))
        out[metric] = {name: float(value) for name, value in _interval(b - a).items()}
    return out


# --- training ---------------------------------------------------------------


def names_of(model, kind: str, inputs, rows, device: str) -> np.ndarray:
    return predict(model, kind, inputs, rows, device=device).argmax(axis=1)


def pick_settings(kind: str, inputs, n_classes: int, lrs, epochs, device: str) -> tuple[dict, dict]:
    """(best settings, macro F1 of all settings) on a fifth of the train places, which are not trained on."""
    holdout = holdout_places(inputs.table["place"], seed=0)
    fit_rows, holdout_rows = np.flatnonzero(~holdout & fit_for_training(inputs.table)), np.flatnonzero(holdout)
    crop, tried, scores = inputs.table["crop"][holdout_rows], [], {}
    for lr in lrs:
        for n in epochs:
            model = train(kind, inputs, fit_rows, n_classes, lr=lr, epochs=n, seed=0, device=device)
            cells = crop * n_classes + names_of(model, kind, inputs, holdout_rows, device)
            confusion = np.bincount(cells, minlength=n_classes**2).reshape(n_classes, n_classes)
            tried.append({"lr": lr, "epochs": n})
            scores[f"lr {lr:g}, {n} epochs"] = float(np.nanmean(per_crop(confusion, "macro_f1")))
    return tried[int(np.argmax(list(scores.values())))], scores


def at_the_edge(settings: dict, lrs, epochs) -> bool:
    """True if a better setting may lie outside the ones tried."""
    return settings["lr"] in (min(lrs), max(lrs)) or settings["epochs"] == max(epochs)


def compare(inputs: dict, saved: dict, n_classes: int, args) -> tuple[dict, dict]:
    """Returns (everything for the JSON, {kind: {split: names per seed}})."""
    tables = {split: x.table for split, x in inputs.items()}
    fit = fit_for_training(tables["train"])
    half = fit & holdout_places(tables["train"]["place"], seed=1, share=0.5)
    common = np.bincount(tables["train"]["crop"][fit]).argmax()
    fixed = {"most common crop": lambda t: np.full(len(t["crop"]), common), "best possible": lambda t: t["crop"]}
    result = {
        "segments": {split: {"all": len(t["crop"]), "for training": int(fit_for_training(t).sum())}
                     for split, t in tables.items()},
        "references": {name: {split: score(saved[split], tables[split], names(tables[split]), n_classes)
                              for split in EVAL_SPLITS} for name, names in fixed.items()},
        "models": {}, "differences": {split: {} for split in EVAL_SPLITS},
    }
    named = {}
    for kind in args.models:
        start = time.time()
        settings, holdout = pick_settings(kind, inputs["train"], n_classes, args.lrs, args.epochs, args.device)

        def run(rows):
            """Names per split, one array per seed, of models trained on these segments."""
            models = [train(kind, inputs["train"], np.flatnonzero(rows), n_classes, **settings, seed=seed,
                            device=args.device) for seed in range(args.seeds)]
            return {split: [names_of(m, kind, inputs[split], np.arange(len(tables[split]["crop"])), args.device)
                            for m in models] for split in EVAL_SPLITS}

        named[kind], half_named = run(fit), run(half)
        scores, by_size = {}, {}
        for split in EVAL_SPLITS:
            seeds = [score(saved[split], tables[split], names, n_classes) for names in named[kind][split]]
            scores[split] = {name: [s[name] for s in seeds] for name in seeds[0]}
            sizes = [score_by_size(tables[split], names, n_classes) for names in named[kind][split]]
            by_size[split] = {size: float(np.mean([s[size] for s in sizes])) for size in SIZES}
        result["models"][kind] = {
            "weights": sum(p.numel() for p in build_model(kind, inputs["train"].pixels.shape[1], n_classes).parameters()),
            "settings": settings, "at_the_edge": at_the_edge(settings, args.lrs, args.epochs), "holdout": holdout,
            "scores": scores, "by_size": by_size,
            "half": {split: [score(saved[split], tables[split], names, n_classes)["macro_f1"]
                             for names in half_named[split]] for split in EVAL_SPLITS},
            "minutes": (time.time() - start) / 60,
        }
        print(f"{LABELS[kind]}: {settings}, valid macro F1 {np.mean(scores['valid']['macro_f1']):.1f}, "
              f"{result['models'][kind]['minutes']:.1f} min", flush=True)
    for split in EVAL_SPLITS:
        for a, b in PAIRS:
            if a in named and b in named:
                result["differences"][split][f"{LABELS[b]} minus {LABELS[a]}"] = difference(
                    saved[split], tables[split], named[a][split], named[b][split], n_classes)
    return result, named


# --- output -----------------------------------------------------------------


def to_markdown(result: dict, class_names) -> str:
    def cells(values):
        return f"{np.mean(values):.1f} ± {np.std(values):.1f}"

    models, references = result["models"], result["references"]
    header = ["Model", "Weights", "Learning rate", "Epochs", "Valid macro F1", "Test macro F1", "Test named right, %",
              "Test mIoU"]
    rows = [[LABELS[k], f"{m['weights']:,}", f"{m['settings']['lr']:g}", str(m["settings"]["epochs"]),
             cells(m["scores"]["valid"]["macro_f1"]),
             *(cells(m["scores"]["test"][s]) for s in ("macro_f1", "right", "miou"))] for k, m in models.items()]
    rows += [[f"Always the {name}" if name.startswith("most") else "Every segment named right", "", "", "",
              f"{r['valid']['macro_f1']:.1f}", *(f"{r['test'][s]:.1f}" for s in ("macro_f1", "right", "miou"))]
             for name, r in references.items()]
    names = [LABELS[k] for k in models]
    crops = [[crop, *(f"{np.mean([f1[c] for f1 in m['scores']['test']['f1']]):.1f}" for m in models.values())]
             for c, crop in enumerate(class_names)]
    sizes = [[size, *(f"{m['by_size']['test'][size]:.1f}" for m in models.values())] for size in SIZES]
    parts = [
        "Mean ± standard deviation over the seeds. mIoU counts labelled ground without a name as wrong.",
        markdown_table(header, rows),
        "Differences in points, with 95% intervals over places. Bold: the interval excludes 0.",
        markdown_table(["", "Valid macro F1", "Test macro F1", "Test mIoU"],
                       [[pair, cell(result["differences"]["valid"][pair]["macro_f1"]), cell(d["macro_f1"]),
                         cell(d["miou"])] for pair, d in result["differences"]["test"].items()]),
        "Test F1 of each crop:", markdown_table(["Crop", *names], crops),
        "Test macro F1 by size of the segment:", markdown_table(["Size", *names], sizes),
        "Test macro F1 after training on half of the train places:",
        markdown_table(["Trained on", *names], [
            ["half", *(cells(m["half"]["test"]) for m in models.values())],
            ["all", *(cells(m["scores"]["test"]["macro_f1"]) for m in models.values())]]),
    ]
    edge = [LABELS[k] for k, m in models.items() if m["at_the_edge"]]
    if edge:
        parts.append(f"Chosen at the edge of the settings tried, so others may be better: {'; '.join(edge)}.")
    return "\n\n".join(parts) + "\n"


def draw_maps(path: Path, dataset, saved, table, named: dict, args):
    """One row per tile: image, labels, the best names possible, and the first seed of each model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec = DATASETS[args.task]
    n_classes = len(spec.class_names)
    tiles = [int(np.flatnonzero(saved["rows"] == row)[0]) for row in args.map_tiles if row in saved["rows"]]
    maps = {"Best possible names": table["crop"], **{LABELS[k]: names["test"][0] for k, names in named.items()}}
    maps = {title: named_map(saved, table, names, n_classes)[tiles] for title, names in maps.items()}
    maps = {"Labels": np.where(saved["classes"] == IGNORE, n_classes, saved["classes"])[tiles], **maps}
    colours = class_colours(n_classes)
    figure, axes = plt.subplots(len(tiles), len(maps) + 1, figsize=(2.6 * (len(maps) + 1), 2.8 * len(tiles) + 0.8),
                                squeeze=False)
    for row, tile in enumerate(tiles):
        rgb = rgb_to_unit(raw_bands(dataset[int(saved["rows"][tile])], args.task, spec.rgb))
        axes[row, 0].imshow(rgb.transpose(1, 2, 0))
        axes[row, 0].set_ylabel(f"Test tile {saved['rows'][tile]}")
        for column, (title, picture) in enumerate(maps.items(), start=1):
            shown = np.ma.masked_equal(picture[row], n_classes)
            axes[row, column].imshow(shown, cmap=colours, vmin=-0.5, vmax=n_classes - 0.5, interpolation="nearest")
            axes[row, column].set_facecolor("#e8e8e8")
            axes[0, column].set_title(title, fontsize=10)
    axes[0, 0].set_title("Image", fontsize=10)
    for axis in axes.flat:
        axis.set_xticks([]), axis.set_yticks([])
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours(c)) for c in range(n_classes)]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#e8e8e8"))
    figure.tight_layout(rect=(0, 0.5 / figure.get_figheight(), 1, 1))
    figure.legend(handles, [*spec.class_names, "no label or no name"], loc="lower center", ncol=5, fontsize=9)
    figure.savefig(path, dpi=80)
    plt.close(figure)


def main(argv=None):
    args = parse_args(argv)
    use_full_precision_convolutions()
    spec = DATASETS[args.task]
    task = find_task(args.task, "segmentation_v1.0", args.benchmark_dir, args.gb2_dir)
    datasets = {split: task.get_dataset(split=split) for split in ("train", *EVAL_SPLITS)}
    saved, inputs = {}, {}
    for split, dataset in datasets.items():
        with np.load(args.out / "segments" / args.task / args.segments / f"{split}.npz") as file:
            saved[split] = dict(file)
        if args.limit:
            rows = np.random.default_rng(0).permutation(len(saved[split]["rows"]))[: args.limit]
            if split == "test":
                rows = np.union1d(rows, np.flatnonzero(np.isin(saved[split]["rows"], args.map_tiles)))
            saved[split] = {name: values[np.sort(rows)] for name, values in saved[split].items()}
        inputs[split] = load_segment_inputs(dataset, saved[split], args.task)
    scaling = band_scaling(inputs["train"])
    for split in inputs:
        inputs[split] = scale(inputs[split], *scaling)

    result, named = compare(inputs, saved, len(spec.class_names), args)
    result["options"] = {name: value for name, value in vars(args).items() if name in ("lrs", "epochs", "seeds", "limit")}
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / f"{args.task}.json").write_text(json.dumps(result, indent=2))
    (args.results / f"{args.task}.md").write_text(to_markdown(result, spec.class_names))
    draw_maps(args.results / f"{args.task}-maps.png", datasets["test"], saved["test"], inputs["test"].table, named, args)
    print(f"-> {args.results}/{args.task}.json, .md, -maps.png")


if __name__ == "__main__":
    main()
