"""What frozen DINOv3 and Panopticon patch tokens contribute to a segmentation task.

1. --features ...: extract the patch tokens of one model and cache them.
2. --diagnose: needs all four feature sets of step 1. Trains a linear head on each set and on DINOv3 joined with
   each Panopticon set, and compares them: mIoU, IoU per class, near and away from boundaries and by size of the
   area; pixels only one model gets right; how well a patch's mean reflectance can be read from its token; maps.

The head's settings are picked on 20% of the train places, then it is trained on all of them. Findings are to be
picked on valid; test only confirms them. Intervals: 95%, paired bootstrap over places.

Output:
    <out>/segmentation/<task>/labels/<split>.npz        masks (N, H, W) uint8, places (N,)
    <out>/segmentation/<task>/<tag>/<split>.npy         tokens (N, grid, grid, D) float16
    <out>/segmentation/<task>/panopticon_band_stats.json
    <results>/<task>.{json,md}, <results>/<task>-maps.png

Example (--features dino, or Panopticon on all, rgb or nonrgb bands):
    python benchmarking/scripts/diagnose_segmentation.py --features dino \
        --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
    python benchmarking/scripts/diagnose_segmentation.py --features all
    python benchmarking/scripts/diagnose_segmentation.py --diagnose

--features adapter extracts a finetuned model's tokens (folder written by finetuning/scripts/train.py), for
benchmarking/scripts/compare_segmentation.py. --adapter-bands rgb sets its extra bands to 0:
    python benchmarking/scripts/diagnose_segmentation.py --features adapter --adapter weights/finetuned/<run>
The web weights need --features dino --norm imagenet; a finetuned model gets the normalisation of its training.

--features sam3 extracts the tokens of SAM 3's image encoder on DINOv3's grid, also for compare_segmentation.py.
--scale 2, with dino or sam3, gives twice as many tokens per side: DINOv3's input is enlarged, SAM 3 is averaged less.
"""

import argparse
import functools
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `benchmarking` and `misc` import when run as a script

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from benchmarking.data import RGB_NORMS  # noqa: E402
from benchmarking.complementarity import class_owner, error_overlap, fit_ridge, total_r2  # noqa: E402
from benchmarking.dataset_specs import DATASETS, IGNORE, DatasetSpec  # noqa: E402
from benchmarking.panopticon import load_panopticon  # noqa: E402
from benchmarking.sam3 import SAM3_MEAN, SAM3_SIZE, SAM3_STD, load_sam3_encoder, sam3_tokens  # noqa: E402
from benchmarking.scripts.extract_features import find_task, load_adapted  # noqa: E402
from benchmarking.segmentation import (  # noqa: E402
    EVAL_SPLITS, SPLITS, SegmentationTiles, bootstrap_iou, bootstrap_r2, cell, dino_tokens, fit_and_predict,
    iou_per_class, load_labels, load_or_compute_band_stats, mean_iou, panopticon_tokens, patch_targets, pixel_groups,
    raw_bands, table, tile_confusions,
)
from finetuning.data import extra_band_stats  # noqa: E402
from misc.backbone import default_device, load_backbone, use_full_precision_convolutions  # noqa: E402

DINO_FEATURES = "dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff"
PANOPTICON_TAGS = {
    "all": "panopticon_vitb14-allbands", "rgb": "panopticon_vitb14-rgb", "nonrgb": "panopticon_vitb14-nonrgb",
}
FEATURE_SETS = ("dino", "all", "rgb", "nonrgb", "dino+all", "dino+rgb", "dino+nonrgb")
NAMES = {
    "dino": "DINOv3", "all": "Panopticon", "rgb": "Panopticon RGB", "nonrgb": "Panopticon non-RGB",
    "dino+all": "DINOv3 + Panopticon", "dino+rgb": "DINOv3 + Panopticon RGB",
    "dino+nonrgb": "DINOv3 + Panopticon non-RGB",
}
# (A, B): reported as B minus A
COMPARISONS = (
    ("dino", "all"), ("dino", "rgb"), ("rgb", "all"), ("dino", "dino+all"), ("all", "dino+all"),
    ("dino", "dino+rgb"), ("dino+rgb", "dino+all"), ("dino+all", "dino+nonrgb"),
)
CLASS_COMPARISONS = (("dino", "all"), ("dino", "dino+all"), ("all", "dino+all"))
SPECTRAL_SETS = ("dino", "rgb", "nonrgb", "all", "dino+all")
SPECTRAL_COMPARISONS = (("dino", "all"), ("dino", "rgb"))
PATCHES_PER_TILE = 32  # for fitting the spectral ridge


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="m-SA-crop-type", choices=tuple(DATASETS))
    step = p.add_mutually_exclusive_group(required=True)
    step.add_argument("--features", choices=("dino", "all", "rgb", "nonrgb", "adapter", "sam3"),
                      help="extract: DINOv3 on RGB, Panopticon on these bands, a finetuned model, or SAM 3 on RGB")
    step.add_argument("--diagnose", action="store_true", help="compare the extracted features")
    p.add_argument("--benchmark-dir", default=None, help="defaults to $GEO_BENCH_DIR/segmentation_v1.0")
    p.add_argument("--gb2-dir", type=Path, default=Path.home() / "dataset" / "geobench2",
                   help="folder with the GEO-Bench-2 downloads (cloudsen12, burn_scars, fotw, pastis)")
    p.add_argument("--weights", default=None, help="DINOv3 weights, with --features dino")
    p.add_argument("--norm", default="sat", choices=tuple(RGB_NORMS),
                   help="with --features dino: RGB normalisation; imagenet for the web (LVD-1689M) weights")
    p.add_argument("--adapter", type=Path, default=None, help="finetuned run folder, with --features adapter")
    p.add_argument("--which", default="teacher", choices=("teacher", "student"), help="with --features adapter")
    p.add_argument("--adapter-bands", default="all", choices=("all", "rgb"),
                   help="with --features adapter: every band, or RGB with the extra bands set to 0")
    p.add_argument("--scale", type=int, default=1, choices=(1, 2),
                   help="with --features dino or sam3: tokens per side, as a multiple of the usual grid")
    p.add_argument("--model", default="dinov3_vitl16")
    p.add_argument("--device", default=default_device())
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4, help="processes that read the tiles")
    p.add_argument("--out", type=Path, default=ROOT / "features", help="where the tokens are")
    p.add_argument("--results", type=Path, default=ROOT / "results" / "segmentation")
    p.add_argument("--dino-features", default=DINO_FEATURES,
                   help="<model>-<weights> of the DINOv3 tokens, for --diagnose")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seeds", type=int, nargs="+", default=(0, 1, 2), help="order of the tiles while training the head")
    p.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args(argv)
    if (args.features == "dino") != (args.weights is not None):
        p.error("--weights goes with --features dino, and only with it")
    if (args.features == "adapter") != (args.adapter is not None):
        p.error("--adapter goes with --features adapter, and only with it")
    if args.adapter_bands != "all" and not args.adapter:
        p.error("--adapter-bands only applies to --features adapter")
    if args.norm != "sat" and args.features != "dino":
        p.error("--norm only applies to --features dino")
    if args.scale != 1 and args.features not in ("dino", "sam3"):
        p.error("--scale only applies to --features dino and sam3")
    return args


def extract_tokens(dataset, tokens_of, args) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(tokens (N, grid, grid, D) float16, masks, places) of one split, in the dataset's order."""
    tokens, masks, places = [], [], []
    for images, mask, place in DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers):
        tokens.append(tokens_of(images.to(args.device)).float().cpu().numpy().astype(np.float16))
        masks.append(mask.numpy())
        places.extend(place)
    return np.concatenate(tokens), np.concatenate(masks), np.array(places)


def dino_tag(features: str, spec: DatasetSpec, norm: str = "sat", scale: int = 1) -> str:
    return f"{features}-fixedrgb" + (f"-{norm}norm" if norm != "sat" else "") + f"-size{spec.dino_size * scale}"


def rgb_options(norm: str) -> dict:
    """SegmentationTiles' arguments for a normalisation in RGB_NORMS."""
    return dict(zip(("rgb_mean", "rgb_std"), RGB_NORMS[norm]))


def extract_all_splits(task, folder: Path, args):
    use_full_precision_convolutions()
    spec = DATASETS[args.task]

    if args.features == "dino":
        tag = dino_tag(f"{args.model}-{Path(args.weights).stem}", spec, args.norm, args.scale)
        options = {"size": spec.dino_size * args.scale, "bands": "fixedrgb", **rgb_options(args.norm)}
        model = load_backbone(args.model, weights=args.weights, device=args.device)
    elif args.features == "adapter":
        model, config, step = load_adapted(args.adapter, args.which, args.device)
        rgb_only = args.adapter_bands == "rgb"
        tag = f"{args.adapter.name}-{args.which}-step{step}" + ("-rgbonly" if rgb_only else "") + f"-size{spec.dino_size}"
        mean, std = extra_band_stats(config["data"])
        options = {"mean": mean, "std": std, "size": spec.dino_size, "bands": "finetuned-rgb" if rgb_only else "finetuned"}
        options |= rgb_options(config.get("norm", "sat"))  # absent in runs from before train.py had --norm
    elif args.features == "sam3":
        grid = spec.grid * args.scale
        tag = f"sam3-fixedrgb-size{SAM3_SIZE}-grid{grid}"
        options = {"size": SAM3_SIZE, "bands": "fixedrgb", "rgb_mean": SAM3_MEAN, "rgb_std": SAM3_STD}
        model = load_sam3_encoder(args.device)
    else:
        tag = PANOPTICON_TAGS[args.features]
        mean, std = load_or_compute_band_stats(
            folder / "panopticon_band_stats.json", lambda: task.get_dataset(split="train"), args.task
        )
        options = {"mean": mean, "std": std, "size": spec.panopticon_size, "bands": args.features}
        model = load_panopticon(args.device)

    for split in SPLITS:
        path = folder / tag / f"{split}.npy"
        if path.is_file():
            print(f"[{args.task}] {split}: already at {path}")
            continue
        dataset = SegmentationTiles(task.get_dataset(split=split), args.task, **options)
        if args.features == "sam3":
            tokens_of = functools.partial(sam3_tokens, model, grid=grid)
        elif args.features in ("dino", "adapter"):
            tokens_of = functools.partial(dino_tokens, model)
        else:
            tokens_of = functools.partial(panopticon_tokens, model, chn_ids=dataset.chn_ids)
        tokens, masks, places = extract_tokens(dataset, tokens_of, args)

        labels = folder / "labels" / f"{split}.npz"
        if labels.is_file():
            with np.load(labels) as saved:
                if not (np.array_equal(saved["masks"], masks) and np.array_equal(saved["places"], places)):
                    raise ValueError(f"The tiles of {split} are not those of {labels}")
        else:
            labels.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(labels, masks=masks, places=places)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, tokens)
        print(f"[{args.task}] {split}: tokens {tokens.shape} -> {path}")


# --- diagnosis --------------------------------------------------------------


def feature_tags(task: str = "m-SA-crop-type", dino_features: str = DINO_FEATURES) -> list[str]:
    """Token folders of the four single feature sets: dino, all, rgb, nonrgb."""
    return [dino_tag(dino_features, DATASETS[task]), *PANOPTICON_TAGS.values()]


def load_tokens(folder: Path, feature_set: str, split: str, args) -> np.ndarray:
    """(N, grid, grid, D) float16; joined sets are the two models' tokens side by side."""
    tags = dict(zip(("dino", *PANOPTICON_TAGS), feature_tags(args.task, args.dino_features)))
    return np.concatenate([np.load(folder / tags[part] / f"{split}.npy") for part in feature_set.split("+")], axis=3)


def compare_heads(predictions: dict, labels: dict, n_classes: int, args) -> dict:
    """Scores, differences and error overlap from {feature set: {split: (seeds, N, H, W)}}."""
    out = {"scores": {s: {} for s in predictions}, "differences": {}, "classes": {}, "error_overlap": {},
           "group_share": {}}
    differences = {}
    for split in EVAL_SPLITS:
        masks, places = labels[split]["masks"], labels[split]["places"]
        groups = {"all pixels": masks != IGNORE, **pixel_groups(masks)}
        out["group_share"][split] = {g: 100 * float(chosen.sum() / groups["all pixels"].sum())
                                     for g, chosen in groups.items()}

        jobs = [(s, g, seed) for s in predictions for g in groups for seed in range(len(args.seeds))]
        with ThreadPoolExecutor(8) as pool:
            results = pool.map(
                lambda j: tile_confusions(predictions[j[0]][split][j[2]], masks, n_classes, groups[j[1]]), jobs)
            confusions = {}
            for (s, g, _), confusion in zip(jobs, results):
                confusions.setdefault((s, g), []).append(confusion)
        confusions = {key: np.stack(value) for key, value in confusions.items()}

        for s in predictions:
            total = {g: confusions[s, g].sum(axis=1) for g in groups}  # (seeds, C, C)
            whole = total["all pixels"]
            out["scores"][s][split] = {
                "miou_per_seed": (100 * mean_iou(whole)).tolist(),
                "miou": {g: 100 * float(mean_iou(c).mean()) for g, c in total.items()},
                "accuracy": 100 * float(np.mean(np.trace(whole, axis1=1, axis2=2) / whole.sum(axis=(1, 2)))),
                "iou": (100 * iou_per_class(whole).mean(axis=0)).tolist(),
            }
        for a, b in COMPARISONS:
            for g in groups:
                differences[a, b, g, split] = bootstrap_iou(confusions[a, g], confusions[b, g], places, args.bootstrap)
        out["error_overlap"][split] = overlap_of_errors(predictions, split, masks)

    for a, b in COMPARISONS:
        out["differences"][f"{b} - {a}"] = {
            split: {g: {k: float(v) for k, v in differences[a, b, g, split]["miou"].items()} for g in groups}
            for split in EVAL_SPLITS
        }
    for a, b in CLASS_COMPARISONS:
        valid, test = (differences[a, b, "all pixels", split]["iou"] for split in EVAL_SPLITS)
        owners = class_owner(valid, test["diff"])
        out["classes"][f"{b} - {a}"] = [
            {"valid": [float(valid[k][c]) for k in ("diff", "low", "high")],
             "test": [float(test[k][c]) for k in ("diff", "low", "high")],
             "better": {"A": a, "B": b, "": ""}[owners[c]]}
            for c in range(n_classes)
        ]
    return out


def overlap_of_errors(predictions: dict, split: str, masks) -> dict:
    """Share of the labelled pixels that DINOv3 (a) and Panopticon on all bands (b) get right, and how many of
    each part the joined head gets right. Averaged over the seeds."""
    labelled = masks != IGNORE
    truth, runs = masks[labelled], []
    for dino, panopticon, joined in zip(*(predictions[s][split] for s in ("dino", "all", "dino+all"))):
        a, b, both_models = (p[labelled] == truth for p in (dino, panopticon, joined))
        share = error_overlap(a, b)
        parts = {"both": a & b, "only_a": a & ~b, "only_b": ~a & b, "neither": ~a & ~b}
        runs.append([(share[k], 100 * float(both_models[part].mean()) if part.any() else 0.0)
                     for k, part in parts.items()])
    mean = np.mean(runs, axis=0)
    return {k: {"share": float(s), "joined_right": float(j)} for k, (s, j) in zip(parts, mean)}


def spectral_content(folder: Path, task, labels: dict, args) -> dict:
    """R² of a ridge fit from one patch's token to the mean reflectance of that patch, per band."""
    targets = {}
    for split in SPLITS:
        targets[split], names = patch_targets(task.get_dataset(split=split), args.task, args.workers)
    centre, scale = targets["train"].mean(axis=(0, 1)), targets["train"].std(axis=(0, 1))
    y = {split: (t - centre) / np.maximum(scale, 1e-9) for split, t in targets.items()}

    n_train, n_patches = y["train"].shape[:2]
    rng = np.random.default_rng(0)
    columns = np.stack([rng.permutation(n_patches)[:PATCHES_PER_TILE] for _ in range(n_train)])
    rows = np.arange(n_train)[:, None]
    predictions = {}
    for s in SPECTRAL_SETS:
        x = load_tokens(folder, s, "train", args).reshape(n_train, n_patches, -1)[rows, columns].astype(np.float32)
        x = x.reshape(-1, x.shape[-1])
        mean, std = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
        fit = fit_ridge((x - mean) / std, y["train"][rows, columns].reshape(len(x), -1), total_r2)
        for split in EVAL_SPLITS:
            z = load_tokens(folder, s, split, args).astype(np.float32)
            predictions[s, split] = fit.predict((z.reshape(-1, z.shape[-1]) - mean) / std).reshape(y[split].shape)
        print(f"{s}: spectral fit done, alpha {fit.alpha}", flush=True)

    out = {"targets": names, "r2": {s: {} for s in SPECTRAL_SETS}, "differences": {}}
    for split in EVAL_SPLITS:
        for a, b in SPECTRAL_COMPARISONS:
            result = bootstrap_r2(
                predictions[a, split], predictions[b, split], y[split], labels[split]["places"], args.bootstrap)
            out["differences"].setdefault(f"{b} - {a}", {})[split] = {
                k: result[k].tolist() for k in ("diff", "low", "high")}
        for s in SPECTRAL_SETS:
            error = ((y[split] - predictions[s, split]) ** 2).sum(axis=(0, 1))
            out["r2"][s][split] = (1 - error / ((y[split] - y[split].mean(axis=(0, 1))) ** 2).sum(axis=(0, 1))).tolist()
    return out


def class_colours(n: int):
    """A colour map with n different colours, for up to 20 classes."""
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap

    return ListedColormap(colormaps["tab10" if n <= 10 else "tab20"].colors[:n])


def draw_maps(path: Path, folder: Path, task, labels: dict, predictions: dict, args, n: int = 6):
    """n valid tiles, picked by rule: the first tile of each place that is at least half labelled, places in
    order of their name, evenly spaced. Colours of the token columns: first three principal components."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    import matplotlib.pyplot as plt

    masks, places = labels["valid"]["masks"], labels["valid"]["places"]
    _, first = np.unique(places, return_index=True)
    candidates = [i for i in first if (masks[i] != IGNORE).mean() >= 0.5]
    tiles = [candidates[k] for k in np.unique(np.linspace(0, len(candidates) - 1, n).round().astype(int))]

    spec = DATASETS[args.task]
    dataset, names = task.get_dataset(split="valid"), spec.class_names
    colours = class_colours(len(names))
    # both, only DINOv3, only Panopticon, neither
    who_colours = ListedColormap(["#d9d9d9", "#2a78d6", "#eb6834", "#4a4a4a"])
    pca = {}
    for s in ("dino", "all"):
        x = load_tokens(folder, s, "valid", args).astype(np.float32)
        flat = x[::4].reshape(-1, x.shape[-1])
        centre = flat.mean(axis=0)
        axes = np.linalg.eigh(np.cov(flat.T))[1][:, :-4:-1]
        shown = (x[tiles] - centre) @ axes
        low, high = np.percentile((flat - centre) @ axes, [2, 98], axis=0)
        pca[s] = np.clip((shown - low) / (high - low), 0, 1)

    titles = ("RGB", "Label", "DINOv3", "Panopticon", "Joined", "Who is right", "DINOv3 tokens", "Panopticon tokens")
    fig, axes = plt.subplots(len(tiles), len(titles), figsize=(2 * len(titles), 2 * len(tiles) + 0.9), squeeze=False)
    for row, i in enumerate(tiles):
        unlabelled = masks[i] == IGNORE
        rgb = raw_bands(dataset[int(i)], args.task, spec.rgb).transpose(1, 2, 0)
        shown = [predictions[s]["valid"][0][i] for s in ("dino", "all", "dino+all")]
        a, b = shown[0] == masks[i], shown[1] == masks[i]
        who = np.select([a & b, a, b], [0, 1, 2], 3)
        axes[row, 0].imshow(np.clip(rgb / max(np.percentile(rgb, 99), 1), 0, 1))
        for column, picture in enumerate([masks[i], *shown], start=1):
            axes[row, column].imshow(np.ma.array(picture, mask=unlabelled), cmap=colours, vmin=-0.5,
                                     vmax=len(names) - 0.5, interpolation="nearest")
        axes[row, 5].imshow(np.ma.array(who, mask=unlabelled), cmap=who_colours, vmin=-0.5, vmax=3.5,
                            interpolation="nearest")
        axes[row, 6].imshow(pca["dino"][row])
        axes[row, 7].imshow(pca["all"][row])
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    classes = [Patch(color=colours(k), label=name) for k, name in enumerate(names)]
    who = [Patch(color=who_colours(k), label=name)
           for k, name in enumerate(("both right", "only DINOv3 right", "only Panopticon right", "neither right"))]
    fig.legend(handles=classes, loc="lower left", ncols=5, fontsize=8, frameon=False)
    fig.legend(handles=who, loc="lower right", ncols=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.9 / (2 * len(tiles) + 0.9), 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def to_markdown(result: dict, task: str) -> str:
    names, groups = DATASETS[task].class_names, list(result["group_share"]["valid"])
    title = {f"{b} - {a}": f"{NAMES[b]} − {NAMES[a]}" for a, b in (*COMPARISONS, *SPECTRAL_COMPARISONS)}

    def both(values, form="{:.1f}"):
        return " / ".join(form.format(v) for v in values)

    scores = [[NAMES[s], *(both(v[split]["miou"][g] for split in EVAL_SPLITS) for g in groups),
               both(v[split]["accuracy"] for split in EVAL_SPLITS)] for s, v in result["scores"].items()]
    share = ["*share of pixels*", *(both(result["group_share"][split][g] for split in EVAL_SPLITS) for g in groups), ""]
    parts = [f"# {task}: linear head on patch tokens",
             "Cells with two numbers: valid / test. mIoU in %, mean over seeds.",
             "## mIoU, on all pixels and on groups of pixels",
             table(["Features", *groups, "Accuracy"], [*scores, share])]
    for split in EVAL_SPLITS:
        parts += [f"## Differences in mIoU, {split} (points, 95% interval over places)", table(
            ["Difference", *groups],
            [[title[k], *(cell(v[split][g]) for g in groups)] for k, v in result["differences"].items()])]
    parts += ["## IoU per class", table(["Class", *(NAMES[s] for s in result["scores"])], [
        [name, *(both(v[split]["iou"][c] for split in EVAL_SPLITS) for v in result["scores"].values())]
        for c, name in enumerate(names)])]
    for key, rows in result["classes"].items():
        parts += [f"## {title[key]}, per class", table(["Class", "valid", "test", "Better"], [
            [name, *(cell(dict(zip(("diff", "low", "high"), row[split]))) for split in EVAL_SPLITS),
             NAMES.get(row["better"], "")] for name, row in zip(names, rows)])]
    label = {"both": "both", "only_a": "only DINOv3", "only_b": "only Panopticon", "neither": "neither"}
    overlap = result["error_overlap"]
    parts += ["## Pixels each model gets right", table(["Right", "Share of pixels", "Of these, joined is right"], [
        [label[k], *(both(overlap[split][k][column] for split in EVAL_SPLITS) for column in ("share", "joined_right"))]
        for k in label])]
    spectral = result["spectral"]
    parts += ["## R² of a patch's mean reflectance from its token", table(
        ["Target", *(NAMES[s] for s in SPECTRAL_SETS)],
        [[name, *(both((v[split][i] for split in EVAL_SPLITS), "{:.3f}") for v in spectral["r2"].values())]
         for i, name in enumerate(spectral["targets"])])]
    return "\n\n".join(parts) + "\n"


def diagnose(task, folder: Path, args):
    labels = load_labels(folder)
    n_classes = len(DATASETS[args.task].class_names)

    predictions, settings = {}, {}
    for s in FEATURE_SETS:
        predictions[s], settings[s] = fit_and_predict(
            s, functools.partial(load_tokens, folder, s, args=args), labels, n_classes, args.epochs, args.seeds, args.device)
    result = {"settings": settings, "seeds": list(args.seeds), "epochs": args.epochs}
    result |= compare_heads(predictions, labels, n_classes, args)
    print("heads compared", flush=True)
    result["spectral"] = spectral_content(folder, task, labels, args)

    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / f"{args.task}.json").write_text(json.dumps(result, indent=2))
    (args.results / f"{args.task}.md").write_text(to_markdown(result, args.task))
    draw_maps(args.results / f"{args.task}-maps.png", folder, task, labels, predictions, args)
    print(f"-> {args.results}/{args.task}.json, .md, -maps.png")


def main(argv=None):
    args = parse_args(argv)
    task = find_task(args.task, "segmentation_v1.0", args.benchmark_dir, args.gb2_dir)
    folder = args.out / "segmentation" / args.task
    (diagnose if args.diagnose else extract_all_splits)(task, folder, args)


if __name__ == "__main__":
    main()
