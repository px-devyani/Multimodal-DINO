"""Spectral-content probe: do the finetuned features carry extra-band information the baseline lacks?

Three models see the same tiles of one Sentinel-2 task:
    baseline         plain DINOv3 on the RGB channels
    finetuned        the adapted model of --adapter on all 12 bands
    finetuned_zeroed the same model with the extra bands set to zero

For each, a ridge regression predicts extra-band statistics (benchmarking/spectral_probe.py) from the
frozen features: per tile from CLS + mean patch token, per patch from the patch token. R² is reported
on the test split for the raw targets and for the residual targets (what a linear model of RGB
statistics does not explain).

Output:
    <out>/spectral_probe/<task>/<run tag>/{train,valid,test}.npz   cached features and targets
    <results>/spectral_probe/<task>-<run tag>.{json,md}             R² tables

Example:
    python benchmarking/scripts/spectral_probe.py --task m-bigearthnet \
        --benchmark-dir ~/dataset/geobench/classification_v1.0 \
        --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
        --adapter weights/finetuned/lora3-rgbfrozen-nodrop-anchor
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `benchmarking` and `misc` import when run as a script

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from benchmarking.data_s2 import GeoBenchS2  # noqa: E402
from benchmarking.scripts.extract_features import find_task, load_adapted  # noqa: E402
from benchmarking.spectral_probe import (  # noqa: E402
    TARGET_NAMES,
    patch_targets,
    residualise,
    rgb_stats_patch,
    rgb_stats_tile,
    ridge_r2,
    tile_targets,
    zero_extra_bands,
)
from finetuning.data import extra_band_stats  # noqa: E402
from misc.backbone import default_device, load_backbone, use_full_precision_convolutions  # noqa: E402

MODELS = ("baseline", "finetuned", "finetuned_zeroed")
SPLITS = ("train", "valid", "test")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="m-bigearthnet")
    p.add_argument("--benchmark", default="classification_v1.0")
    p.add_argument("--benchmark-dir", default=None, help="defaults to $GEO_BENCH_DIR/<benchmark>")
    p.add_argument("--gb2-dir", type=Path, default=Path.home() / "dataset" / "geobench2")
    p.add_argument("--weights", required=True, help="plain DINOv3 weights for the baseline")
    p.add_argument("--model", default="dinov3_vitl16")
    p.add_argument("--adapter", type=Path, required=True, help="finetuned run folder (config.json, checkpoint.pt)")
    p.add_argument("--which", default="teacher", choices=("teacher", "student"))
    p.add_argument("--device", default=default_device())
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--n-train", type=int, default=2000, help="train tiles, evenly spaced over the split")
    p.add_argument("--n-eval", type=int, default=1000, help="tiles of the valid and of the test split")
    p.add_argument("--patches-per-tile", type=int, default=32, help="random patches kept per tile")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "features")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    return p.parse_args(argv)


def evenly_spaced(n_items: int, n_wanted: int) -> list[int]:
    if n_wanted >= n_items:
        return list(range(n_items))
    return np.linspace(0, n_items - 1, n_wanted).round().astype(int).tolist()


@torch.no_grad()
def collect_split(dataset, models: dict, mean, std, args, seed: int) -> dict[str, np.ndarray]:
    """Features of every model and the targets, for the tiles of one split.

    Per tile: `tile_<model>` (N, 2 D), `tile_y` (N, 12), `tile_rgb` (N, 6).
    Per patch, at the same random positions for every model: `patch_<model>` (N, P, D) as float16,
    `patch_y` (N, P, 12), `patch_rgb` (N, P, 3).
    """
    rng = np.random.default_rng(seed)
    out = {}

    def add(name, value):
        out.setdefault(name, []).append(np.asarray(value))

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    for i, (x, _) in enumerate(loader):
        patch_size = models["baseline"].patch_size
        n_patches = (x.shape[2] // patch_size) * (x.shape[3] // patch_size)
        keep = np.stack([rng.choice(n_patches, args.patches_per_tile, replace=False) for _ in range(len(x))])
        rows = np.arange(len(x))[:, None]

        add("tile_y", tile_targets(x, mean, std))
        add("tile_rgb", rgb_stats_tile(x))
        add("patch_y", patch_targets(x, mean, std, patch_size).flatten(1, 2).numpy()[rows, keep])
        add("patch_rgb", rgb_stats_patch(x, patch_size).flatten(1, 2).numpy()[rows, keep])

        x = x.to(args.device)
        inputs = {"baseline": x[:, :3], "finetuned": x, "finetuned_zeroed": zero_extra_bands(x)}
        for name in MODELS:
            features = models[name].forward_features(inputs[name])
            patch = features["x_norm_patchtokens"].float().cpu()
            add(f"tile_{name}", torch.cat([features["x_norm_clstoken"].float().cpu(), patch.mean(dim=1)], dim=1))
            add(f"patch_{name}", patch.numpy()[rows, keep].astype(np.float16))
        if i % 10 == 0:
            print(f"  batch {i + 1}/{len(loader)}", flush=True)
    return {name: np.concatenate(parts) for name, parts in out.items()}


def probe_level(data: dict, level: str) -> dict:
    """R² tables of one level ("tile" or "patch"): {"rgb_linear": [...], "raw": {model: [...]}, "residual": {...}}."""
    def rows(split, name):
        value = data[split][f"{level}_{name}"]
        return value.reshape(-1, value.shape[-1]).astype(np.float32)

    y = {split: rows(split, "y") for split in SPLITS}
    rgb = {split: rows(split, "rgb") for split in SPLITS}
    residual = {}
    for split in SPLITS:
        residual[split], explained = residualise(rgb["train"], y["train"], rgb[split], y[split])
    result = {"rgb_linear": explained.tolist(), "raw": {}, "residual": {}}  # `explained` is the test split's

    for name in MODELS:
        x = [rows(split, name) for split in SPLITS]
        for kind, target in (("raw", y), ("residual", residual)):
            fit = ridge_r2(x[0], target["train"], x[1], target["valid"], x[2], target["test"])
            result[kind][name] = fit["r2"].tolist()
            print(f"  {level} {kind} {name}: mean R² {fit['r2'].mean():.3f}", flush=True)
    return result


def to_markdown(results: dict) -> str:
    lines = []
    for level in ("tile", "patch"):
        r = results[level]
        lines += [f"### Per {level}", ""]
        lines.append("| Target | RGB statistics (linear) | " + " | ".join(f"{m} (raw)" for m in MODELS) + " | "
                     + " | ".join(f"{m} (residual)" for m in MODELS) + " |")
        lines.append("|---|" + "---|" * (1 + 2 * len(MODELS)))
        columns = [r["rgb_linear"]] + [r["raw"][m] for m in MODELS] + [r["residual"][m] for m in MODELS]
        for k, target in enumerate(TARGET_NAMES):
            lines.append(f"| {target} | " + " | ".join(f"{c[k]:.3f}" for c in columns) + " |")
        lines.append("| **mean** | " + " | ".join(f"**{np.mean(c):.3f}**" for c in columns) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    args = parse_args(argv)
    use_full_precision_convolutions()
    task = find_task(args.task, args.benchmark, args.benchmark_dir, args.gb2_dir)
    finetuned, config, step = load_adapted(args.adapter, args.which, args.device)
    tag = f"{args.adapter.name}-{args.which}-step{step}-n{args.n_train}-p{args.patches_per_tile}-s{args.size}"
    mean, std = extra_band_stats(config["data"])
    cache_dir = args.out / "spectral_probe" / args.task / tag

    data, models = {}, None
    for k, split in enumerate(SPLITS):
        path = cache_dir / f"{split}.npz"
        if not path.is_file():
            if models is None:
                baseline = load_backbone(args.model, weights=args.weights, device=args.device)
                models = {"baseline": baseline, "finetuned": finetuned, "finetuned_zeroed": finetuned}
            dataset = GeoBenchS2(task.get_dataset(split=split), args.task, mean, std, size=args.size)
            wanted = args.n_train if split == "train" else args.n_eval
            subset = Subset(dataset, evenly_spaced(len(dataset), wanted))
            print(f"[{args.task}] {split}: {len(subset)} of {len(dataset)} tiles", flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **collect_split(subset, models, mean, std, args, seed=args.seed + k))
        with np.load(path) as f:
            data[split] = {name: f[name] for name in f.files}

    results = {"task": args.task, "run": tag, "targets": list(TARGET_NAMES)}
    for level in ("tile", "patch"):
        results[level] = probe_level(data, level)

    out = args.results / "spectral_probe"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.task}-{tag}.json").write_text(json.dumps(results, indent=2))
    table = to_markdown(results)
    (out / f"{args.task}-{tag}.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
