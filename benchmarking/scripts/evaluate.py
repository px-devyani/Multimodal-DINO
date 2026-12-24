"""Score cached features of one GEO-Bench classification task with kNN and the linear probe.

Reads <features>/{train,valid,test}.npz (from extract_features.py). Writes
<out>/<task>/<features dir name>.json (full LR / k sweeps) and appends to <out>/summary.csv.
Hyperparameters are chosen on valid; test accuracy and macro-F1 are reported for that choice. The JSON also holds
the accuracy and F1 of each class, in the order of the label values (null: no tile of the class in the split).

--seed sets the linear probe's initialisation and batch order. A seed other than 0 writes
<features dir name>-seed<N>.json. kNN does not depend on the seed: pass --skip-knn for the extra seeds.

--multilabel is for tasks whose labels are a 0/1 matrix (m-bigearthnet). summary.csv then has
micro-F1 (the value the hyperparameter is chosen on) and mAP in place of accuracy. Every task gets one row per
method and metric, told apart by the metric column.

--features-b names a second features dir, of another model on the same tiles: the probe then gets both
models' features side by side (kNN too). --standardise z-scores every feature dimension with its mean and
std over the train split, each model by itself. The result is named <features>+<features-b>, with -std at
the end when standardised.

Example:
    python benchmarking/scripts/evaluate.py --task m-eurosat \
        --features features/m-eurosat/dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff
    python benchmarking/scripts/evaluate.py --task m-eurosat --standardise --skip-knn \
        --features features/m-eurosat/dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb \
        --features-b features/m-eurosat/panopticon_vitb14-allbands
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `benchmarking` and `misc` import when run as a script

from benchmarking.features import load_features  # noqa: E402
from benchmarking.paper_results import PAPER_VITL_SAT  # noqa: E402
from benchmarking.probes import (  # noqa: E402
    KNN_KS, LINEAR_LRS, fused_probe_input, knn_eval, knn_eval_multilabel, linear_probe_eval,
    linear_probe_eval_multilabel,
)

SUMMARY_FIELDS = ["task", "features", "method", "hparam", "val_acc_pct", "test_acc_pct", "paper_vitl_sat", "seed",
                  "metric"]


def result_name(features_name: str, seed: int) -> str:
    """File name of one run's JSON. Seed 0 keeps the name used before seeds were recorded."""
    return f"{features_name}.json" if seed == 0 else f"{features_name}-seed{seed}.json"


def features_name(args) -> str:
    """What the scored features are called in the JSON file name and in summary.csv."""
    name = args.features.name + (f"+{args.features_b.name}" if args.features_b else "")
    return name + ("-std" if args.standardise else "")


def append_summary(summary: Path, rows: list[dict]) -> None:
    """Append rows to summary.csv. A file from before the seed and metric columns is rewritten first."""
    old_rows = []
    if summary.is_file():
        with summary.open(newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != SUMMARY_FIELDS:
                old_rows = [{**r, "seed": r.get("seed") or 0, "metric": r.get("metric") or "accuracy"} for r in reader]
    with summary.open("w" if old_rows else "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if old_rows or f.tell() == 0:
            writer.writeheader()
        writer.writerows(old_rows + rows)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, help="GEO-Bench dataset name, e.g. m-eurosat")
    p.add_argument("--features", type=Path, required=True, help="dir with train/valid/test .npz")
    p.add_argument("--features-b", type=Path, default=None,
                   help="a second features dir (another model, same tiles) to put next to --features")
    p.add_argument("--standardise", action="store_true",
                   help="z-score every feature dimension with the train split's mean and std, per features dir")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--lrs", type=float, nargs="+", default=list(LINEAR_LRS))
    p.add_argument("--iterations", type=int, default=2400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--ks", type=int, nargs="+", default=list(KNN_KS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-knn", action="store_true", help="linear probe only (kNN is the same for every seed)")
    p.add_argument("--multilabel", action="store_true", help="labels are a 0/1 matrix: report micro-F1, mAP and macro-F1")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    splits = ("train", "valid", "test")
    folders = [args.features] + ([args.features_b] if args.features_b else [])
    feature_sets = [{split: load_features(folder / f"{split}.npz") for split in splits} for folder in folders]
    x = fused_probe_input(feature_sets, standardised=args.standardise)
    xy = [a for split in splits for a in (x[split], feature_sets[0][split]["labels"])]
    name = features_name(args)

    knn, linear = (knn_eval_multilabel, linear_probe_eval_multilabel) if args.multilabel else (knn_eval, linear_probe_eval)
    results = [] if args.skip_knn else [knn(*xy, ks=args.ks)]
    results.append(linear(*xy, lrs=args.lrs, iterations=args.iterations, batch_size=args.batch_size, seed=args.seed))

    out_json = args.out / args.task / result_name(name, args.seed)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    out_json.write_text(json.dumps({"config": config, "results": results}, indent=2))

    # One summary row per reported number: accuracy (micro-F1 and mAP for a multi-label task) and macro-F1.
    rows = []
    for r in results:
        numbers = [("micro_f1", r["val_acc"], r["test_acc"]), ("map", r["val_map"], r["test_map"])] \
            if args.multilabel else [("accuracy", r["val_acc"], r["test_acc"])]
        numbers.append(("macro_f1", r["val_macro_f1"], r["test_macro_f1"]))
        for metric, val, test in numbers:
            rows.append({
                "task": args.task, "features": name, "method": r["method"], "hparam": r["hparam"],
                "val_acc_pct": round(100 * val, 2), "test_acc_pct": round(100 * test, 2),
                "paper_vitl_sat": PAPER_VITL_SAT.get(args.task, ""), "seed": args.seed, "metric": metric,
            })
            print(f"[{args.task}] {r['method']:6s} {metric:8s} best={r['hparam']}  val={100 * val:.2f}  "
                  f"test={100 * test:.2f}  (paper ViT-L SAT: {PAPER_VITL_SAT.get(args.task, 'n/a')})")
    summary = args.out / "summary.csv"
    append_summary(summary, rows)
    print(f"-> {out_json}\n-> {summary}")


if __name__ == "__main__":
    main()
