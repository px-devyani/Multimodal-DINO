"""Score cached features of one GEO-Bench classification task with kNN and the linear probe.

Reads <features>/{train,valid,test}.npz (from extract_features.py). Writes
<out>/<task>/<features dir name>.json (full LR / k sweeps) and appends to <out>/summary.csv.
Hyperparameters are chosen on valid; test accuracy is reported for that choice.

Example:
    python benchmarking/scripts/evaluate.py --task m-eurosat \
        --features features/m-eurosat/dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff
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
from benchmarking.probes import KNN_KS, LINEAR_LRS, knn_eval, linear_probe_eval, probe_input  # noqa: E402

SUMMARY_FIELDS = ["task", "features", "method", "hparam", "val_acc_pct", "test_acc_pct", "paper_vitl_sat"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, help="GEO-Bench dataset name, e.g. m-eurosat")
    p.add_argument("--features", type=Path, required=True, help="dir with train/valid/test .npz")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--lrs", type=float, nargs="+", default=list(LINEAR_LRS))
    p.add_argument("--iterations", type=int, default=2400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--ks", type=int, nargs="+", default=list(KNN_KS))
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    data = {}
    for split in ("train", "valid", "test"):
        feats = load_features(args.features / f"{split}.npz")
        data[split] = (probe_input(feats), feats["labels"])
    xy = [*data["train"], *data["valid"], *data["test"]]

    results = [
        knn_eval(*xy, ks=args.ks),
        linear_probe_eval(*xy, lrs=args.lrs, iterations=args.iterations,
                          batch_size=args.batch_size, seed=args.seed),
    ]

    out_json = args.out / args.task / f"{args.features.name}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    out_json.write_text(json.dumps({"config": config, "results": results}, indent=2))

    summary = args.out / "summary.csv"
    new_file = not summary.is_file()
    with summary.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if new_file:
            writer.writeheader()
        for r in results:
            writer.writerow({
                "task": args.task, "features": args.features.name, "method": r["method"],
                "hparam": r["hparam"], "val_acc_pct": round(100 * r["val_acc"], 2),
                "test_acc_pct": round(100 * r["test_acc"], 2),
                "paper_vitl_sat": PAPER_VITL_SAT.get(args.task, ""),
            })
            print(f"[{args.task}] {r['method']:6s} best={r['hparam']}  val={100 * r['val_acc']:.2f}  "
                  f"test={100 * r['test_acc']:.2f}  (paper ViT-L SAT: {PAPER_VITL_SAT.get(args.task, 'n/a')})")
    print(f"-> {out_json}\n-> {summary}")


if __name__ == "__main__":
    main()
