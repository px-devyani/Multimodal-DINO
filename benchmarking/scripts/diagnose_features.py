"""Compare what two frozen models' cached features contain, for one classification task.

Input: two feature folders written by extract_features.py for the same tiles. Reported, on valid and test:
    scores    ridge probe on model A, model B, both joined, and the part of each the other cannot predict
    r2        how much of one model's feature variance a linear map of the other explains
    overlap   decisions both, one or neither model gets right (multi-label: the (tile, class) pairs that are
              positive or predicted by at least one model)
    classes   per class, B minus A with a paired bootstrap interval, and which model is better ("owner")

Findings are to be picked on valid; test only confirms them. Score: accuracy, and F1 per class; for
multi-label tasks mAP, and average precision per class.

Output: <out>/<task>-<name A>+<name B>.{json,md}

Example:
    python benchmarking/scripts/diagnose_features.py --task m-so2sat \
        --features-a features/m-so2sat/dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb \
        --features-b features/m-so2sat/panopticon_vitb14-allbands
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `benchmarking` imports when run as a script

import numpy as np  # noqa: E402

from benchmarking.complementarity import (  # noqa: E402
    accuracy, best_threshold, bootstrap_difference, class_ap, class_f1, class_owner, error_overlap, fit_ridge, mean_ap,
    unique_part,
)
from benchmarking.features import load_features  # noqa: E402
from benchmarking.probes import fused_probe_input  # noqa: E402

SPLITS = ("train", "valid", "test")
EVAL_SPLITS = ("valid", "test")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True)
    p.add_argument("--features-a", type=Path, nargs="+", required=True,
                   help="dir with train/valid/test .npz; several are joined and count as one model")
    p.add_argument("--features-b", type=Path, nargs="+", required=True, help="the same for the other side, same tiles")
    p.add_argument("--names", nargs=2, default=("DINOv3", "Panopticon"), metavar=("A", "B"))
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0, help="for the train holdout, the cross-fit folds and the bootstrap")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "diagnosis")
    return p.parse_args(argv)


def diagnose(sides: list[list[dict]], resamples: int = 1000, seed: int = 0) -> dict:
    """sides: for A and for B one or more models, each {"train" | "valid" | "test": features of load_features}."""
    joined = fused_probe_input(sides[0] + sides[1], standardised=True)  # also checks that the labels agree
    a, b = (fused_probe_input(side, standardised=True) for side in sides)
    labels = {split: sides[0][0][split]["labels"] for split in SPLITS}
    multilabel = labels["train"].ndim == 2
    n_classes = labels["train"].shape[1] if multilabel else int(max(y.max() for y in labels.values())) + 1
    y = {s: v.astype(np.float64) if multilabel else np.eye(n_classes)[v] for s, v in labels.items()}
    overall, per_class = (mean_ap, class_ap) if multilabel else (accuracy, class_f1)

    def score(prediction, target):
        return float(overall(prediction, target, np.ones((1, len(target))))[0, 0])

    unique_b, b_from_a = unique_part(a, b, seed)
    unique_a, a_from_b = unique_part(b, a, seed)
    inputs = {"A": a, "B": b, "joined": joined, "unique_A": unique_a, "unique_B": unique_b}
    models = {name: fit_ridge(x["train"], y["train"], score, seed=seed) for name, x in inputs.items()}
    predictions = {name: {s: m.predict(inputs[name][s]) for s in EVAL_SPLITS} for name, m in models.items()}

    result = {
        "metric": "mAP" if multilabel else "accuracy",
        "class_metric": "average precision" if multilabel else "F1",
        "tiles": {s: len(labels[s]) for s in SPLITS},
        "scores": {name: {"alpha": models[name].alpha, **{s: 100 * score(p[s], y[s]) for s in EVAL_SPLITS}}
                   for name, p in predictions.items()},
        "r2": {"A_from_B": a_from_b, "B_from_A": b_from_a},
        "differences": {}, "overlap": {}, "classes": [],
    }
    for name, (first, second) in {"B - A": ("A", "B"), "joined - A": ("A", "joined"), "joined - B": ("B", "joined")}.items():
        result["differences"][name] = {}
        for s in EVAL_SPLITS:
            d = bootstrap_difference(overall, predictions[first][s], predictions[second][s], y[s], resamples, seed)
            result["differences"][name][s] = {k: float(v[0]) for k, v in d.items()}

    for s in EVAL_SPLITS:
        if multilabel:
            pa, pb = (predictions[m][s] >= best_threshold(models[m]) for m in ("A", "B"))
            truth = y[s] == 1
            at_stake = truth | pa | pb  # leave out the many pairs that are trivially negative
            result["overlap"][s] = error_overlap((pa == truth)[at_stake], (pb == truth)[at_stake])
        else:
            result["overlap"][s] = error_overlap(*(predictions[m][s].argmax(axis=1) == labels[s] for m in ("A", "B")))

    differences = {s: bootstrap_difference(per_class, predictions["A"][s], predictions["B"][s], y[s], resamples, seed)
                   for s in EVAL_SPLITS}
    owners = class_owner(differences["valid"], differences["test"]["diff"])
    class_scores = {(m, s): 100 * per_class(predictions[m][s], y[s], np.ones((1, len(y[s]))))[0]
                    for m in ("A", "B", "joined") for s in EVAL_SPLITS}
    for c in range(n_classes):
        row = {"class": c, "owner": owners[c]}
        for s in EVAL_SPLITS:
            row[s] = {"positives": int(y[s][:, c].sum()), **{m: float(class_scores[m, s][c]) for m in ("A", "B", "joined")},
                      **{k: float(v[c]) for k, v in differences[s].items()}}
        result["classes"].append(row)
    return result


def to_markdown(task: str, names, r: dict) -> str:
    a, b = names
    lines = [f"## {task}", "", f"A = {a}, B = {b}. Ridge probe, {r['metric']} in %.", ""]
    lines += ["| Features | valid | test | alpha |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['valid']:.2f} | {v['test']:.2f} | {v['alpha']:g} |" for k, v in r["scores"].items()]
    lines += ["", "| Difference in points | valid [95%] | test [95%] |", "|---|---|---|"]
    interval = lambda d: f"{d['diff']:+.1f} [{d['low']:+.1f}, {d['high']:+.1f}]"  # noqa: E731
    lines += [f"| {k} | {interval(v['valid'])} | {interval(v['test'])} |" for k, v in r["differences"].items()]
    lines += ["", "| R² | valid | test |", "|---|---|---|"]
    lines += [f"| {k} | {v['valid']:.3f} | {v['test']:.3f} |" for k, v in r["r2"].items()]
    lines += ["", "| Right (%) | both | only A | only B | neither |", "|---|---|---|---|---|"]
    lines += [f"| {s} | " + " | ".join(f"{v:.1f}" for v in r["overlap"][s].values()) + " |" for s in EVAL_SPLITS]
    lines += ["", f"Per class, {r['class_metric']} in %:", "",
              "| Class | n valid | A | B | joined | B - A [95%] | n test | A | B | joined | B - A [95%] | Owner |",
              "|" + "---|" * 12]
    for row in r["classes"]:
        cells = [str(row["class"])]
        for s in EVAL_SPLITS:
            v = row[s]
            cells += [str(v["positives"]), f"{v['A']:.1f}", f"{v['B']:.1f}", f"{v['joined']:.1f}", interval(v)]
        lines.append("| " + " | ".join(cells + [row["owner"]]) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    args = parse_args(argv)
    sides = [[{s: load_features(folder / f"{s}.npz") for s in SPLITS} for folder in folders]
             for folders in (args.features_a, args.features_b)]
    result = diagnose(sides, args.resamples, args.seed)
    result = {"task": args.task, "names": list(args.names),
              "features": [[str(f) for f in folders] for folders in (args.features_a, args.features_b)], "seed": args.seed, **result}
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.task}-{args.names[0]}+{args.names[1]}"
    (args.out / f"{stem}.json").write_text(json.dumps(result, indent=2))
    table = to_markdown(args.task, args.names, result)
    (args.out / f"{stem}.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
