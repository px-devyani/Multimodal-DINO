"""Compare two sets of features (baseline and finetuned) on the probe results in results/summary.csv.

One line per task and method (kNN, linear probe): test accuracy of each side and the difference in points.
Linear-probe rows from several seeds are shown as mean ± sample std; the difference is between the means.
A feature set is named by its tag, the directory name under features/<task>/ (the `features` column).

Example:
    python benchmarking/scripts/compare_results.py \
        --baseline dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb \
        --finetuned lora3-rgbfrozen-nodrop-anchor-teacher-step2000 \
        --tasks m-eurosat m-brick-kiln m-so2sat --out docs/results/s2-baseline-vs-finetuned.md
"""

import argparse
import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("knn", "linear")


def load_summary(path: Path) -> list[dict]:
    """Rows of summary.csv with numbers parsed. Files written before the seed column read as seed 0."""
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["seed"] = int(r.get("seed") or 0)
        r["test_acc_pct"] = float(r["test_acc_pct"])
        r["val_acc_pct"] = float(r["val_acc_pct"])
    return rows


def _score(rows: list[dict], task: str, tag: str, method: str) -> dict | None:
    """Mean, sample std and number of seeds of the test accuracy, or None if there is no such run."""
    by_seed = {}
    for r in rows:
        if (r["task"], r["features"], r["method"]) == (task, tag, method):
            by_seed[r["seed"]] = r["test_acc_pct"]  # summary.csv is append-only: the last run of a seed wins
    if not by_seed:
        return None
    values = list(by_seed.values())
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": statistics.mean(values), "std": std, "n": len(values)}


def compare(rows, baseline: str, finetuned: str, reference: str | None = None, tasks=None) -> list[dict]:
    """One dict per task and method that has a result for any of the tags."""
    tags = [t for t in (baseline, finetuned, reference) if t]
    if tasks is None:
        tasks = list(dict.fromkeys(r["task"] for r in rows if r["features"] in tags))
    table = []
    for task in tasks:
        for method in METHODS:
            base = _score(rows, task, baseline, method)
            tuned = _score(rows, task, finetuned, method)
            ref = _score(rows, task, reference, method) if reference else None
            if base is None and tuned is None and ref is None:
                continue
            delta = tuned["mean"] - base["mean"] if base and tuned else None
            table.append({"task": task, "method": method, "baseline": base, "finetuned": tuned,
                          "reference": ref, "delta": delta})
    return table


def _cell(score: dict | None) -> str:
    if score is None:
        return "–"
    if score["n"] == 1:
        return f"{score['mean']:.2f}"
    return f"{score['mean']:.2f} ± {score['std']:.2f} ({score['n']} seeds)"


def to_markdown(table: list[dict], reference_name: str | None = None) -> str:
    header = ["Task", "Method", "Baseline", "Finetuned", "Delta (points)"]
    if reference_name:
        header.append(reference_name)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in table:
        delta = "–" if r["delta"] is None else f"{r['delta']:+.2f}"
        cells = [r["task"], r["method"], _cell(r["baseline"]), _cell(r["finetuned"]), delta]
        if reference_name:
            cells.append(_cell(r["reference"]))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", type=Path, default=ROOT / "results" / "summary.csv")
    p.add_argument("--baseline", required=True, help="feature tag of the original weights")
    p.add_argument("--finetuned", required=True, help="feature tag of the finetuned weights")
    p.add_argument("--reference", help="optional third feature tag, shown as an extra column")
    p.add_argument("--reference-name", default="Reference", help="column title for --reference")
    p.add_argument("--tasks", nargs="+", help="tasks and their order (default: all with a result)")
    p.add_argument("--out", type=Path, help="write the table here as well as printing it")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    table = compare(load_summary(args.summary), args.baseline, args.finetuned, args.reference, args.tasks)
    text = to_markdown(table, args.reference_name if args.reference else None)
    print(text, end="")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
