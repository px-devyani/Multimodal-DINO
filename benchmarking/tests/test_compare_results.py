import csv
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

BASE = "plain-fixedrgb"
TUNED = "run-teacher-step2000"
OLD_FIELDS = ["task", "features", "method", "hparam", "val_acc_pct", "test_acc_pct", "paper_vitl_sat"]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "benchmarking" / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare_results = load_script("compare_results")
evaluate = load_script("evaluate")


def row(task, features, method, test, seed=0, val=50.0, hparam=1):
    return {"task": task, "features": features, "method": method, "hparam": hparam,
            "val_acc_pct": val, "test_acc_pct": test, "paper_vitl_sat": "", "seed": seed}


def test_pairs_baseline_and_finetuned_and_gives_the_delta_in_points():
    rows = [row("m-eurosat", BASE, "knn", 87.4), row("m-eurosat", TUNED, "knn", 88.9)]
    (line,) = compare_results.compare(rows, baseline=BASE, finetuned=TUNED)
    assert (line["task"], line["method"]) == ("m-eurosat", "knn")
    assert line["baseline"]["mean"] == pytest.approx(87.4)
    assert line["finetuned"]["mean"] == pytest.approx(88.9)
    assert line["delta"] == pytest.approx(1.5)


def test_linear_probe_seeds_are_averaged_with_sample_std():
    rows = [row("m-eurosat", BASE, "linear", t, seed=s) for s, t in enumerate([95.0, 96.0, 97.0])]
    rows += [row("m-eurosat", TUNED, "linear", t, seed=s) for s, t in enumerate([97.0, 97.0, 97.0])]
    (line,) = compare_results.compare(rows, baseline=BASE, finetuned=TUNED)
    assert line["baseline"] == pytest.approx({"mean": 96.0, "std": 1.0, "n": 3})
    assert line["finetuned"] == pytest.approx({"mean": 97.0, "std": 0.0, "n": 3})
    assert line["delta"] == pytest.approx(1.0)


def test_a_task_with_one_side_missing_is_kept_with_that_side_empty():
    rows = [row("m-so2sat", BASE, "knn", 45.0)]
    (line,) = compare_results.compare(rows, baseline=BASE, finetuned=TUNED)
    assert line["baseline"]["mean"] == pytest.approx(45.0)
    assert line["finetuned"] is None
    assert line["delta"] is None


def test_a_repeated_row_counts_once_and_the_last_one_wins(tmp_path):
    summary = tmp_path / "summary.csv"
    evaluate.append_summary(summary, [row("m-eurosat", BASE, "knn", 10.0)])
    evaluate.append_summary(summary, [row("m-eurosat", BASE, "knn", 87.4)])
    (line,) = compare_results.compare(compare_results.load_summary(summary), baseline=BASE, finetuned=TUNED)
    assert line["baseline"] == pytest.approx({"mean": 87.4, "std": 0.0, "n": 1})


def test_reference_column_is_filled_when_asked_for():
    rows = [row("m-eurosat", BASE, "knn", 87.4), row("m-eurosat", "percentile", "knn", 88.8)]
    (line,) = compare_results.compare(rows, baseline=BASE, finetuned=TUNED, reference="percentile")
    assert line["reference"]["mean"] == pytest.approx(88.8)


def test_rows_follow_the_task_order_given_then_knn_before_linear():
    rows = [row(t, BASE, m, 1.0) for t in ("m-eurosat", "m-so2sat") for m in ("linear", "knn")]
    rows.append(row("m-pv4ger", BASE, "knn", 1.0))  # not asked for
    table = compare_results.compare(rows, baseline=BASE, finetuned=TUNED, tasks=["m-so2sat", "m-eurosat"])
    assert [(r["task"], r["method"]) for r in table] == [
        ("m-so2sat", "knn"), ("m-so2sat", "linear"), ("m-eurosat", "knn"), ("m-eurosat", "linear")]


def test_markdown_has_one_line_per_task_and_method_with_mean_std_and_signed_delta():
    rows = [row("m-eurosat", BASE, "linear", t, seed=s) for s, t in enumerate([95.0, 96.0, 97.0])]
    rows += [row("m-eurosat", TUNED, "linear", 97.5, seed=s) for s in range(3)]
    rows += [row("m-eurosat", BASE, "knn", 87.4)]
    text = compare_results.to_markdown(compare_results.compare(rows, baseline=BASE, finetuned=TUNED))
    lines = text.strip().splitlines()
    assert len(lines) == 2 + 2  # header, separator, knn, linear
    assert "| m-eurosat | linear | 96.00 ± 1.00 (3 seeds) | 97.50 ± 0.00 (3 seeds) | +1.50 |" in text
    assert "| m-eurosat | knn | 87.40 | – | – |" in text


def test_summary_written_before_the_seed_column_is_read_as_seed_0(tmp_path):
    summary = tmp_path / "summary.csv"
    with summary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OLD_FIELDS)
        writer.writeheader()
        writer.writerow({k: v for k, v in row("m-eurosat", BASE, "knn", 87.4).items() if k in OLD_FIELDS})
    (loaded,) = compare_results.load_summary(summary)
    assert loaded["seed"] == 0
    assert loaded["test_acc_pct"] == pytest.approx(87.4)


def test_append_summary_adds_the_seed_column_to_an_old_file_and_keeps_its_rows(tmp_path):
    summary = tmp_path / "summary.csv"
    with summary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OLD_FIELDS)
        writer.writeheader()
        writer.writerow({k: v for k, v in row("m-eurosat", BASE, "knn", 87.4).items() if k in OLD_FIELDS})

    evaluate.append_summary(summary, [row("m-eurosat", BASE, "linear", 95.3, seed=2)])

    with summary.open(newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == evaluate.SUMMARY_FIELDS
        old, new = list(reader)
    assert (old["method"], old["test_acc_pct"], old["seed"]) == ("knn", "87.4", "0")
    assert (new["method"], new["test_acc_pct"], new["seed"]) == ("linear", "95.3", "2")


def test_each_seed_gets_its_own_json_and_seed_0_keeps_the_old_name():
    assert evaluate.result_name("feats", 0) == "feats.json"
    assert evaluate.result_name("feats", 2) == "feats-seed2.json"


def test_skip_knn_is_off_by_default():
    assert evaluate.parse_args(["--task", "t", "--features", "f"]).skip_knn is False
    assert evaluate.parse_args(["--task", "t", "--features", "f", "--skip-knn"]).skip_knn is True


# --- metric column (multi-label tasks) ------------------------------------

SEED_FIELDS = OLD_FIELDS + ["seed"]


def test_summary_written_before_the_metric_column_is_read_as_accuracy(tmp_path):
    summary = tmp_path / "summary.csv"
    with summary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SEED_FIELDS)
        writer.writeheader()
        writer.writerow(row("m-eurosat", BASE, "knn", 87.4))
    (loaded,) = compare_results.load_summary(summary)
    assert loaded["metric"] == "accuracy"


def test_append_summary_adds_the_metric_column_to_a_file_that_has_seeds(tmp_path):
    summary = tmp_path / "summary.csv"
    with summary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SEED_FIELDS)
        writer.writeheader()
        writer.writerow(row("m-eurosat", BASE, "linear", 95.3, seed=2))

    evaluate.append_summary(summary, [{**row("m-bigearthnet", BASE, "knn", 60.0), "metric": "micro_f1"}])

    with summary.open(newline="") as f:
        old, new = list(csv.DictReader(f))
    assert (old["seed"], old["metric"]) == ("2", "accuracy")
    assert (new["task"], new["metric"]) == ("m-bigearthnet", "micro_f1")


def test_each_metric_of_a_task_gets_its_own_line():
    rows = []
    for tag, f1, ap in ((BASE, 60.0, 70.0), (TUNED, 62.0, 75.0)):
        rows.append({**row("m-bigearthnet", tag, "knn", f1), "metric": "micro_f1"})
        rows.append({**row("m-bigearthnet", tag, "knn", ap), "metric": "map"})
    table = compare_results.compare(rows, baseline=BASE, finetuned=TUNED)
    assert [(r["method"], r["metric"], r["delta"]) for r in table] == [
        ("knn", "micro_f1", pytest.approx(2.0)), ("knn", "map", pytest.approx(5.0))]


def test_markdown_gets_a_metric_column_only_when_a_task_is_not_scored_by_accuracy():
    rows = [row("m-eurosat", BASE, "knn", 87.4), {**row("m-bigearthnet", BASE, "knn", 60.0), "metric": "micro_f1"}]
    text = compare_results.to_markdown(compare_results.compare(rows, baseline=BASE, finetuned=TUNED))
    assert "| Task | Method | Metric | Baseline | Finetuned | Delta (points) |" in text
    assert "| m-eurosat | knn | accuracy | 87.40 | – | – |" in text
    assert "| m-bigearthnet | knn | micro_f1 | 60.00 | – | – |" in text
