import subprocess
import sys
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from finetuning.tracking import RUN_ID_FILE, NullTracker, start_run


@pytest.fixture
def uri(tmp_path):
    return f"sqlite:///{tmp_path / 'mlflow.db'}"


def only_run(uri, experiment="exp"):
    client = MlflowClient(tracking_uri=uri)
    runs = client.search_runs([client.get_experiment_by_name(experiment).experiment_id])
    assert len(runs) == 1
    return client, runs[0]


def test_a_run_holds_settings_numbers_per_step_and_files(uri, tmp_path):
    out = tmp_path / "run_a"
    out.mkdir()
    (out / "config.json").write_text("{}")

    with start_run("exp", "run_a", out, uri=uri) as tracker:
        tracker.log_params({"steps": 3, "weights": None, "lr": 2e-4})
        tracker.log_metrics({"loss": 1.5, "lr": 0.1}, step=1)
        tracker.log_metrics({"loss": 1.0, "lr": 0.2}, step=2)
        tracker.log_metrics({"loss": 0.7}, step=2, prefix="holdout/")
        tracker.log_file(out / "config.json")

    client, run = only_run(uri)
    assert run.info.run_name == "run_a" and run.info.status == "FINISHED"
    assert run.data.params == {"steps": "3", "weights": "None", "lr": "0.0002"}
    assert run.data.tags["out"] == str(out)
    assert len(run.data.tags["mlflow.source.git.commit"]) == 40  # the tests run inside the git repository
    history = client.get_metric_history(run.info.run_id, "loss")
    assert [(m.step, m.value) for m in history] == [(1, 1.5), (2, 1.0)]
    assert [(m.step, m.value) for m in client.get_metric_history(run.info.run_id, "holdout/loss")] == [(2, 0.7)]
    assert [f.path for f in client.list_artifacts(run.info.run_id)] == ["config.json"]
    # Attached files are stored next to the database, not in the working directory.
    assert (tmp_path / "mlartifacts").is_dir()


def test_resume_continues_the_same_run(uri, tmp_path):
    out = tmp_path / "run_a"
    out.mkdir()
    with start_run("exp", "run_a", out, uri=uri) as tracker:
        tracker.log_metrics({"loss": 1.5}, step=1)
    first_id = (out / RUN_ID_FILE).read_text()

    with start_run("exp", "run_a", out, uri=uri, resume=True) as tracker:
        tracker.log_metrics({"loss": 1.0}, step=2)

    client, run = only_run(uri)
    assert run.info.run_id == first_id and run.info.status == "FINISHED"
    assert [m.step for m in client.get_metric_history(first_id, "loss")] == [1, 2]


def test_without_resume_the_same_folder_gets_a_new_run(uri, tmp_path):
    out = tmp_path / "run_a"
    out.mkdir()
    for _ in range(2):
        with start_run("exp", "run_a", out, uri=uri):
            pass

    client = MlflowClient(tracking_uri=uri)
    runs = client.search_runs([client.get_experiment_by_name("exp").experiment_id])
    assert len(runs) == 2
    assert (out / RUN_ID_FILE).read_text() == runs[0].info.run_id  # search_runs lists the newest first


def test_an_error_marks_the_run_as_failed(uri, tmp_path):
    with pytest.raises(RuntimeError, match="boom"):
        with start_run("exp", "run_a", tmp_path, uri=uri):
            raise RuntimeError("boom")

    assert only_run(uri)[1].info.status == "FAILED"


def test_null_tracker_accepts_the_same_calls_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with NullTracker() as tracker:
        tracker.log_params({"steps": 3})
        tracker.log_metrics({"loss": 1.0}, step=1, prefix="holdout/")
        tracker.log_file(tmp_path / "missing.json")

    assert list(tmp_path.iterdir()) == []


def test_importing_the_module_does_not_import_mlflow():
    code = "import sys, finetuning.tracking; print('mlflow' in sys.modules)"
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"
