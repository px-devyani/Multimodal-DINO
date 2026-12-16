"""Experiment tracking with MLflow in a local SQLite store.

    <repo>/mlflow.db      runs, their settings and their numbers per step
    <repo>/mlartifacts/   files attached to runs (e.g. config.json)

Look at the runs with:  mlflow ui --backend-store-uri sqlite:///mlflow.db

A training run keeps the id of its MLflow run in <out>/mlflow_run_id.txt, so that a resumed training
run continues the same MLflow run. MLflow is imported only when a run is started, so untracked runs
do not need it.
"""

import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
RUN_ID_FILE = "mlflow_run_id.txt"


class NullTracker:
    """Stands in for Tracker when a run is not tracked: the same calls, doing nothing."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def log_params(self, params: dict) -> None:
        pass

    def log_metrics(self, values: dict, step: int, prefix: str = "") -> None:
        pass

    def log_file(self, path: Path) -> None:
        pass


class Tracker(NullTracker):
    """One MLflow run. Used as a context manager, it marks the run FINISHED, or FAILED on an error."""

    def __init__(self, client, run_id: str):
        self.client = client
        self.run_id = run_id

    def __exit__(self, exc_type, exc, traceback):
        self.client.set_terminated(self.run_id, "FINISHED" if exc_type is None else "FAILED")
        return False

    def log_params(self, params: dict) -> None:
        from mlflow.entities import Param

        self.client.log_batch(self.run_id, params=[Param(name, str(value)) for name, value in params.items()])

    def log_metrics(self, values: dict, step: int, prefix: str = "") -> None:
        from mlflow.entities import Metric

        now = int(time.time() * 1000)
        metrics = [Metric(prefix + name, float(value), now, step) for name, value in values.items()]
        self.client.log_batch(self.run_id, metrics=metrics)

    def log_file(self, path: Path) -> None:
        self.client.log_artifact(self.run_id, str(path))


def _git_commit() -> str | None:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _artifact_folder(uri: str) -> str | None:
    """For a SQLite store: a folder next to the database. MLflow's own default is ./mlartifacts in
    whatever directory the script was started from. Other stores keep their default."""
    prefix = "sqlite:///"
    if not uri.startswith(prefix):
        return None
    return str(Path(uri[len(prefix) :]).resolve().parent / "mlartifacts")


def start_run(experiment: str, run_name: str, out: Path, uri: str | None = None, resume: bool = False) -> Tracker:
    """Start an MLflow run for the training run in folder `out`.

    With resume=True, and if `out` already holds a run id, that MLflow run is continued instead.
    """
    from mlflow.tracking import MlflowClient

    uri = uri or DEFAULT_URI
    client = MlflowClient(tracking_uri=uri)
    id_file = Path(out) / RUN_ID_FILE

    if resume and id_file.is_file():
        run_id = id_file.read_text().strip()
        client.update_run(run_id, status="RUNNING")
        return Tracker(client, run_id)

    found = client.get_experiment_by_name(experiment)
    if found is None:
        experiment_id = client.create_experiment(experiment, artifact_location=_artifact_folder(uri))
    else:
        experiment_id = found.experiment_id

    tags = {"out": str(out)}
    commit = _git_commit()
    if commit:
        tags["mlflow.source.git.commit"] = commit  # MLflow's own tag name; the UI shows it as the version
    run = client.create_run(experiment_id, run_name=run_name, tags=tags)
    id_file.write_text(run.info.run_id)
    return Tracker(client, run.info.run_id)
