import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def dl():
    spec = importlib.util.spec_from_file_location("download_task", ROOT / "benchmarking" / "scripts" / "download_task.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_repo_file_for_task(dl):
    assert dl.repo_file("classification_v1.0", "m-eurosat") == "classification_v1.0/m-eurosat.zip"


def test_download_extracts_zip_and_removes_it(dl, tmp_path, monkeypatch):
    def fake_hf_download(repo_id, filename, repo_type, local_dir):
        assert repo_id == "recursix/geo-bench-1.0" and repo_type == "dataset"
        zpath = Path(local_dir) / filename
        zpath.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath, "w") as z:
            z.writestr("m-eurosat/task_specs.pkl", b"x")
        return str(zpath)

    monkeypatch.setattr(dl, "hf_hub_download", fake_hf_download)
    task_dir = dl.download_task("m-eurosat", "classification_v1.0", tmp_path)

    assert task_dir == tmp_path / "classification_v1.0" / "m-eurosat"
    assert (task_dir / "task_specs.pkl").is_file()
    assert not (tmp_path / "classification_v1.0" / "m-eurosat.zip").exists()


def test_download_skips_existing_task(dl, tmp_path, monkeypatch):
    (tmp_path / "classification_v1.0" / "m-eurosat").mkdir(parents=True)
    (tmp_path / "classification_v1.0" / "m-eurosat" / "task_specs.pkl").write_bytes(b"x")

    def fail(**kwargs):
        raise AssertionError("should not download")

    monkeypatch.setattr(dl, "hf_hub_download", fail)
    dl.download_task("m-eurosat", "classification_v1.0", tmp_path)


def test_paper_keys_match_hosted_task_names():
    from benchmarking.paper_results import PAPER_VITL_SAT

    # zip names in recursix/geo-bench-1.0 (listed 2026-12-10)
    hosted = {
        "m-bigearthnet", "m-brick-kiln", "m-eurosat", "m-forestnet", "m-pv4ger", "m-so2sat",
        "m-NeonTree", "m-SA-crop-type", "m-cashew-plant", "m-chesapeake", "m-nz-cattle", "m-pv4ger-seg",
    }
    assert set(PAPER_VITL_SAT) == hosted
