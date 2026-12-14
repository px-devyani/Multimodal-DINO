"""Download individual GEO-Bench tasks (one zip each) instead of the full benchmark.

Files come from the Hugging Face dataset recursix/geo-bench-1.0 (the source used by
`geobench-download`) and are unpacked to <root>/<benchmark>/<task>, where geobench looks for them.

Example:
    python benchmarking/scripts/download_task.py m-eurosat
    python benchmarking/scripts/download_task.py m-NeonTree --benchmark segmentation_v1.0
"""

import argparse
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "recursix/geo-bench-1.0"


def repo_file(benchmark: str, task: str) -> str:
    return f"{benchmark}/{task}.zip"


def download_task(task: str, benchmark: str, root: Path) -> Path:
    """Download and unpack one task; skip if already unpacked. Returns the task directory."""
    root = Path(root)
    task_dir = root / benchmark / task
    if (task_dir / "task_specs.pkl").is_file():
        print(f"{task}: already present at {task_dir}")
        return task_dir

    print(f"{task}: downloading {repo_file(benchmark, task)} ...")
    zip_path = Path(
        hf_hub_download(repo_id=REPO_ID, filename=repo_file(benchmark, task), repo_type="dataset", local_dir=root)
    )
    print(f"{task}: unpacking to {task_dir.parent}")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(task_dir.parent)  # zipfile drops absolute paths and ".." components
    zip_path.unlink()
    return task_dir


def main(argv=None):
    from geobench.config import GEO_BENCH_DIR

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tasks", nargs="+", help="task names, e.g. m-eurosat")
    p.add_argument("--benchmark", default="classification_v1.0")
    p.add_argument("--root", type=Path, default=GEO_BENCH_DIR, help="defaults to $GEO_BENCH_DIR")
    args = p.parse_args(argv)
    for task in args.tasks:
        download_task(task, args.benchmark, args.root)


if __name__ == "__main__":
    main()
