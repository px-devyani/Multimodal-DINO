"""Download the MMEarth100k pretraining dataset (48 GB) from the authors' server.

Files go to <root>/data_100k_v001/: one HDF5 file with all the data, three JSON files (band stats, splits,
tile info) and the data licence (CC BY 4.0). Source: https://github.com/vishalned/MMEarth-data

The download resumes. Each file is written to "<name>.part" and renamed once its size matches the server's, so
an interrupted run can simply be started again. Complete files are skipped. Standard library only.

Example:
    python finetuning/scripts/download_mmearth.py                       # everything, into data/mmearth
    python finetuning/scripts/download_mmearth.py --root /workspace/mmearth
    python finetuning/scripts/download_mmearth.py --files data_100k_v001.h5 --max-bytes 1000000   # quick check
"""

import argparse
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]

BASE_URL = "https://sid.erda.dk/share_redirect/CoaUojVXzu"
NAME = "data_100k_v001"
FILES = (
    f"{NAME}_band_stats.json",
    f"{NAME}_splits.json",
    f"{NAME}_tile_info.json",
    f"{NAME}.h5",
    "LICENSE-data",
)
TIMEOUT = 60  # seconds without data before the connection is given up


def file_url(filename: str) -> str:
    return f"{BASE_URL}/{filename}"


def remote_size(url: str) -> int:
    with urlopen(Request(url, method="HEAD"), timeout=TIMEOUT) as response:
        return int(response.headers["Content-Length"])


def download_file(filename: str, dest_dir: Path, max_bytes: int | None = None, chunk_size: int = 1 << 20) -> Path:
    """Download one file into dest_dir, resuming a previous "<name>.part" if there is one.

    max_bytes stops after that many bytes in this call and leaves the ".part" file (for a quick check).
    Returns the finished file, or the ".part" file if max_bytes stopped it early.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    part = dest_dir / (filename + ".part")
    url = file_url(filename)
    total = remote_size(url)

    if dest.is_file():
        if dest.stat().st_size == total:
            print(f"{filename}: already complete ({total:,} bytes)")
            return dest
        raise IOError(f"{dest} has {dest.stat().st_size:,} bytes but the server has {total:,}; delete it and rerun")

    start = part.stat().st_size if part.is_file() else 0
    if start > total:
        raise IOError(f"{part} is larger than the server's file; delete it and rerun")

    stopped_early = False
    if start < total:
        request = Request(url)
        if start:
            request.add_header("Range", f"bytes={start}-")
        with urlopen(request, timeout=TIMEOUT) as response:
            if start and response.status != 206:
                start = 0  # the server sent the whole file again, so start over
            print(f"{filename}: downloading {total:,} bytes" + (f", resuming at {start:,}" if start else ""))
            done, fetched, last_percent = start, 0, -1
            with open(part, "ab" if start else "wb") as f:
                while True:
                    want = chunk_size if max_bytes is None else min(chunk_size, max_bytes - fetched)
                    if want <= 0:
                        stopped_early = True
                        break
                    block = response.read(want)
                    if not block:
                        break
                    f.write(block)
                    done += len(block)
                    fetched += len(block)
                    percent = done * 100 // total
                    if percent != last_percent:
                        print(f"{filename}: {percent}% ({done:,} / {total:,} bytes)", flush=True)
                        last_percent = percent

    size = part.stat().st_size
    if size == total:
        part.rename(dest)
        return dest
    if stopped_early:
        print(f"{filename}: stopped at --max-bytes, {size:,} bytes kept in {part.name}")
        return part
    raise IOError(f"{filename}: incomplete download ({size:,} of {total:,} bytes); rerun to resume")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=ROOT / "data" / "mmearth", help=f"files go to <root>/{NAME}/")
    p.add_argument("--files", nargs="+", choices=FILES, default=FILES, help="default: all five files")
    p.add_argument("--max-bytes", type=int, default=None, help="stop each file after this many bytes (quick check)")
    args = p.parse_args(argv)
    for filename in args.files:
        download_file(filename, args.root / NAME, max_bytes=args.max_bytes)


if __name__ == "__main__":
    main()
