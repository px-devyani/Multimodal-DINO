import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


@pytest.fixture
def dl():
    spec = importlib.util.spec_from_file_location(
        "download_mmearth", ROOT / "finetuning" / "scripts" / "download_mmearth.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeResponse:
    def __init__(self, status, body, total):
        self.status = status
        self.headers = {"Content-Length": str(total)}
        self._body = body
        self._pos = 0

    def read(self, n=-1):
        end = len(self._body) if n < 0 else self._pos + n
        out = self._body[self._pos:end]
        self._pos += len(out)
        return out

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeServer:
    """Stands in for urlopen: serves one payload, honours HEAD and `Range: bytes=N-`."""

    def __init__(self, payload, honour_range=True, truncate_to=None):
        self.payload = payload
        self.honour_range = honour_range
        self.truncate_to = truncate_to  # simulate a connection that drops early
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        total = len(self.payload)
        if request.get_method() == "HEAD":
            return FakeResponse(200, b"", total)
        rng = request.get_header("Range")
        if rng and self.honour_range:
            start = int(rng.removeprefix("bytes=").rstrip("-"))
            return FakeResponse(206, self.payload[start:], total)
        return FakeResponse(200, self.payload[: self.truncate_to], total)

    def gets(self):
        return [r for r in self.requests if r.get_method() == "GET"]


PAYLOAD = bytes(range(256)) * 40  # 10240 bytes


def test_file_url(dl):
    assert dl.file_url("data_100k_v001.h5") == "https://sid.erda.dk/share_redirect/CoaUojVXzu/data_100k_v001.h5"
    assert "data_100k_v001.h5" in dl.FILES and "data_100k_v001_band_stats.json" in dl.FILES
    assert len(dl.FILES) == 5


def test_fresh_download_writes_file_and_removes_part(dl, tmp_path, monkeypatch):
    server = FakeServer(PAYLOAD)
    monkeypatch.setattr(dl, "urlopen", server)

    path = dl.download_file("data_100k_v001.h5", tmp_path, chunk_size=1000)

    assert path == tmp_path / "data_100k_v001.h5"
    assert path.read_bytes() == PAYLOAD
    assert not (tmp_path / "data_100k_v001.h5.part").exists()
    assert server.gets()[0].get_header("Range") is None


def test_complete_file_is_skipped(dl, tmp_path, monkeypatch):
    (tmp_path / "data_100k_v001.h5").write_bytes(PAYLOAD)
    server = FakeServer(PAYLOAD)
    monkeypatch.setattr(dl, "urlopen", server)

    dl.download_file("data_100k_v001.h5", tmp_path)

    assert server.gets() == []  # only the HEAD size check


def test_resume_requests_the_missing_range(dl, tmp_path, monkeypatch):
    (tmp_path / "data_100k_v001.h5.part").write_bytes(PAYLOAD[:3000])
    server = FakeServer(PAYLOAD)
    monkeypatch.setattr(dl, "urlopen", server)

    path = dl.download_file("data_100k_v001.h5", tmp_path, chunk_size=1000)

    assert server.gets()[0].get_header("Range") == "bytes=3000-"
    assert path.read_bytes() == PAYLOAD


def test_resume_restarts_when_server_ignores_range(dl, tmp_path, monkeypatch):
    (tmp_path / "data_100k_v001.h5.part").write_bytes(b"x" * 3000)
    monkeypatch.setattr(dl, "urlopen", FakeServer(PAYLOAD, honour_range=False))

    path = dl.download_file("data_100k_v001.h5", tmp_path, chunk_size=1000)

    assert path.read_bytes() == PAYLOAD


def test_max_bytes_stops_early_and_keeps_part(dl, tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "urlopen", FakeServer(PAYLOAD))

    path = dl.download_file("data_100k_v001.h5", tmp_path, max_bytes=2500, chunk_size=1000)

    assert path == tmp_path / "data_100k_v001.h5.part"
    assert path.read_bytes() == PAYLOAD[:2500]
    assert not (tmp_path / "data_100k_v001.h5").exists()


def test_incomplete_download_raises_and_keeps_part(dl, tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "urlopen", FakeServer(PAYLOAD, truncate_to=4000))

    with pytest.raises(IOError, match="incomplete"):
        dl.download_file("data_100k_v001.h5", tmp_path, chunk_size=1000)

    assert (tmp_path / "data_100k_v001.h5.part").stat().st_size == 4000
    assert not (tmp_path / "data_100k_v001.h5").exists()


def test_main_downloads_selected_files_into_dataset_folder(dl, tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "urlopen", FakeServer(PAYLOAD))

    dl.main(["--root", str(tmp_path), "--files", "data_100k_v001_band_stats.json", "LICENSE-data"])

    folder = tmp_path / "data_100k_v001"
    assert sorted(p.name for p in folder.iterdir()) == ["LICENSE-data", "data_100k_v001_band_stats.json"]


@pytest.mark.skipif(os.environ.get("MMEARTH_NETWORK_TEST") != "1", reason="set MMEARTH_NETWORK_TEST=1 to hit sid.erda.dk")
def test_real_server_small_file_and_first_megabyte_of_h5(dl, tmp_path):
    stats = dl.download_file("data_100k_v001_band_stats.json", tmp_path)
    assert isinstance(json.loads(stats.read_text()), dict)

    part = dl.download_file("data_100k_v001.h5", tmp_path, max_bytes=1 << 20)
    assert part.name == "data_100k_v001.h5.part"
    assert part.stat().st_size == 1 << 20
    assert part.read_bytes()[:8] == HDF5_SIGNATURE
