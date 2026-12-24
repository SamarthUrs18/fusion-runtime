"""Speech models for apps: the downloader (progress, cancel, resume, checks) and the Models API."""
import asyncio
import hashlib
import threading
from pathlib import Path

import httpx
import pytest

from fusion_runtime_core.catalog import download as dl
from fusion_runtime_core.catalog.download import (
    DownloadCancelled,
    DownloadError,
    ModelAccessDenied,
    fetch_file,
    hf_file_url,
)
from fusion_runtime_core.catalog.entries import UnknownModelError
from fusion_runtime_core.contract import ModelNotFound
from fusion_runtime_core.models import Models, default_model_dir

BODY = bytes(range(256)) * 4096  # 1 MiB
SHA = hashlib.sha256(BODY).hexdigest()
URL = "https://huggingface.co/org/model/resolve/abc123/model.bin"


def hub(body=BODY, sha=SHA, honour_range=True, status=None, seen=None):
    """A fake Hugging Face: the resolve URL redirects to a file host, which serves (ranges of) the file."""
    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        if status is not None:
            return httpx.Response(status)
        if request.url.host == "huggingface.co":
            headers = {"location": "https://files.example/blob", "x-linked-size": str(len(body))}
            if sha:
                headers["x-linked-etag"] = f'"{sha}"'
            return httpx.Response(302, headers=headers)
        wanted = request.headers.get("range")
        if wanted and honour_range:
            start = int(wanted.split("=")[1].rstrip("-"))
            if start >= len(body):
                return httpx.Response(416)
            return httpx.Response(206, content=body[start:])
        return httpx.Response(200, content=body)
    return httpx.MockTransport(handle)


def test_the_resolve_url_names_the_pinned_revision(monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    assert hf_file_url("Systran/faster-whisper-small", "0d3d", "model.bin") == \
        "https://huggingface.co/Systran/faster-whisper-small/resolve/0d3d/model.bin"
    assert hf_file_url("org/m", None, "onnx/model.onnx").endswith("/resolve/main/onnx/model.onnx")
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.internal/")
    assert hf_file_url("org/m", "r", "a.bin") == "https://mirror.internal/org/m/resolve/r/a.bin"


def test_a_file_arrives_whole_with_its_progress_and_checksum(tmp_path):
    dest = tmp_path / "stt" / "model.bin"
    got = []
    fetch_file(URL, dest, size=len(BODY), on_bytes=got.append, transport=hub())
    assert dest.read_bytes() == BODY
    assert sum(got) == len(BODY)
    assert not dest.with_name("model.bin.part").exists()


def test_a_wrong_checksum_is_refused_and_nothing_is_kept(tmp_path):
    dest = tmp_path / "model.bin"
    with pytest.raises(DownloadError, match="checksum"):
        fetch_file(URL, dest, size=len(BODY), transport=hub(sha="0" * 64))
    assert not dest.exists() and not dest.with_name("model.bin.part").exists()


def test_a_stopped_download_resumes_where_it_stopped(tmp_path):
    dest = tmp_path / "model.bin"
    dest.with_name("model.bin.part").write_bytes(BODY[:300_000])
    seen, got = [], []
    fetch_file(URL, dest, size=len(BODY), on_bytes=got.append, transport=hub(seen=seen))
    assert dest.read_bytes() == BODY
    assert seen[-1].headers["range"] == "bytes=300000-"
    assert got[0] == 300_000 and sum(got) == len(BODY)  # what was on disk counts as done


def test_a_server_that_ignores_the_range_starts_the_file_over(tmp_path):
    dest = tmp_path / "model.bin"
    dest.with_name("model.bin.part").write_bytes(b"x" * 1000)
    fetch_file(URL, dest, size=len(BODY), transport=hub(honour_range=False))
    assert dest.read_bytes() == BODY


def test_a_complete_part_file_is_checked_and_put_in_place(tmp_path):
    dest = tmp_path / "model.bin"
    dest.with_name("model.bin.part").write_bytes(BODY)
    fetch_file(URL, dest, size=len(BODY), transport=hub())
    assert dest.read_bytes() == BODY


def test_cancelling_keeps_what_arrived_and_installs_nothing(tmp_path):
    dest = tmp_path / "model.bin"
    with pytest.raises(DownloadCancelled):
        fetch_file(URL, dest, size=len(BODY), cancelled=lambda: True, transport=hub())
    assert not dest.exists()


def test_a_short_file_is_an_error_and_the_part_stays_for_resuming(tmp_path):
    dest = tmp_path / "model.bin"
    with pytest.raises(DownloadError, match="expected"):
        fetch_file(URL, dest, size=len(BODY) + 10, transport=hub(sha=None))
    assert not dest.exists()
    assert dest.with_name("model.bin.part").stat().st_size == len(BODY)


def test_a_refused_download_says_to_set_the_token(tmp_path):
    with pytest.raises(ModelAccessDenied, match="HF_TOKEN"):
        fetch_file(URL, tmp_path / "m.bin", size=1, transport=hub(status=401))
    with pytest.raises(DownloadError, match="HTTP 500"):
        fetch_file(URL, tmp_path / "m.bin", size=1, transport=hub(status=500))


def test_the_token_goes_to_hugging_face_but_not_to_the_file_host(tmp_path):
    seen = []
    fetch_file(URL, tmp_path / "m.bin", size=len(BODY), token="hf_secret", transport=hub(seen=seen))
    assert seen[0].headers["authorization"] == "Bearer hf_secret"
    assert seen[-1].url.host == "files.example" and "authorization" not in seen[-1].headers


# ---- Models ------------------------------------------------------------------------------

def test_models_lists_only_speech_models_with_whether_each_is_downloaded(tmp_path):
    models = Models(tmp_path)
    listed = models.list()
    assert {m.stage for m in listed} == {"stt", "tts"}  # language models are the app's own brain
    assert {m.id for m in models.list("tts")} == {"kokoro-v1.0"}
    assert all(not m.installed and m.size_mb > 0 and m.license for m in listed)
    with pytest.raises(ValueError):
        models.list("llm")
    with pytest.raises(UnknownModelError, match="whisper-tiny.en"):
        models.get("qwen2.5-0.5b-q4")


def test_the_default_folder_is_the_one_fusion_runtime_uses(monkeypatch, tmp_path):
    monkeypatch.setenv("FUSION_MODEL_DIR", str(tmp_path / "m"))
    assert default_model_dir() == tmp_path / "m"
    assert Models().root == tmp_path / "m"
    monkeypatch.delenv("FUSION_MODEL_DIR")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert default_model_dir() == tmp_path / "cache" / "fusion-runtime" / "models"


def fill(root: Path, models: Models, model_id: str) -> None:
    entry = models._entry(model_id)
    for name, size in entry.files.items():
        path = root / entry.local_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0" * size)
    if entry.builds:
        (root / entry.local_dir / entry.builds).write_bytes(b"\0")


def test_opening_a_model_that_isnt_downloaded_says_how_to_get_it(tmp_path):
    models = Models(tmp_path)
    with pytest.raises(ModelNotFound, match=r"models.download\('whisper-tiny.en'\)"):
        models.stt("whisper-tiny.en")
    with pytest.raises(ValueError, match="is a stt model"):
        models.tts("whisper-tiny.en")


def test_an_opened_model_points_at_its_files(tmp_path):
    models = Models(tmp_path)
    fill(tmp_path, models, "whisper-tiny.en")
    stt = models.stt("whisper-tiny.en", language="en")
    assert stt.spec.model == str(tmp_path / "stt/tiny.en") and stt.spec.options == {"language": "en"}
    assert models.get("whisper-tiny.en").installed


def test_delete_removes_that_model_and_nothing_else(tmp_path):
    models = Models(tmp_path)
    fill(tmp_path, models, "whisper-tiny.en")
    fill(tmp_path, models, "kokoro-v1.0")
    (tmp_path / "stt" / "notes.txt").write_text("mine")
    (tmp_path / "stt/tiny.en/.cache").mkdir()
    models.delete("whisper-tiny.en")
    assert not (tmp_path / "stt/tiny.en").exists()
    assert (tmp_path / "stt/notes.txt").read_text() == "mine"
    assert models.get("kokoro-v1.0").installed
    models.delete("kokoro-v1.0")
    assert not (tmp_path / "tts").exists()
    models.delete("kokoro-v1.0")  # deleting twice is fine


def fake_pull(chunks=10, chunk=1000, gate: threading.Event = None, fail: Exception = None):
    def pull_files(entry, root, *, on_bytes=None, cancelled=None):
        for _ in range(chunks):
            if gate is not None:
                gate.wait(5)
            if cancelled():
                raise DownloadCancelled(f"{entry.id}: download cancelled")
            if fail is not None:
                raise fail
            on_bytes(chunk)
        fill(root, Models(root), entry.id)
    return pull_files


async def test_a_download_reports_progress_and_ends_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "pull_files", fake_pull())
    models = Models(tmp_path)
    reports = []
    download = models.download("whisper-tiny.en", on_progress=lambda done, total: reports.append((done, total)))
    assert models.download("whisper-tiny.en") is download  # one download per model at a time
    info = await download
    await asyncio.sleep(0)
    assert info.installed and download.done and download.progress == 1.0
    total = models._entry("whisper-tiny.en").total_bytes
    assert reports[-1] == (total, total)
    assert [d for d, _ in reports] == sorted(d for d, _ in reports)


async def test_cancel_stops_a_download_and_it_can_start_again(tmp_path, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(dl, "pull_files", fake_pull(gate=gate))
    models = Models(tmp_path)
    download = models.download("whisper-tiny.en")
    with pytest.raises(DownloadError, match="cancel it first"):
        models.delete("whisper-tiny.en")
    download.cancel()
    gate.set()
    with pytest.raises(DownloadCancelled):
        await download
    assert not models.get("whisper-tiny.en").installed
    monkeypatch.setattr(dl, "pull_files", fake_pull())
    again = models.download("whisper-tiny.en")
    assert again is not download
    assert (await again).installed


async def test_a_failed_download_is_one_error_with_the_model_named(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "pull_files", fake_pull(fail=OSError("No space left on device")))
    models = Models(tmp_path)
    with pytest.raises(DownloadError, match="whisper-tiny.en: download failed: OSError: No space left"):
        await models.download("whisper-tiny.en")


async def test_a_broken_progress_callback_doesnt_break_the_download(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "pull_files", fake_pull())
    models = Models(tmp_path)
    info = await models.download("whisper-tiny.en", on_progress=lambda done, total: 1 / 0)
    assert info.installed


async def test_not_enough_disk_is_said_before_anything_downloads(tmp_path, monkeypatch):
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda path: usage(10**9, 10**9, 1000))
    with pytest.raises(dl.NotEnoughDiskSpace, match="Models"):
        Models(tmp_path).download("whisper-small")


async def test_downloading_again_right_after_a_cancel_starts_afresh(tmp_path, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(dl, "pull_files", fake_pull(gate=gate))
    models = Models(tmp_path)
    first = models.download("whisper-tiny.en")
    await asyncio.sleep(0.05)
    first.cancel()
    second = models.download("whisper-tiny.en")  # the first thread hasn't stopped yet
    assert second is not first
    gate.set()
    with pytest.raises(DownloadCancelled):
        await first
    assert models.download("whisper-tiny.en") is second  # the first one ending didn't forget it
    assert (await second).installed


async def test_cancelling_the_apps_task_stops_the_thread_and_never_two_write_at_once(tmp_path, monkeypatch):
    writing, most, stopped = 0, 0, threading.Event()

    def pull_files(entry, root, *, on_bytes=None, cancelled=None):
        nonlocal writing, most
        writing += 1
        most = max(most, writing)
        try:
            for _ in range(40):
                if cancelled():
                    stopped.set()
                    raise DownloadCancelled("cancelled")
                threading.Event().wait(0.01)
            fill(root, Models(root), entry.id)
        finally:
            writing -= 1

    monkeypatch.setattr(dl, "pull_files", pull_files)
    models = Models(tmp_path)

    async def app():
        await models.download("whisper-tiny.en")

    task = asyncio.create_task(app())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (await models.download("whisper-tiny.en")).installed
    assert stopped.is_set() and most == 1


def test_delete_also_removes_a_stopped_downloads_partial_file(tmp_path):
    models = Models(tmp_path)
    part = tmp_path / "stt/tiny.en/model.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"half")
    models.delete("whisper-tiny.en")
    assert not (tmp_path / "stt").exists()


async def test_without_the_speech_extra_it_says_what_to_install(tmp_path, monkeypatch):
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None)
    models = Models(tmp_path)
    assert models.list()  # the list itself needs nothing extra
    for call in (models.download, models.stt):
        with pytest.raises(ImportError, match=r"fusion-runtime-core\[speech\]"):
            call("whisper-tiny.en")
    with pytest.raises(ImportError, match=r"fusion-runtime-core\[speech\]"):
        models.tts("kokoro-v1.0")


async def test_two_agents_fetching_one_model_take_turns(tmp_path, monkeypatch):
    """Each Voice makes its own Models. Both wrote the same .part file, and both downloads failed."""
    writing, most, fetched = 0, 0, 0

    def pull_files(entry, root, *, on_bytes=None, cancelled=None):
        nonlocal writing, most, fetched
        writing += 1
        most = max(most, writing)
        if not Models(root).get(entry.id).installed:
            fetched += 1
            threading.Event().wait(0.3)
            fill(root, Models(root), entry.id)
        writing -= 1

    monkeypatch.setattr(dl, "pull_files", pull_files)
    first, second = Models(tmp_path), Models(tmp_path)
    one = first.download("whisper-tiny.en")
    await asyncio.sleep(0.1)
    two = second.download("whisper-tiny.en")
    with pytest.raises(DownloadError, match="is downloading"):
        second.delete("whisper-tiny.en")
    with pytest.raises(DownloadError, match="is downloading"):
        Models(tmp_path).delete("whisper-tiny.en")  # another program's download counts too
    assert (await one).installed and (await two).installed
    assert most == 1 and fetched == 1
    first.delete("whisper-tiny.en")
    assert not (tmp_path / "stt/tiny.en").exists()


async def test_a_download_waiting_for_another_can_be_cancelled(tmp_path, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(dl, "pull_files", fake_pull(gate=gate))
    one = Models(tmp_path).download("whisper-tiny.en")
    await asyncio.sleep(0.1)
    two = Models(tmp_path).download("whisper-tiny.en")
    two.cancel()
    with pytest.raises(DownloadCancelled):
        await asyncio.wait_for(two, 2)
    gate.set()
    assert (await one).installed
