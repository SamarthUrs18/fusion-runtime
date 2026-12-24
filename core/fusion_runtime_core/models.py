"""Speech models for apps: list them, download with progress, cancel, delete, and open one.

    from fusion_runtime_core.models import Models

    models = Models("~/Library/Application Support/MyApp/models")   # Models() uses the default folder

    for model in models.list("stt"):
        print(model.id, model.size_mb, model.installed)

    download = models.download("whisper-small", on_progress=lambda done, total: bar.set(done / total))
    await download                     # download.cancel() stops it; downloading again carries on
    models.delete("whisper-tiny.en")

    engine = VoiceEngine(stt=models.stt("whisper-small"), tts=models.tts("kokoro-v1.0", voice="af_heart"),
                         llm=BrainLLM(brain))

Needs `pip install "fusion-runtime-core[speech]"`. Models come from Hugging Face, and only when
download() is called: nothing is fetched on import, on list() or when a model is opened. A model
that needs a Hugging Face token reads it from the HF_TOKEN environment variable.

The default folder is FUSION_MODEL_DIR if set, else ~/.cache/fusion-runtime/models: the same one
fusion-runtime uses when installed from PyPI, so a model downloaded by either is found by both.
"""
import asyncio
import importlib.util
import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from fusion_runtime_core.catalog.download import (
    LOCK_NAME,
    PARTIAL_SUFFIX,
    DownloadCancelled,  # noqa: F401  (apps catch it: from fusion_runtime_core.models import DownloadCancelled)
    DownloadError,
    bytes_to_download,
    check_disk_space,
    download_lock,
    is_being_downloaded,
    partial_bytes,
)
from fusion_runtime_core.catalog.entries import (
    ModelEntry,
    UnknownModelError,
    is_installed,
    load_catalog,
    missing_files,
)
from fusion_runtime_core.contract import ModelNotFound, ModelSpec

MODEL_DIR_ENV = "FUSION_MODEL_DIR"
# The stages, and the runtimes, the core can open. Language models are the app's own brain.
OPENABLE_RUNTIMES = {"stt": "ctranslate2", "tts": "onnx"}

Progress = Callable[[int, int], None]  # (bytes done, bytes in all)


def default_model_dir() -> Path:
    """FUSION_MODEL_DIR, else the per-user cache."""
    env = os.getenv(MODEL_DIR_ENV)
    if env:
        return Path(env).expanduser()
    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
    return cache / "fusion-runtime" / "models"


def _needs_speech_extra(module: str) -> None:
    if importlib.util.find_spec(module) is None:
        raise ImportError(f'speech models need the [speech] extra ({module} isn\'t installed): '
                          'pip install "fusion-runtime-core[speech]"', name=module)


@dataclass(frozen=True)
class ModelInfo:
    """One model in the catalog, and whether it's on this machine."""

    id: str
    stage: str  # "stt" (speech-to-text) or "tts" (text-to-speech)
    description: str
    license: str
    size_bytes: int  # download size, all files
    installed: bool
    languages: Optional[tuple] = None  # None: many, or read from the model itself
    voices: tuple = ()

    @property
    def size_mb(self) -> int:
        return round(self.size_bytes / 1e6)


class Download:
    """A download in progress: await it, read its progress, or cancel it.

    Progress is reported to `on_progress(done, total)` on the event loop, a few times a second at
    most. Cancelling stops the download within a moment and raises DownloadCancelled from the await;
    what arrived so far is kept, so downloading again carries on from where it stopped.
    """

    def __init__(self, model_id: str, total: int, on_progress: Optional[Progress]):
        self.model_id, self.total, self.done_bytes = model_id, total, 0
        self._on_progress = on_progress
        self._cancelled = threading.Event()
        self._loop = asyncio.get_running_loop()
        self._task: Optional[asyncio.Task] = None
        self._last_report = 0.0

    @property
    def progress(self) -> float:
        """0.0 to 1.0."""
        return 1.0 if self.total == 0 else min(1.0, self.done_bytes / self.total)

    @property
    def done(self) -> bool:
        return self._task is not None and self._task.done()

    def cancel(self) -> None:
        self._cancelled.set()

    def __await__(self):
        return self._task.__await__()

    def _finished(self, task: asyncio.Task) -> None:
        # Cancelling without awaiting is fine: no "exception was never retrieved" in the app's log
        if not task.cancelled() and self._cancelled.is_set():
            task.exception()

    # Called from the download's worker thread
    def _advance(self, n: int) -> None:
        self.done_bytes += max(0, int(n))
        now = self._loop.time()
        if self._on_progress is not None and (now - self._last_report >= 0.2 or self.done_bytes >= self.total):
            self._last_report = now
            done, total = min(self.done_bytes, self.total), self.total
            self._loop.call_soon_threadsafe(self._report, done, total)

    def _report(self, done: int, total: int) -> None:
        try:
            self._on_progress(done, total)
        except Exception:  # a broken progress bar mustn't break the download
            pass


class Models:
    """The speech models in one folder: the catalog, what's downloaded, and runtimes to open them."""

    def __init__(self, root: Union[str, Path, None] = None):
        self.root = Path(root).expanduser() if root is not None else default_model_dir()
        self._catalog: Dict[str, ModelEntry] = {
            id_: entry for id_, entry in load_catalog().items() if OPENABLE_RUNTIMES.get(entry.stage) == entry.runtime
        }
        self._downloading: Dict[str, Download] = {}

    def _entry(self, model_id: str) -> ModelEntry:
        entry = self._catalog.get(model_id)
        if entry is None:
            raise UnknownModelError(f"no speech model {model_id!r}; the models are: {', '.join(self._catalog)}")
        return entry

    def _info(self, entry: ModelEntry) -> ModelInfo:
        return ModelInfo(id=entry.id, stage=entry.stage, description=entry.description, license=entry.license,
                         size_bytes=entry.total_bytes, installed=is_installed(entry, self.root),
                         languages=entry.languages, voices=entry.voices)

    def list(self, stage: Optional[str] = None) -> List[ModelInfo]:
        """Every speech model, or one stage's ("stt" or "tts"), with whether each is downloaded."""
        if stage is not None and stage not in OPENABLE_RUNTIMES:
            raise ValueError(f'stage is "stt" or "tts", got {stage!r}')
        return [self._info(e) for e in self._catalog.values() if stage is None or e.stage == stage]

    def get(self, model_id: str) -> ModelInfo:
        return self._info(self._entry(model_id))

    def download(self, model_id: str, *, on_progress: Optional[Progress] = None) -> Download:
        """Start downloading a model (call from async code). Returns at once; await the result.

        Downloading a model that's being downloaded returns the same download. Raises
        NotEnoughDiskSpace before starting if the folder's disk can't hold it. Each file's size is
        checked, and its SHA-256 where Hugging Face publishes one, before it's put in place.
        """
        for module in ("httpx", "filelock"):
            _needs_speech_extra(module)
        entry = self._entry(model_id)
        running = self._downloading.get(model_id)
        if running is not None and not running.done and not running._cancelled.is_set():
            return running
        total = bytes_to_download(entry, self.root)
        if total:
            check_disk_space(total - partial_bytes(entry, self.root), self.root, setting=f"Models(root=...) or {MODEL_DIR_ENV}")
        download = Download(model_id, total, on_progress)
        download._task = asyncio.ensure_future(self._run(entry, download))
        download._task.add_done_callback(download._finished)
        self._downloading[model_id] = download
        return download

    def _pull(self, entry: ModelEntry, download: Download) -> None:
        from fusion_runtime_core.catalog.download import pull_files

        # One writer per model: another Voice or program may be fetching it too, or a stopped
        # download's thread may still be finishing its last chunk
        with download_lock(entry, self.root, download._cancelled.is_set):
            pull_files(entry, self.root, on_bytes=download._advance, cancelled=download._cancelled.is_set)

    async def _run(self, entry: ModelEntry, download: Download) -> ModelInfo:
        try:
            await asyncio.to_thread(self._pull, entry, download)
        except asyncio.CancelledError:  # the app's own task was cancelled: the thread has to stop too
            download.cancel()
            raise
        except DownloadError:
            raise
        except Exception as e:  # network errors, a full disk...
            raise DownloadError(f"{entry.id}: download failed: {type(e).__name__}: {e}") from e
        finally:
            if self._downloading.get(entry.id) is download:  # not a newer download of the same model
                del self._downloading[entry.id]
        download.done_bytes = download.total
        if download._on_progress is not None:
            download._report(download.total, download.total)
        return self._info(entry)

    def delete(self, model_id: str) -> None:
        """Remove a model's files, including a stopped download's. Nothing else in the folder is touched.

        Raises DownloadError while the model is downloading: cancel and await the download first.
        """
        entry = self._entry(model_id)
        running = self._downloading.get(model_id)
        if (running is not None and not running.done) or is_being_downloaded(entry, self.root):
            raise DownloadError(f"{model_id} is downloading: cancel it first")
        base = self.root / entry.local_dir
        names = list(entry.files) + ([entry.builds] if entry.builds else [])
        names += [name + PARTIAL_SUFFIX for name in names] + [LOCK_NAME]
        for name in names:
            path = base / name
            if path.is_file() or path.is_symlink():
                path.unlink()
        # Folders this model's files were in, deepest first, if nothing else is left in them
        folders = sorted({(base / name).parent for name in names}, key=lambda p: len(p.parts), reverse=True)
        for folder in folders + [base]:
            while folder != self.root and self.root in folder.parents and folder.is_dir():
                leftover = [p for p in folder.iterdir() if p.name != ".cache"]
                if leftover:
                    break
                shutil.rmtree(folder)  # only a download's own .cache bookkeeping is left in it
                folder = folder.parent

    def _spec(self, model_id: str, stage: str, options: Dict[str, Any]) -> ModelSpec:
        entry = self._entry(model_id)
        if entry.stage != stage:
            raise ValueError(f"{model_id} is a {entry.stage} model, not {stage}")
        if not is_installed(entry, self.root):
            missing = missing_files(entry, self.root)
            detail = f" (missing: {', '.join(missing[:3])})" if missing else ""
            raise ModelNotFound(f"{model_id} isn't downloaded yet{detail}: await models.download({model_id!r}) first")
        return ModelSpec(stage=stage, runtime=entry.runtime, model=str(self.root / entry.path),
                         family=entry.family, options=options)

    def stt(self, model_id: str, **options: Any):
        """A downloaded speech-to-text model, ready for VoiceEngine(stt=...). Options: language,
        device ("cpu", "cuda", "auto"), compute_type, beam_size, cpu_threads."""
        _needs_speech_extra("faster_whisper")
        from fusion_runtime_core.runtimes.ctranslate2.stt import CTranslate2STT

        return CTranslate2STT(self._spec(model_id, "stt", options))

    def tts(self, model_id: str, **options: Any):
        """A downloaded text-to-speech model, ready for VoiceEngine(tts=...). Options: voice, language."""
        _needs_speech_extra("kokoro_onnx")
        from fusion_runtime_core.runtimes.onnx.tts import OnnxTTS

        return OnnxTTS(self._spec(model_id, "tts", options))
