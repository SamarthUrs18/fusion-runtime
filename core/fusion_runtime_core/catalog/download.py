"""Downloading models into the model directory: catalog entries, and any Hugging Face repo."""
import contextlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Callable, Iterator, Optional

from fusion_runtime_core.catalog.entries import ModelEntry, format_size, missing_files

HF_PREFIX = "hf:"
HF_TOKEN_ENV = "HF_TOKEN"  # for gated or private models; never stored in config
# Weights and the files needed to use them. Keeps big extras (other quantizations,
# training checkpoints, ONNX copies of a PyTorch model) off the disk.
HF_WANTED = ["*.json", "*.txt", "*.model", "*.bin", "*.safetensors", "*.gguf", "*.onnx", "*.onnx_data", "*.npz"]
HF_UNWANTED = ["*.msgpack", "*.h5", "*.tflite", "*.ot", "original/**", "*.pth"]
# A repo often holds the same model in several sizes (GGUF quantizations, ONNX
# variants). Files this big are one of those; smaller ones are the pieces every
# copy needs (configs, tokenizers, voice vectors) and always come along.
BIG_FILE_BYTES = 50_000_000

# Keep this much free after a download so the machine doesn't end up at 0 bytes.
DISK_HEADROOM_BYTES = 500_000_000


class DownloadError(RuntimeError):
    pass


class ModelAccessDenied(DownloadError):
    """The repo is gated or private and the token is missing or not allowed."""


class ChooseAModel(DownloadError):
    """The repo holds the same model several times over; one has to be named."""


class NotEnoughDiskSpace(DownloadError):
    pass


class DownloadCancelled(DownloadError):
    """Stopped on request. Files finished so far are kept; the next download carries on from there."""


def bytes_to_download(entry: ModelEntry, root: Path, force: bool = False) -> int:
    names = entry.files if force else missing_files(entry, root)
    return sum(entry.files[n] for n in names)


def check_disk_space(needed: int, root: Path, setting: str = "FUSION_MODEL_DIR") -> None:
    probe = root
    while not probe.exists():  # model dir may not exist yet
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if needed + DISK_HEADROOM_BYTES > free:
        raise NotEnoughDiskSpace(
            f"Need {format_size(needed)} (plus {format_size(DISK_HEADROOM_BYTES)} headroom) "
            f"but only {format_size(free)} is free at {probe}. "
            f"Free up space or set {setting} to a bigger disk."
        )


def pull(entry: ModelEntry, root: Path, force: bool = False, log: Callable[[str], None] = print) -> None:
    try:
        if entry.source == "huggingface":
            _pull_huggingface(entry, root, force, log)
        else:
            raise DownloadError(f"{entry.id}: unknown source {entry.source!r} in the catalog")
    except DownloadError:
        raise
    except Exception as e:  # network, auth, missing file on the hub...
        raise DownloadError(f"{entry.id}: download failed: {type(e).__name__}: {e}") from e


def _pull_huggingface(entry: ModelEntry, root: Path, force: bool, log: Callable[[str], None]) -> None:
    from huggingface_hub import hf_hub_download

    target_dir = root / entry.local_dir
    names = list(entry.files) if force else missing_files(entry, root)
    for name in names:
        log(f"  {name} ({format_size(entry.files[name])})")
        hf_hub_download(
            repo_id=entry.repo,
            filename=name,
            revision=entry.revision,
            local_dir=target_dir,
            force_download=force,
        )
    still_wrong = missing_files(entry, root)
    if still_wrong:
        raise DownloadError(
            f"{entry.id}: {', '.join(still_wrong)} missing or the wrong size after download. "
            "Run the pull again with --force."
        )
    if entry.builds == "voices-v1.0.bin":
        _build_kokoro_voice_pack(target_dir, force)


# ---- Downloads an app controls: progress, cancel, resume ---------------------------------------
# frun's `models pull` uses huggingface_hub above (its own progress bars, its shared cache). An app
# needs more than that gives: byte progress, a cancel that stops at once, and the same behaviour
# whichever transfer method the hub picks (its Xet transfer neither reports progress steadily nor
# stops when asked: seen on a real download, 18 Dec). So catalog files are fetched here directly,
# over plain HTTPS: the catalog already names the repo, the pinned revision and each file's size.

CHUNK_BYTES = 1 << 20
PARTIAL_SUFFIX = ".part"
LOCK_NAME = ".download.lock"  # held by the one download writing this model's files
USER_AGENT = "fusion-runtime-core"


def hf_file_url(repo: str, revision: Optional[str], filename: str) -> str:
    from urllib.parse import quote

    endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    return f"{endpoint}/{repo}/resolve/{quote(revision or 'main', safe='')}/{quote(filename)}"


def _published_sha256(response) -> Optional[str]:
    """The SHA-256 Hugging Face publishes for a large (LFS) file, from the first, pre-redirect answer."""
    for r in [*response.history, response]:
        etag = (r.headers.get("x-linked-etag") or "").strip('"').lower()
        if re.fullmatch(r"[0-9a-f]{64}", etag):
            return etag
    return None


def fetch_file(url: str, dest: Path, *, size: int, token: Optional[str] = None,
               on_bytes: Optional[Callable[[int], None]] = None,
               cancelled: Optional[Callable[[], bool]] = None, timeout_s: float = 30.0,
               transport=None) -> None:
    """Download one file to `dest`, resuming a partial one, then check its size (and SHA-256 when published).

    Writes to `dest` + ".part" and renames only once it's complete and checked, so `dest` never holds
    half a file. `on_bytes(n)` is called as bytes arrive (including those already on disk from an earlier,
    stopped download); `cancelled()` is checked between chunks and raises DownloadCancelled.
    """
    import hashlib

    import httpx

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + PARTIAL_SUFFIX)
    have = part.stat().st_size if part.is_file() else 0
    if have > size:
        part.unlink()
        have = 0
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"  # httpx drops it on the redirect to the file host
    if have:
        headers["Range"] = f"bytes={have}-"
    timeout = httpx.Timeout(timeout_s, connect=min(timeout_s, 10.0))
    with httpx.Client(follow_redirects=True, timeout=timeout, transport=transport) as client, \
            client.stream("GET", url, headers=headers) as response:
        if response.status_code in (401, 403):
            raise ModelAccessDenied(f"{url}: access denied ({response.status_code}). "
                                    f"If the model needs a Hugging Face token, set {HF_TOKEN_ENV}.")
        if response.status_code == 416 and have == size:
            pass  # already complete on disk; checked below
        elif response.status_code == 206 and have:
            pass  # resuming
        elif response.status_code == 200:
            have = 0  # the server sent the whole file: start over
        else:
            raise DownloadError(f"{url}: HTTP {response.status_code}")
        expected_sha = _published_sha256(response)
        if on_bytes is not None and have:
            on_bytes(have)
        if response.status_code != 416:
            with open(part, "ab" if have else "wb") as f:
                for chunk in response.iter_bytes(CHUNK_BYTES):
                    if cancelled is not None and cancelled():
                        raise DownloadCancelled(f"{dest.name}: download cancelled")
                    f.write(chunk)
                    if on_bytes is not None:
                        on_bytes(len(chunk))
    got = part.stat().st_size if part.is_file() else 0
    if got != size:
        if got > size:
            part.unlink()
        raise DownloadError(f"{dest.name}: got {got} bytes, expected {size}. Download it again to resume.")
    if expected_sha:
        digest = hashlib.sha256()
        with open(part, "rb") as f:
            for block in iter(lambda: f.read(CHUNK_BYTES), b""):
                digest.update(block)
        if digest.hexdigest() != expected_sha:
            part.unlink()
            raise DownloadError(f"{dest.name}: checksum doesn't match the one Hugging Face publishes; "
                                "the partial file was removed, download it again")
    os.replace(part, dest)


@contextlib.contextmanager
def download_lock(entry: ModelEntry, root: Path, cancelled: Optional[Callable[[], bool]] = None) -> Iterator[None]:
    """One download writes a model's files at a time, whichever object or program started it: two of
    them appending to the same .part file ruin it. Waits for the other; what it fetched is then there.

    An operating system lock, so one held by a program that crashed is free again."""
    from filelock import FileLock, Timeout

    folder = root / entry.local_dir
    folder.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(folder / LOCK_NAME))
    while True:
        if cancelled is not None and cancelled():
            raise DownloadCancelled(f"{entry.id}: download cancelled")
        try:
            lock.acquire(timeout=0.2)
            break
        except Timeout:
            continue
    try:
        yield
    finally:
        lock.release()


def is_being_downloaded(entry: ModelEntry, root: Path) -> bool:
    """Whether a download, of this program or another, is writing this model's files now."""
    path = root / entry.local_dir / LOCK_NAME
    if not path.is_file():
        return False
    from filelock import FileLock, Timeout

    lock = FileLock(str(path))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return True
    lock.release()
    return False


def pull_files(entry: ModelEntry, root: Path, *, on_bytes: Optional[Callable[[int], None]] = None,
               cancelled: Optional[Callable[[], bool]] = None) -> None:
    """Fetch a catalog model's missing files with fetch_file (progress, cancel, resume), then build what it builds."""
    if entry.source != "huggingface":
        raise DownloadError(f"{entry.id}: unknown source {entry.source!r} in the catalog")
    token = os.getenv(HF_TOKEN_ENV) or None
    target_dir = root / entry.local_dir
    for name in missing_files(entry, root):
        fetch_file(hf_file_url(entry.repo, entry.revision, name), target_dir / name, size=entry.files[name],
                   token=token, on_bytes=on_bytes, cancelled=cancelled)
    still_wrong = missing_files(entry, root)
    if still_wrong:
        raise DownloadError(f"{entry.id}: {', '.join(still_wrong)} missing or the wrong size after download")
    if entry.builds == "voices-v1.0.bin":
        _build_kokoro_voice_pack(target_dir, force=False)


def partial_bytes(entry: ModelEntry, root: Path) -> int:
    """Bytes already on disk from earlier, stopped downloads of this model."""
    base = root / entry.local_dir
    total = 0
    for name in missing_files(entry, root):
        part = base / (name + PARTIAL_SUFFIX)
        if part.is_file():
            total += min(part.stat().st_size, entry.files[name])
    return total


def _build_kokoro_voice_pack(tts_dir: Path, force: bool) -> None:
    out = tts_dir / "voices-v1.0.bin"
    if out.is_file() and not force:
        return
    import numpy as np

    pack = {}
    for voice_file in sorted((tts_dir / "voices").glob("*.bin")):
        style = np.fromfile(voice_file, dtype=np.float32)
        if style.size == 510 * 256:  # one 256-dim style vector per token position
            pack[voice_file.stem] = style.reshape(510, 256)
    if not pack:
        raise DownloadError(f"No valid Kokoro voice files found in {tts_dir / 'voices'}")
    part = out.with_name(out.name + PARTIAL_SUFFIX)  # renamed when whole: a half-built pack would count as installed
    with open(part, "wb") as f:
        np.savez(f, **pack)  # open file object, so numpy doesn't append ".npz"
    os.replace(part, out)


def hf_reference(ref: str) -> Optional[tuple]:
    """("owner/repo", revision or None, file or None) for an "hf:..." reference, else None.

        hf:owner/repo                          the whole repo
        hf:owner/repo@revision                 pinned to a commit
        hf:owner/repo/model-q4_k_m.gguf        one file in it
        hf:owner/repo@revision/onnx/model.onnx
    """
    if not ref.startswith(HF_PREFIX):
        return None
    rest, _, revision = ref[len(HF_PREFIX):].partition("@")
    if revision and "/" in revision:  # hf:owner/repo@rev/path/to/file
        revision, _, tail = revision.partition("/")
        rest = f"{rest}/{tail}"
    parts = [p for p in rest.split("/") if p]
    if len(parts) < 2:
        raise DownloadError(f"expected {HF_PREFIX}owner/repo, optionally @revision and a file, got {ref!r}")
    repo = "/".join(parts[:2])
    filename = "/".join(parts[2:]) or None
    return repo, revision or None, filename


def hf_files(repo: str, revision: Optional[str] = None, token: Optional[str] = None) -> list:
    """[(name, size)] of the files worth downloading from a repo."""
    from huggingface_hub import HfApi

    info = HfApi().repo_info(repo, revision=revision, files_metadata=True, token=token)
    return [(f.rfilename, f.size or 0) for f in (info.siblings or [])
            if any(Path(f.rfilename).match(p) for p in HF_WANTED)
            and not any(Path(f.rfilename).match(p) for p in HF_UNWANTED)]


def hf_local_dir(root: Path, repo: str, revision: Optional[str] = None) -> Path:
    """Where a downloaded Hugging Face repo lives, one folder per repo and revision."""
    name = re.sub(r"[^A-Za-z0-9._-]", "--", repo)
    return root / "hf" / (f"{name}@{revision}" if revision else name)


def is_hf_downloaded(root: Path, repo: str, revision: Optional[str] = None) -> bool:
    folder = hf_local_dir(root, repo, revision)
    return folder.is_dir() and any(p.is_file() for p in folder.rglob("*") if not p.name.startswith("."))


def pull_hf(ref: str, root: Path, log: Callable[[str], None] = print, force: bool = False) -> Path:
    """Download a Hugging Face model into the model directory, and return its folder.

    Repos often hold the same model several times over (GGUF quantizations, ONNX
    variants). Rather than fetching gigabytes of copies, name the one you want:
    `hf:owner/repo/model-q4_k_m.gguf`. Gated and private repos need a token in
    $HF_TOKEN.
    """
    repo, revision, filename = hf_reference(ref if ref.startswith(HF_PREFIX) else HF_PREFIX + ref)
    target = hf_local_dir(root, repo, revision)
    if is_hf_downloaded(root, repo, revision) and not force:
        return target

    from huggingface_hub import snapshot_download

    token = os.getenv(HF_TOKEN_ENV)
    try:
        wanted = _files_to_fetch(repo, revision, filename, token)
        check_disk_space(sum(size for _, size in wanted), root)
        log(f"  {repo}{'@' + revision if revision else ''} → {target}")
        snapshot_download(
            repo_id=repo,
            revision=revision,
            local_dir=target,
            allow_patterns=[name for name, _ in wanted],
            token=token,
            force_download=force,
        )
        if (target / "voices").is_dir():  # Kokoro ships one file per voice; its runtime wants them packed
            _build_kokoro_voice_pack(target, force)
    except DownloadError:
        raise
    except Exception as e:
        raise _hub_error(repo, e) from e
    return target


def _hub_error(repo: str, e: Exception) -> DownloadError:
    name = type(e).__name__
    if name in ("GatedRepoError", "RepositoryNotFoundError") or "401" in str(e) or "403" in str(e):
        return ModelAccessDenied(
            f"{repo} is gated or private. Accept its terms on huggingface.co/{repo}, then put an access "
            f"token in ${HF_TOKEN_ENV} (export {HF_TOKEN_ENV}=hf_...)")
    return DownloadError(f"{repo}: download failed: {name}: {e}")


# ---- models vLLM and SGLang load -------------------------------------------------------------
#
# A model on vLLM or SGLang is loaded by the engine, from Hugging Face's own cache (HF_HOME), not
# from fusion's model directory. Left to the engine, a first `frun up` spends 5-15 minutes
# downloading inside its start-up, looking hung. `frun models pull agent.py` fetches it into that
# same cache beforehand, with progress, so the engine finds it there.

# Weights in other formats the engines don't load (a repo may ship several), and training leftovers
ENGINE_UNWANTED = HF_UNWANTED + ["*.gguf", "*.onnx", "*.onnx_data", "onnx/**", "*.pt"]


def engine_files(repo: str, revision: Optional[str] = None, token: Optional[str] = None) -> list:
    """[(name, size)] of what vLLM or SGLang needs from a repo: weights, configs, tokenizer, chat template."""
    from huggingface_hub import HfApi

    info = HfApi().repo_info(repo, revision=revision, files_metadata=True, token=token)
    files = [(f.rfilename, f.size or 0) for f in (info.siblings or [])
             if not any(Path(f.rfilename).match(p) for p in ENGINE_UNWANTED)]
    if any(name.endswith(".safetensors") for name, _ in files):
        files = [f for f in files if not f[0].endswith(".bin")]  # the same weights again, in the older format
    return files


def in_engine_cache(repo: str, filename: str = "config.json", revision: Optional[str] = None) -> bool:
    """Whether Hugging Face's cache holds this file of the repo. Looks on disk only, never online."""
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(repo, filename, revision=revision), str)


def engine_model_complete(repo: str, revision: Optional[str] = None, cache_dir: Optional[Path] = None) -> bool:
    """Whether a whole vLLM/SGLang model is in Hugging Face's cache, judged on disk alone: its config,
    a tokenizer, every weight file its index names (or, without an index, some weights), and no
    download left half done. Decides whether the engine can start without asking the Hub."""
    from huggingface_hub import snapshot_download

    try:
        path = Path(snapshot_download(repo, revision=revision, local_files_only=True, cache_dir=cache_dir))
    except Exception:
        return False
    if any((path.parent.parent / "blobs").glob("*.incomplete")):
        return False
    if not (path / "config.json").is_file():
        return False
    if not any((path / name).is_file() for name in TOKENIZER_FILES):
        return False
    indexes = list(path.glob("*.index.json"))
    for index in indexes:
        try:
            shards = set(json.loads(index.read_text())["weight_map"].values())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False
        if not shards or not all((path / shard).is_file() for shard in shards):
            return False
    return bool(indexes) or any(path.glob(pattern) for pattern in WEIGHT_PATTERNS)


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "tekken.json")
WEIGHT_PATTERNS = ("*.safetensors", "*.bin", "*.pt")


def engine_cache_dir() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)


def pull_for_engine(ref: str, log: Callable[[str], None] = print, force: bool = False) -> int:
    """Download a vLLM/SGLang model into Hugging Face's cache. Returns the bytes fetched (0: all there)."""
    repo, revision, filename = hf_reference(ref if ref.startswith(HF_PREFIX) else HF_PREFIX + ref)
    if filename:
        raise DownloadError(f"vLLM and SGLang load a whole repo; name it as hf:{repo}, without {filename!r}")
    from huggingface_hub import snapshot_download

    token = os.getenv(HF_TOKEN_ENV)
    try:
        files = engine_files(repo, revision, token)
        if not files:
            raise DownloadError(f"{repo} has no files vLLM or SGLang can load")
        missing = files if force else [f for f in files if not in_engine_cache(repo, f[0], revision)]
        if not missing:
            return 0
        needed = sum(size for _, size in missing)
        cache = engine_cache_dir()
        check_disk_space(needed, cache, setting="HF_HOME")
        log(f"  {repo}{'@' + revision if revision else ''} ({format_size(needed)}) → {cache}, where the engine looks")
        snapshot_download(repo_id=repo, revision=revision, allow_patterns=[name for name, _ in files],
                          token=token, force_download=force)
    except DownloadError:
        raise
    except Exception as e:
        raise _hub_error(repo, e) from e
    return needed


def _files_to_fetch(repo: str, revision: Optional[str], filename: Optional[str], token) -> list:
    """The named file plus the small files every copy needs, or the whole repo when it holds one model."""
    files = hf_files(repo, revision, token)
    if not files:
        raise DownloadError(f"{repo} has no model files we can use")
    small = [(name, size) for name, size in files if size < BIG_FILE_BYTES]
    big = [(name, size) for name, size in files if size >= BIG_FILE_BYTES]

    if filename:
        match = [(name, size) for name, size in files if name == filename]
        if not match:
            available = ", ".join(name for name, _ in big[:6]) or ", ".join(name for name, _ in files[:6])
            raise DownloadError(f"{repo} has no file {filename!r}. It has: {available}")
        return match + [f for f in small if f[0] != filename]
    if len(big) > 1:
        options = "\n".join(f"    hf:{repo}/{name}   ({size / 1e6:.0f} MB)" for name, size in sorted(big, key=lambda f: f[1]))
        raise ChooseAModel(
            f"{repo} holds {len(big)} versions of the model; downloading them all would be "
            f"{sum(size for _, size in big) / 1e9:.1f} GB. Name the one you want:\n{options}"
        )
    return files


def hf_expected_bytes(repo: str, revision: Optional[str] = None, token: Optional[str] = None,
                      filename: Optional[str] = None) -> Optional[int]:
    """Total size of what a download will fetch, or None when the hub can't be asked."""
    try:
        return sum(size for _, size in _files_to_fetch(repo, revision, filename, token)) or None
    except DownloadError:
        raise
    except Exception as e:
        if type(e).__name__ in ("GatedRepoError", "RepositoryNotFoundError"):
            raise
        return None  # offline, or the hub changed: let the download itself report problems

