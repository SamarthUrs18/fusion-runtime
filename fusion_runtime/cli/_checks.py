"""Environment checks used by `frun doctor` (and partly by `frun up`).

Each check returns one or more CheckResult. Heavy libraries are imported
inside the checks, so importing this module stays cheap. A check that crashes
is reported as a failure; doctor itself must never crash.
"""
import contextlib
import os
import platform
import shutil
import socket
import subprocess
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Union

OK, INFO, WARN, FAIL = "ok", "info", "warn", "fail"


@dataclass
class CheckResult:
    status: str  # ok | info | warn | fail
    message: str
    fix: Optional[str] = None


Check = Callable[[], Union[CheckResult, List[CheckResult]]]


# ---- helpers shared with `frun up` ---------------------------------------------

def port_in_use(host: str, port: int) -> bool:
    """Would another program answer on this address?

    Asked by connecting, not by binding: on macOS a program listening on the
    wildcard address (a plain `python -m http.server`, say) still lets us bind
    127.0.0.1, so a bind test says "free" while that program answers our
    clients. Connecting asks the question that matters.
    """
    return _answers(host, port)


def port_answers_over_ipv6(port: int) -> bool:
    """Something answers on IPv6 (::1).

    The server listens on IPv4. On macOS the name "localhost" resolves to IPv6
    first, so another program there takes the calls meant for us.
    """
    return _answers("::1", port)


def _answers(host: str, port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def missing_models(profile, apply_env: bool = True) -> List[str]:
    from fusion_runtime.catalog import entries_for_profile, is_installed
    from fusion_runtime.cli._common import profile_config
    from fusion_runtime.config import model_dir

    root = model_dir()
    return [e.id for e in entries_for_profile(profile_config(profile, apply_env)) if not is_installed(e, root)]


@contextlib.contextmanager
def quiet_native_output() -> Iterator[None]:
    """Silence C libraries (llama.cpp's Metal setup, ONNX Runtime) and Python warnings."""
    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def _gb(num_bytes: float) -> str:
    return f"{num_bytes / 1e9:.1f} GB"


# ---- System --------------------------------------------------------------------

def check_python() -> CheckResult:
    version = ".".join(map(str, sys.version_info[:3]))
    if sys.version_info < (3, 11):
        return CheckResult(FAIL, f"Python {version}", "fusion-runtime needs Python 3.11 or newer")
    return CheckResult(OK, f"Python {version}")


def _cpu_name() -> str:
    if sys.platform == "darwin":
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
        if out.stdout.strip():
            return out.stdout.strip()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def check_machine() -> CheckResult:
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    message = f"{_cpu_name()} · {ram / 2**30:.0f} GB RAM · {platform.system()} {platform.release()}"  # as sold: 8 GB
    if ram < 6 * 2**30:
        return CheckResult(WARN, message, "Under 6 GB of RAM: even the development profile may run out of memory")
    return CheckResult(OK, message)


def check_disk() -> CheckResult:
    from fusion_runtime.config import model_dir

    probe = model_dir()
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    message = f"{_gb(free)} free for models"
    if free < 1e9:
        return CheckResult(FAIL, message, "Free up disk space, or set FUSION_MODEL_DIR to a bigger disk")
    if free < 6e9:
        return CheckResult(WARN, message, "Not enough for the production model (needs ~5.2 GB)")
    return CheckResult(OK, message)


def check_port() -> CheckResult:
    if port_in_use("127.0.0.1", 8000):
        return CheckResult(WARN, "Port 8000 is in use (a `frun up` may already be running)",
                           "Stop it, or start with: frun up --port 8001")
    return CheckResult(OK, "Port 8000 is free")


# ---- Libraries -----------------------------------------------------------------

def check_silero_loads() -> CheckResult:
    """Silero ships inside fusion-runtime-core (no download), so this only checks it runs."""
    try:
        with quiet_native_output():
            import numpy as np

            from fusion_runtime_core.vad.silero_onnx import SileroOnnx

            SileroOnnx().stream()(np.zeros(512, dtype=np.float32), 16000)
    except Exception as e:
        return CheckResult(FAIL, f"Silero VAD won't load: {type(e).__name__}: {e}",
                           "Without VAD there's no speech detection or interruptions. Reinstall the core: "
                           "pip install --force-reinstall fusion-runtime-core")
    return CheckResult(OK, "Silero VAD loads")


def _import_check(module: str, package: str, why: str) -> CheckResult:
    from importlib.metadata import PackageNotFoundError, version

    try:
        with quiet_native_output():
            __import__(module)
    except Exception as e:
        return CheckResult(FAIL, f"{package} won't import ({why}): {type(e).__name__}: {e}", "pip install -e .")
    try:
        return CheckResult(OK, f"{package} {version(package)}")
    except PackageNotFoundError:
        return CheckResult(OK, package)


def check_engines() -> List[CheckResult]:
    return [
        _import_check("faster_whisper", "faster-whisper", "speech-to-text"),
        _import_check("llama_cpp", "llama-cpp-python", "LLM"),
        _import_check("kokoro_onnx", "kokoro-onnx", "text-to-speech"),
        _import_check("onnxruntime", "onnxruntime", "text-to-speech"),
        _import_check("fusion_runtime.server", "fastapi", "server"),
    ]


# ---- Acceleration --------------------------------------------------------------

# The CUDA libraries Whisper (CTranslate2) and Kokoro (onnxruntime) load on an NVIDIA GPU. They
# come with the `cuda` extra; torch used to bring them, so an install without it now has none.
CUDA_LIBRARIES = {
    "CUDA runtime": "libcudart.so.12",
    "cuBLAS": "libcublas.so.12",
    "cuDNN": "libcudnn.so.9",
    "cuFFT": "libcufft.so.11",
    "cuRAND": "libcurand.so.10",
}
CUDA_EXTRA_FIX = 'pip install "fusion-runtime[cuda]" (see the README: "On an NVIDIA GPU")'
LIBRARY_PATH_FIX = (
    'Put the cuda extra\'s libraries first on the library path, as the README shows: '
    'export LD_LIBRARY_PATH=".../site-packages/nvidia/*/lib:$LD_LIBRARY_PATH"'
)


def _nvidia_driver() -> bool:
    return os.path.exists("/proc/driver/nvidia/version") or shutil.which("nvidia-smi") is not None


def _loads(library: str) -> bool:
    import ctypes

    try:
        ctypes.CDLL(library)
        return True
    except OSError:
        return False


def _pip_library(library: str) -> Optional[Path]:
    """Where the cuda extra put a library, if it did."""
    import glob
    import site

    for root in site.getsitepackages():
        for found in glob.glob(os.path.join(root, "nvidia", "*", "lib", library)):
            return Path(found)
    return None


def check_cuda_libraries() -> List[CheckResult]:
    """On Linux with an NVIDIA driver: do the libraries the speech models need load?"""
    if not sys.platform.startswith("linux") or not _nvidia_driver():
        return []
    missing = [name for name, library in CUDA_LIBRARIES.items() if not _loads(library)]
    if not missing:
        return [CheckResult(OK, "CUDA libraries for Whisper and Kokoro load")]
    if all(_pip_library(CUDA_LIBRARIES[name]) is not None for name in missing):
        return [CheckResult(FAIL, f"{', '.join(missing)} installed but not found when loading", LIBRARY_PATH_FIX)]
    return [CheckResult(FAIL, f"{', '.join(missing)} missing: Whisper and Kokoro fall back to the CPU or fail",
                        CUDA_EXTRA_FIX)]


# onnxruntime runs Kokoro (and voice detection). On an NVIDIA GPU it can quietly run them on the
# CPU in two ways: the CPU build won the install folder both builds share (core asks for
# `onnxruntime`, the cuda extra for `onnxruntime-gpu`), or the GPU build was made for another CUDA
# than the libraries beside it (PyPI's onnxruntime-gpu is CUDA 13 from 1.27; the cuda extra's
# libraries are CUDA 12). Found on a 4090 pod: "CUDA libraries load" passed while Kokoro ran on
# the CPU. So this opens a model on the GPU, as Kokoro does, and reads what onnxruntime used.
def _reinstall_gpu_build() -> str:
    from fusion_runtime.runtimes.onnx.kokoro import (
        REINSTALL_GPU_BUILD,  # the one command, shared with Kokoro
    )

    return f'{REINSTALL_GPU_BUILD}   (the README: "On an NVIDIA GPU")'


ONNXRUNTIME_GPU_FIX = _reinstall_gpu_build()
# A one-node ONNX model (y = Identity(x), opset 13), made with onnx 1.17: enough to open a session
_TINY_MODEL = bytes.fromhex(
    "08081206667573696f6e3a370a100a017812017922084964656e746974791201675a0f0a0178120a0a0808011204"
    "0a020801620f0a0179120a0a08080112040a02080142040a00100d")


def _onnxruntime_on_gpu() -> Optional[tuple]:
    """(version, whether a session opens on CUDA, the CUDA provider library), or None without onnxruntime."""
    try:
        with quiet_native_output():
            import onnxruntime

            onnxruntime.set_default_logger_severity(4)  # its fall-back is an error log; the result says it
            if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
                return onnxruntime.__version__, False, None
            session = onnxruntime.InferenceSession(
                _TINY_MODEL, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            on_gpu = session.get_providers()[0] == "CUDAExecutionProvider"
    except ImportError:
        return None
    provider = Path(onnxruntime.__file__).parent / "capi" / "libonnxruntime_providers_cuda.so"
    return onnxruntime.__version__, on_gpu, provider


def _not_found(library: Path) -> List[str]:
    """The libraries `ldd` can't find for this one (best effort: [] when ldd can't say)."""
    try:
        out = subprocess.run(["ldd", str(library)], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.split("=>")[0].strip() for line in out.splitlines() if "not found" in line]


def _both_onnxruntimes() -> bool:
    from importlib import metadata

    def installed(name: str) -> bool:
        try:
            metadata.version(name)
            return True
        except metadata.PackageNotFoundError:
            return False

    return installed("onnxruntime") and installed("onnxruntime-gpu")


def check_onnxruntime_gpu() -> List[CheckResult]:
    """On Linux with an NVIDIA driver: does onnxruntime run Kokoro on the GPU?"""
    if not sys.platform.startswith("linux") or not _nvidia_driver():
        return []
    if any(not _loads(library) for library in CUDA_LIBRARIES.values()):
        return []  # check_cuda_libraries says what's missing; nothing can open on CUDA without them
    state = _onnxruntime_on_gpu()
    if state is None:
        return []  # not installed: the library checks say so
    version, on_gpu, provider = state
    both = _both_onnxruntimes()
    if provider is None:
        why = " (onnxruntime and onnxruntime-gpu are both installed, and the CPU one won)" if both else ""
        return [CheckResult(FAIL, f"onnxruntime {version} is the CPU build{why}: Kokoro runs on the CPU",
                            ONNXRUNTIME_GPU_FIX)]
    if not on_gpu:
        missing = _not_found(provider)
        if any(name.endswith(".so.13") for name in missing):
            why = f"it's built for CUDA 13 ({', '.join(missing)} missing), and the cuda extra's libraries are CUDA 12"
        elif missing:
            why = f"{', '.join(missing)} missing"
        else:
            why = "its CUDA provider didn't load"
        return [CheckResult(FAIL, f"onnxruntime-gpu {version} falls back to the CPU: {why}. Kokoro runs on the CPU",
                            ONNXRUNTIME_GPU_FIX)]
    results = [CheckResult(OK, f"onnxruntime-gpu {version} opens on CUDA: Kokoro runs on the GPU")]
    if both:
        results.append(CheckResult(
            WARN, "onnxruntime and onnxruntime-gpu are both installed and share one folder: "
                  "upgrading either can bring the CPU build back", ONNXRUNTIME_GPU_FIX))
    return results


def _cuda_device_count() -> int:
    try:
        with quiet_native_output():
            import ctranslate2

            return ctranslate2.get_cuda_device_count()
    except Exception:
        return 0


def check_acceleration() -> List[CheckResult]:
    from fusion_runtime.config import DEVELOPMENT_CONFIG

    results = []
    try:
        with quiet_native_output():
            import llama_cpp

            gpu_offload = bool(llama_cpp.llama_supports_gpu_offload())
    except Exception as e:
        return [CheckResult(FAIL, f"Can't query llama.cpp: {type(e).__name__}: {e}")]
    backend = "Metal" if sys.platform == "darwin" else "CUDA"
    cuda_devices = _cuda_device_count()
    if gpu_offload:
        results.append(CheckResult(OK, f"llama.cpp can use the GPU ({backend})"))
        if DEVELOPMENT_CONFIG.llm.n_gpu_layers == 0:
            results.append(CheckResult(INFO, "The development profile is for laptops: it runs the LLM on the CPU (n_gpu_layers=0); production uses the GPU"))
    elif cuda_devices:
        # The GPU image builds llama.cpp for the CPU on purpose: on an NVIDIA card the LLM
        # belongs on a model server, which serves about three times the callers.
        results.append(CheckResult(INFO, "llama.cpp was built for CPU only",
                                   'On this GPU, run the LLM on vLLM or SGLang: LLM("vllm:hf:<org>/<model>"), '
                                   "and frun up starts it (https://fusion-runtime.dev/docs#llm-servers)"))
    else:
        results.append(CheckResult(INFO, "llama.cpp runs on the CPU"))

    if cuda_devices:
        results.append(CheckResult(OK, f"{cuda_devices} NVIDIA GPU{'s' if cuda_devices > 1 else ''} visible to CUDA"))
    else:
        results.append(CheckResult(INFO, "No NVIDIA GPU: the production profile needs one"))
    return results


# ---- Models --------------------------------------------------------------------

def check_models() -> List[CheckResult]:
    from fusion_runtime.cli._common import Profile, short_path
    from fusion_runtime.config import model_dir, model_dir_source

    results = [CheckResult(INFO, f"Model directory: {short_path(model_dir())} ({model_dir_source()})")]
    # Each profile's missing models count only on the machine that profile is for: on a GPU server,
    # the laptop profile's CPU models aren't a problem, and the reverse.
    gpu = bool(_cuda_device_count())
    dev_missing = missing_models(Profile.development, apply_env=False)
    if dev_missing:
        results.append(CheckResult(
            INFO if gpu else FAIL,
            f"development profile (laptops) is missing {', '.join(dev_missing)}"
            + (" (only for --config development)" if gpu else ""),
            "frun models pull",
        ))
    else:
        results.append(CheckResult(OK, "development profile (laptops): all models installed"))

    prod_missing = missing_models(Profile.production, apply_env=False)
    if not prod_missing:
        results.append(CheckResult(OK, "production profile (NVIDIA GPU): all models installed"))
    else:
        results.append(CheckResult(
            WARN if gpu else INFO,
            f"production profile (NVIDIA GPU) is missing {', '.join(prod_missing)}",
            "frun models pull --config production",
        ))
    return results


# ---- LLM endpoint --------------------------------------------------------------

def check_llm_endpoint() -> List[CheckResult]:
    """The OpenAI-compatible endpoint FUSION_LLM_URL points at, or else the hybrid profile's.

    Talks to the endpoint only when it's configured for use (FUSION_LLM_URL set)
    or its key is present; never prints the key.
    """
    import asyncio

    from fusion_runtime.config import LLM_URL_ENV, load_profile

    overridden = bool(os.getenv(LLM_URL_ENV))
    try:
        llm = load_profile("development" if overridden else "hybrid").llm
    except ValueError as e:
        return [CheckResult(FAIL, f"LLM endpoint settings are incomplete: {e}", "Set both FUSION_LLM_URL and FUSION_LLM_MODEL")]
    url = llm.api_base or "https://api.openai.com/v1"
    source = LLM_URL_ENV if overridden else "hybrid profile"
    bad = FAIL if overridden else WARN
    results = [CheckResult(INFO, f"{source}: {llm.model} at {url}")]

    key_env = llm.api_key_env
    if key_env:
        if os.getenv(key_env):
            results.append(CheckResult(OK, f"API key found in ${key_env}"))
        else:
            results.append(CheckResult(
                bad if overridden else INFO,
                f"${key_env} isn't set" + ("" if overridden else ": only needed for `frun up --config hybrid`"),
                f"export {key_env}=<your key>",
            ))
            if not overridden:
                return results

    from fusion_runtime.runtimes.openai_http.llm import probe_endpoint

    report = asyncio.run(probe_endpoint(url, key_env, timeout_s=5.0))
    if not report.reachable:
        results.append(CheckResult(bad, str(report.error), "Start the server, or fix the URL"))
        return results
    if report.auth_ok is False:
        results.append(CheckResult(bad, f"{url} rejected the API key", f"Check the key in ${key_env}"))
        return results
    results.append(CheckResult(OK, f"{url} is reachable"))
    listed = report.lists(llm.model)
    if listed is True:
        results.append(CheckResult(OK, f"{llm.model} is served there"))
    elif listed is False:
        shown = ", ".join(report.models[:5]) + ("…" if len(report.models) > 5 else "")
        results.append(CheckResult(WARN, f"{llm.model} isn't in the endpoint's model list ({shown})",
                                   "Set FUSION_LLM_MODEL to one of the listed names"))
    else:
        results.append(CheckResult(INFO, "The endpoint doesn't list its models, so the name can't be checked"))
    return results


# ---- Audio ---------------------------------------------------------------------

def check_audio() -> List[CheckResult]:
    try:
        with quiet_native_output():
            import sounddevice as sd
    except ImportError:
        return [CheckResult(WARN, "Audio extra not installed: `frun talk` won't work",
                            "pip install 'fusion-runtime[talk]'")]
    except OSError as e:
        hint = "sudo apt install libportaudio2" if sys.platform.startswith("linux") else "install PortAudio"
        return [CheckResult(WARN, f"sounddevice can't load PortAudio: {e}", hint)]

    results = [CheckResult(OK, "sounddevice and PortAudio load")]
    try:
        mic = sd.query_devices(kind="input")
        results.append(CheckResult(OK, f"Microphone: {mic['name']}"))
    except Exception:
        results.append(CheckResult(WARN, "No microphone found", "Plug in a mic or headset for `frun talk`"))
    try:
        speaker = sd.query_devices(kind="output")
        results.append(CheckResult(OK, f"Speaker: {speaker['name']}"))
    except Exception:
        results.append(CheckResult(WARN, "No speaker found", "Plug in speakers or headphones for `frun talk`"))
    if sys.platform == "darwin":
        results.append(CheckResult(
            INFO, "macOS microphone permission can't be checked without recording",
            "If the mic bar in `frun talk` stays flat: System Settings → Privacy & Security → Microphone",
        ))
    return results


# ---- running -------------------------------------------------------------------

SECTIONS: List[tuple] = [
    ("System", [check_python, check_machine, check_disk, check_port]),
    ("Libraries", [check_silero_loads, check_engines]),
    ("Acceleration", [check_acceleration, check_cuda_libraries, check_onnxruntime_gpu]),
    ("Models", [check_models]),
    ("LLM endpoint", [check_llm_endpoint]),
    ("Audio (for frun talk)", [check_audio]),
]


def _safe(check: Check) -> List[CheckResult]:
    try:
        result = check()
    except Exception as e:
        name = getattr(check, "__name__", "check").removeprefix("check_").replace("_", " ")
        return [CheckResult(FAIL, f"The {name} check crashed: {type(e).__name__}: {e}")]
    return result if isinstance(result, list) else [result]


def run_checks(sections=None) -> List[tuple]:
    """[(section title, [CheckResult, ...]), ...]"""
    return [(title, [r for check in checks for r in _safe(check)]) for title, checks in (sections or SECTIONS)]
