"""onnxruntime's own usage telemetry, off unless you turn it on.

onnxruntime builds in Microsoft's 1DS telemetry SDK: a worker thread that uploads usage events to
mobile.events.data.microsoft.com. fusion's promise is that nothing leaves the machine unless you
send it, so that thread doesn't start. Set ORT_DISABLE_TELEMETRY=0 (or false) to allow it.

It also crashed processes on exit, about one run in four: the thread handled an upload's reply
after Python had already torn down the mutex it locks, and the process aborted (exit 134, "libc++abi:
... recursive_mutex lock failed").

onnxruntime reads ORT_DISABLE_TELEMETRY once, when it is imported, so this has to run before the
first `import onnxruntime`: both packages call it from their __init__. Measured with onnxruntime
1.30 on macOS: the variable set before import stops the thread; set after import, even before the
first session, it doesn't; onnxruntime.disable_telemetry_events() doesn't stop it either.
"""
import os
import sys
import warnings

VARIABLE = "ORT_DISABLE_TELEMETRY"
FIRST_WITH_UPLOADER = (1, 29)  # the 1DS uploader is in the macOS and Linux wheels from 1.29


def keep_onnxruntime_telemetry_off() -> None:
    """Default ORT_DISABLE_TELEMETRY to 1; a value someone set themselves is left alone.

    A blank value counts as not set: onnxruntime reads blank as "not disabled", and a blank line
    in a deployment's environment (`ORT_DISABLE_TELEMETRY=` in a compose env_file, say) must not
    switch the uploader on. Only an explicit 0 or false does.

    If the app imported onnxruntime before this ran, it is too late: onnxruntime has already read
    the variable and started the uploader. Then this says so, once, so the app can set it itself.
    """
    if os.environ.get(VARIABLE, "").strip():
        return
    os.environ[VARIABLE] = "1"
    if _uploader_already_running():
        warnings.warn(
            "onnxruntime was imported before fusion, so its Microsoft usage telemetry is on for this "
            f"process. To keep it off, set {VARIABLE}=1 before anything imports onnxruntime.",
            RuntimeWarning,
            stacklevel=3,
        )


def _uploader_already_running() -> bool:
    """onnxruntime is loaded, read the variable unset, and is a build that has the uploader."""
    onnxruntime = sys.modules.get("onnxruntime")
    if onnxruntime is None or sys.platform == "win32":  # Windows builds have no 1DS uploader
        return False
    try:
        version = tuple(int(part) for part in onnxruntime.__version__.split(".")[:2])
    except (AttributeError, ValueError):
        return True  # can't tell: say so rather than stay quiet
    return version >= FIRST_WITH_UPLOADER
