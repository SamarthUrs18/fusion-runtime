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

VARIABLE = "ORT_DISABLE_TELEMETRY"


def keep_onnxruntime_telemetry_off() -> None:
    """Default ORT_DISABLE_TELEMETRY to 1; a value someone set themselves is left alone.

    A blank value counts as not set: onnxruntime reads blank as "not disabled", and a blank line
    in a deployment's environment (`ORT_DISABLE_TELEMETRY=` in a compose env_file, say) must not
    switch the uploader on. Only an explicit 0 or false does.
    """
    if not os.environ.get(VARIABLE, "").strip():
        os.environ[VARIABLE] = "1"
