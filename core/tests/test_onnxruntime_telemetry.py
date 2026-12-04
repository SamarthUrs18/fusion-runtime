"""onnxruntime's built-in usage telemetry is off unless the user turns it on.

onnxruntime reads ORT_DISABLE_TELEMETRY once, when it is imported, so importing the package must
set it before anything loads onnxruntime. Each case runs in a fresh interpreter: in this one,
onnxruntime is long since imported. (The full package's own test is in tests/.)
"""
import os
import subprocess
import sys

SCRIPT = """
import os, sys
import fusion_runtime_core
assert "onnxruntime" not in sys.modules, "onnxruntime was imported before the setting"
print(os.environ.get("ORT_DISABLE_TELEMETRY"))
"""


def _run(value):
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    if value is not None:
        env["ORT_DISABLE_TELEMETRY"] = value
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, env=env)
    return out.stdout.strip().splitlines()[-1]


def test_importing_turns_onnxruntime_telemetry_off():
    assert _run(None) == "1"


def test_a_value_the_user_set_is_kept():
    assert _run("0") == "0"


def test_a_blank_value_keeps_it_off():
    # A blank line in a deployment's environment isn't a choice to turn it on.
    assert _run("") == "1"
    assert _run("  ") == "1"


# An app that imported onnxruntime first. A stand-in module, not the real one: the real one would
# start the uploader (the variable is unset or 0 here) and queue events for Microsoft from every
# test run.
LATE = """
import sys, types, warnings
sys.modules["onnxruntime"] = types.SimpleNamespace(__version__=sys.argv[1])
warnings.simplefilter("always")
with warnings.catch_warnings(record=True) as caught:
    import fusion_runtime_core
print(sum("ORT_DISABLE_TELEMETRY" in str(w.message) for w in caught))
"""


def _late(value, version="1.30.0"):
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    if value is not None:
        env["ORT_DISABLE_TELEMETRY"] = value
    out = subprocess.run([sys.executable, "-c", LATE, version], capture_output=True, text=True,
                         check=True, env=env)
    return int(out.stdout.strip().splitlines()[-1])


UPLOADER_HERE = sys.platform != "win32"  # Windows builds have no 1DS uploader


def test_onnxruntime_imported_first_is_reported():
    # Too late to turn it off: the app is told how to, once.
    assert _late(None) == UPLOADER_HERE
    assert _late(None, version="not-a-version") == UPLOADER_HERE  # can't tell: says so
    assert _late(None, version="1.28.0") == 0  # no uploader before 1.29


def test_no_report_when_the_app_chose():
    assert _late("1") == 0  # the app turned it off itself
    assert _late("0") == 0  # the app turned it on on purpose


def test_no_report_in_the_normal_order():
    # The real onnxruntime, imported after fusion: the variable is set by then, so it stays off.
    script = ("import warnings; warnings.simplefilter('error')\n"
              "import fusion_runtime_core, onnxruntime, fusion_runtime_core\n")
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    subprocess.run([sys.executable, "-c", script], check=True, env=env)
