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
