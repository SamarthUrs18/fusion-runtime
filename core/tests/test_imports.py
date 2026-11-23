"""fusion-runtime-core must stay small: no torch, no scipy, nothing from the full package.

Runs in a fresh interpreter, so modules other tests loaded don't hide a heavy import.
"""
import json
import subprocess
import sys

# Allowed: the standard library, numpy and onnxruntime (and what those two load themselves).
FORBIDDEN = [
    "torch", "torchaudio", "scipy", "pydantic", "prometheus_client", "fastapi", "uvicorn",
    "faster_whisper", "ctranslate2", "llama_cpp", "kokoro_onnx", "soundfile", "sounddevice",
    "httpx", "websockets", "fusion_runtime",
]

SCRIPT = """
import importlib, json, pkgutil, sys
import fusion_runtime_core
names = [m.name for m in pkgutil.walk_packages(fusion_runtime_core.__path__, "fusion_runtime_core.")]
for name in names:
    importlib.import_module(name)
# The voice detector runs too, not just imports.
import numpy as np
from fusion_runtime_core.vad.silero_onnx import SileroOnnx
SileroOnnx().stream()(np.zeros(512, dtype=np.float32), 16000)
print(json.dumps({"modules": names, "loaded": sorted({m.split(".")[0] for m in sys.modules})}))
"""


def test_core_imports_without_heavy_dependencies():
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True)
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert len(result["modules"]) > 20, "walked too few modules: is the package installed?"
    loaded = set(result["loaded"])
    assert not loaded & set(FORBIDDEN), f"core pulled in {sorted(loaded & set(FORBIDDEN))}"
