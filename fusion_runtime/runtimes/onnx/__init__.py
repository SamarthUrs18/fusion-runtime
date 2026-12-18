"""Moved to `fusion_runtime_core.runtimes.onnx` (fusion-runtime-core[speech]); this path keeps working."""
from fusion_runtime._core import alias

alias(__name__, submodules=('tts', 'kokoro'))
