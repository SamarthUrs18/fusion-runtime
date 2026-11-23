"""Moved to `fusion_runtime_core.contract` (fusion-runtime-core); this path keeps working."""
from fusion_runtime._core import alias

alias(__name__, submodules=("common", "llm", "stt", "tts", "turn"))
