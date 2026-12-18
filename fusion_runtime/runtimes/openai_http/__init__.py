"""Moved to `fusion_runtime_core.runtimes.openai_http` (fusion-runtime-core[speech]); this path keeps working."""
from fusion_runtime._core import alias

alias(__name__, submodules=('llm', 'stt', 'tts'))
