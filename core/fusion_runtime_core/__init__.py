"""fusion-runtime-core: Fusion's real-time voice engine, with no torch and no bundled speech models.

Voice detection, turn taking, interruptions, echo cancellation and speaking early, built on numpy
and onnxruntime, for any app or agent to embed with its own speech-to-text, text-to-speech and
brain. The full `fusion-runtime` package (models, server, phone calls, CLI) is built on this one.
"""
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version

from fusion_runtime_core._onnxruntime import keep_onnxruntime_telemetry_off

# Before anything imports onnxruntime (voice detection, Kokoro): its usage uploader stays off.
keep_onnxruntime_telemetry_off()

try:
    __version__ = _package_version("fusion-runtime-core")
except PackageNotFoundError:  # source checkout that was never pip-installed
    __version__ = "0.0.0+unknown"

# Public names load on first use: importing one small piece (the voice detector, the echo
# canceller) doesn't load the whole engine.
_EXPORTS = {
    "Voice": "fusion_runtime_core.voice",
    "VoiceEngine": "fusion_runtime_core.engine.orchestrator",
    "run_single_turn": "fusion_runtime_core.engine.orchestrator",
    "BrainLLM": "fusion_runtime_core.brain",
    "BrainTurn": "fusion_runtime_core.brain",
    "LangGraphBrain": "fusion_runtime_core.langgraph_brain",
    "NumbersReadOut": "fusion_runtime_core.turns.numbers",
    "FunctionSTT": "fusion_runtime_core.speech",
    "FunctionTTS": "fusion_runtime_core.speech",
    "hosted_stt": "fusion_runtime_core.runtimes.hosted",
    "hosted_tts": "fusion_runtime_core.runtimes.hosted",
    "Models": "fusion_runtime_core.models",
    "SteadyPace": "fusion_runtime_core.turns.pace",
    "TranscribePace": "fusion_runtime_core.contract.stt",
    "WaitRule": "fusion_runtime_core.contract.turn",
    "Wait": "fusion_runtime_core.contract.turn",
    "BargeInState": "fusion_runtime_core.engine.barge_in",
    "EngineSettings": "fusion_runtime_core.config",
    "TurnSettings": "fusion_runtime_core.config",
    "VADSettings": "fusion_runtime_core.config",
    "tool": "fusion_runtime_core.tools",
    "Tool": "fusion_runtime_core.tools",
    "hang_up": "fusion_runtime_core.tools",
    "transfer_to": "fusion_runtime_core.tools",
    "Call": "fusion_runtime_core.call",
    "current_call": "fusion_runtime_core.call",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    import importlib

    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'fusion_runtime_core' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
