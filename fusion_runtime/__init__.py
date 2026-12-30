"""
fusion-runtime: Low-latency voice AI inference runtime.
"""
import importlib
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version
from typing import TYPE_CHECKING

# onnxruntime's usage uploader stays off (see fusion_runtime_core._onnxruntime): done here too, so
# it happens before kokoro-onnx or faster-whisper import onnxruntime, whatever is imported first.
from fusion_runtime_core._onnxruntime import keep_onnxruntime_telemetry_off

keep_onnxruntime_telemetry_off()

try:
    __version__ = _package_version("fusion-runtime")  # the one real version lives in pyproject.toml
except PackageNotFoundError:  # source checkout that was never pip-installed
    __version__ = "0.0.0+unknown"

# Public names load on first use, so light entry points like `frun --help`
# don't pull in pydantic, numpy and the whole pipeline just by importing
# the package. `from fusion_runtime import PipelineOrchestrator` still works.
_EXPORTS = {
    "PipelineConfig": "fusion_runtime.config",
    "STTConfig": "fusion_runtime.config",
    "LLMConfig": "fusion_runtime.config",
    "TTSConfig": "fusion_runtime.config",
    "VADConfig": "fusion_runtime.config",
    "TurnDetectionConfig": "fusion_runtime.config",
    "Provider": "fusion_runtime.config",
    "DEVELOPMENT_CONFIG": "fusion_runtime.config",
    "PRODUCTION_CONFIG": "fusion_runtime.config",
    "HYBRID_CONFIG": "fusion_runtime.config",
    "Agent": "fusion_runtime.agent",
    "STT": "fusion_runtime.agent",
    "LLM": "fusion_runtime.agent",
    "TTS": "fusion_runtime.agent",
    "Turns": "fusion_runtime.agent",
    "VAD": "fusion_runtime.agent",
    "load_agent": "fusion_runtime.agent",
    "LangGraphBrain": "fusion_runtime_core.langgraph_brain",
    "NumbersReadOut": "fusion_runtime_core.turns.numbers",
    "FunctionSTT": "fusion_runtime_core.speech",
    "FunctionTTS": "fusion_runtime_core.speech",
    "SteadyPace": "fusion_runtime_core.turns.pace",
    "TranscribePace": "fusion_runtime_core.contract.stt",
    "WaitRule": "fusion_runtime_core.contract.turn",
    "Wait": "fusion_runtime_core.contract.turn",
    "tool": "fusion_runtime.tools",
    "Tool": "fusion_runtime.tools",
    "hang_up": "fusion_runtime.tools",
    "transfer_to": "fusion_runtime.tools",
    "Call": "fusion_runtime_core.call",
    "current_call": "fusion_runtime_core.call",
    "PhoneProvider": "fusion_runtime.phone.provider",
    "PhoneCall": "fusion_runtime.phone.provider",
    "PhoneRequest": "fusion_runtime.phone.provider",
    "PipelineOrchestrator": "fusion_runtime.engine",
    "run_single_turn": "fusion_runtime.engine",
}
__all__ = list(_EXPORTS)

if TYPE_CHECKING:  # let editors and type checkers see the real names
    from fusion_runtime.agent import LLM, STT, TTS, VAD, Agent, Turns, load_agent
    from fusion_runtime.config import (
        DEVELOPMENT_CONFIG,
        HYBRID_CONFIG,
        PRODUCTION_CONFIG,
        LLMConfig,
        PipelineConfig,
        Provider,
        STTConfig,
        TTSConfig,
        TurnDetectionConfig,
        VADConfig,
    )
    from fusion_runtime.engine import PipelineOrchestrator, run_single_turn
    from fusion_runtime.phone.provider import PhoneCall, PhoneProvider, PhoneRequest
    from fusion_runtime.tools import Tool, hang_up, tool, transfer_to
    from fusion_runtime_core.call import Call, current_call
    from fusion_runtime_core.contract.stt import TranscribePace
    from fusion_runtime_core.contract.turn import Wait, WaitRule
    from fusion_runtime_core.langgraph_brain import LangGraphBrain
    from fusion_runtime_core.speech import FunctionSTT, FunctionTTS
    from fusion_runtime_core.turns.numbers import NumbersReadOut
    from fusion_runtime_core.turns.pace import SteadyPace


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'fusion_runtime' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value  # cache so the lookup happens once
    return value
