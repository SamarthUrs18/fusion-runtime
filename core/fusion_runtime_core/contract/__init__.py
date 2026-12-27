"""The runtime contract: what every STT, LLM and TTS runtime implements.

Runtimes are written per runtime or protocol (llama.cpp, CTranslate2, ONNX,
OpenAI-compatible HTTP), never per model. Check a runtime with
`fusion_runtime.testing.conformance` (in the full `fusion-runtime` package).
"""
from fusion_runtime_core.contract.common import (
    RUNTIME_STAGES,
    STAGES,
    AdapterError,
    AuthFailed,
    Cancelled,
    CancelToken,
    Capabilities,
    Health,
    InvalidRequest,
    ModelNotFound,
    ModelRuntime,
    ModelSpec,
    Overloaded,
    RateLimited,
    Request,
    RuntimeFailure,
    Stage,
    UnsupportedModel,
)
from fusion_runtime_core.contract.llm import (
    LLMChunk,
    LLMRequest,
    LLMRuntime,
    Message,
    ToolCall,
    ToolSpec,
)
from fusion_runtime_core.contract.stt import (
    NoAnswer,
    STTRequest,
    STTResult,
    STTRuntime,
    STTStream,
    TranscribePace,
    Transcript,
)
from fusion_runtime_core.contract.tts import AudioChunk, TTSRequest, TTSRuntime
from fusion_runtime_core.contract.turn import (
    TurnDetector,
    TurnPrediction,
    TurnRequest,
    Wait,
    WaitRule,
)
