"""Any function as speech-to-text or text-to-speech: Apple speech, a cloud API, a model you load.

    from fusion_runtime_core import FunctionSTT, FunctionTTS, VoiceEngine

    async def transcribe(pcm16: bytes) -> str:          # 16-bit mono PCM, 16 kHz
        return await my_recogniser(pcm16)

    async def synthesize(text: str):                    # 16-bit mono PCM at the rate you give
        async for pcm in my_voice.stream(text):
            yield pcm

    engine = VoiceEngine(stt=FunctionSTT(transcribe), tts=FunctionTTS(synthesize, sample_rate=24000), llm=...)

Plain functions work too (`def transcribe(pcm16): ...`): they run in a worker thread, so a slow
one never holds up other conversations. Speech-to-text may take a `language` argument, and return
a `Transcript` instead of the text. Text-to-speech may return all the audio at once (bytes), or
yield it in pieces of any size; long audio is sent on in 100 ms pieces either way, so talking over the agent
stops it within 100 ms. A function that raises fails that one request: the engine reports it, and
the conversation goes on.
"""
import asyncio
import inspect
from typing import Any, AsyncIterator, Callable, List, Optional, Sequence

from fusion_runtime_core.contract.common import (
    AdapterError,
    Cancelled,
    Capabilities,
    ModelSpec,
    RuntimeFailure,
)
from fusion_runtime_core.contract.stt import STTRequest, STTResult, STTRuntime, Transcript
from fusion_runtime_core.contract.tts import AudioChunk, TTSRequest, TTSRuntime

PIECE_S = 0.1  # audio is sent on in pieces this long, so a cut-in stops it quickly


def _name(fn: Callable, given: Optional[str]) -> str:
    return given or getattr(fn, "__qualname__", None) or type(fn).__name__


def _takes(fn: Callable, parameter: str) -> bool:
    try:
        parameters = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == parameter or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)


def _failure(e: BaseException, fn_name: str) -> AdapterError:
    if isinstance(e, AdapterError):
        return e
    failure = RuntimeFailure(f"{fn_name} failed: {type(e).__name__}: {e}")
    failure.__cause__ = e
    return failure


class FunctionSTT(STTRuntime):
    """A function from audio (16-bit mono PCM bytes, 16 kHz) to the words in it, as speech-to-text.

    fn               fn(pcm16) or fn(pcm16, language=...): returns the text, or a Transcript
    max_concurrency  requests at once; more wait their turn (a cloud API's limit, a model's)
    """

    def __init__(self, fn: Callable[..., Any], *, max_concurrency: int = 4, name: Optional[str] = None) -> None:
        if not callable(fn):
            raise TypeError(f"FunctionSTT takes a function, got {type(fn).__name__}")
        self.fn, self.name = fn, _name(fn, name)
        super().__init__(ModelSpec(stage="stt", runtime="function", model=self.name))
        self._capabilities = Capabilities(sample_rate=16000, streaming_output=False,
                                          max_concurrency=max_concurrency)
        self._is_async = inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(type(fn).__call__)
        self._takes_language = _takes(fn, "language")

    @property
    def capabilities(self) -> Capabilities:
        return self._capabilities

    async def load(self) -> None:
        pass

    async def transcribe(self, requests: Sequence[STTRequest]) -> List[STTResult]:
        return list(await asyncio.gather(*(self._one(request) for request in requests)))

    async def _one(self, request: STTRequest) -> STTResult:
        kwargs = {"language": request.language} if self._takes_language else {}
        try:
            request.cancel.raise_if_cancelled()
            if self._is_async:
                result = await self.fn(request.audio, **kwargs)
            else:
                result = await asyncio.to_thread(self.fn, request.audio, **kwargs)
            if inspect.isawaitable(result):  # an object whose __call__ returns a coroutine
                result = await result
        except asyncio.CancelledError:
            raise
        except Exception as e:
            return _failure(e, self.name)
        if isinstance(result, Transcript):
            return result
        if result is None:
            result = ""
        if not isinstance(result, str):
            return RuntimeFailure(f"{self.name} returned {type(result).__name__}; return the text, or a Transcript")
        return Transcript(text=result.strip(), language=request.language)


class FunctionTTS(TTSRuntime):
    """A function from text to speech (16-bit mono PCM bytes), as text-to-speech.

    fn               fn(text) or fn(text, voice=..., speed=...): returns the audio, or yields it in pieces
    sample_rate      the rate of the audio fn makes; the engine resamples it for the caller
    max_concurrency  requests at once; more wait their turn
    """

    def __init__(self, fn: Callable[..., Any], *, sample_rate: int, max_concurrency: int = 4,
                 voices: Sequence[str] = (), name: Optional[str] = None) -> None:
        if not callable(fn):
            raise TypeError(f"FunctionTTS takes a function, got {type(fn).__name__}")
        if not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError(f"FunctionTTS(sample_rate=...) is the rate of the audio fn makes, got {sample_rate!r}")
        self.fn, self.name = fn, _name(fn, name)
        super().__init__(ModelSpec(stage="tts", runtime="function", model=self.name))
        self._capabilities = Capabilities(sample_rate=sample_rate, voices=tuple(voices),
                                          max_concurrency=max_concurrency)
        self._options = [option for option in ("voice", "speed") if _takes(fn, option)]

    @property
    def capabilities(self) -> Capabilities:
        return self._capabilities

    async def load(self) -> None:
        pass

    async def synthesize(self, request: TTSRequest) -> AsyncIterator[AudioChunk]:
        kwargs = {option: getattr(request, option) for option in self._options}
        rate = self._capabilities.sample_rate
        piece = max(2, int(rate * PIECE_S) * 2)
        carry = b""  # half a sample: a network stream is cut anywhere, and a sample is two bytes
        try:
            async for pcm in self._audio(request.text, kwargs):
                if isinstance(pcm, AudioChunk):
                    pcm = pcm.pcm  # its own rate is ignored: one rate per runtime, given above
                if not isinstance(pcm, (bytes, bytearray, memoryview)):
                    raise RuntimeFailure(f"{self.name} gave {type(pcm).__name__}; give 16-bit mono PCM bytes")
                pcm = carry + bytes(pcm)
                whole = len(pcm) - len(pcm) % 2
                pcm, carry = pcm[:whole], pcm[whole:]
                for start in range(0, len(pcm), piece):
                    request.cancel.raise_if_cancelled()
                    yield AudioChunk(pcm=pcm[start:start + piece], sample_rate=rate)
        except (asyncio.CancelledError, Cancelled):
            raise
        except Exception as e:
            raise _failure(e, self.name) from e

    async def _audio(self, text: str, kwargs: dict) -> AsyncIterator[Any]:
        """Whatever fn makes, as pieces of audio, without blocking the event loop."""
        fn = self.fn
        if inspect.isasyncgenfunction(fn):
            async for pcm in fn(text, **kwargs):
                yield pcm
            return
        if inspect.iscoroutinefunction(fn):
            result = await fn(text, **kwargs)
        else:
            result = await asyncio.to_thread(fn, text, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        if hasattr(result, "__aiter__"):
            async for pcm in result:
                yield pcm
        elif isinstance(result, (bytes, bytearray, memoryview, AudioChunk)):
            yield result
        elif hasattr(result, "__iter__"):  # a plain generator: each piece is made in a worker thread
            pieces = iter(result)
            done = object()
            while (pcm := await asyncio.to_thread(next, pieces, done)) is not done:
                yield pcm
        elif result is not None:
            yield result  # reported as the wrong type above
