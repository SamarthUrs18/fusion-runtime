"""A whole conversation on fusion-runtime-core alone: real voice detection, your own brain.

Speech-to-text and text-to-speech are the fakes (no models); voice detection is the real
bundled Silero, listening to a real recording.
"""
import asyncio
import wave
from pathlib import Path

import pytest

from fusion_runtime_core import BrainLLM, EngineSettings, TurnSettings, VoiceEngine
from fusion_runtime_core.contract import (
    Cancelled,
    CancelToken,
    InvalidRequest,
    LLMRequest,
    Message,
    ToolSpec,
)
from fusion_runtime_core.testing.fakes import FakeSTTRuntime, FakeTTSRuntime, fake_spec

FIXTURES = Path(__file__).parent / "fixtures"
CHUNK = 640  # 20 ms of 16 kHz 16-bit mono


def _speech() -> bytes:
    with wave.open(str(FIXTURES / "hello.wav")) as w:
        return w.readframes(w.getnframes())


async def _mic(pcm: bytes, trailing_silence_s: float = 1.5):
    """A microphone: the recording, then silence, in 20 ms chunks at real time."""
    audio = pcm + bytes(int(16000 * trailing_silence_s) * 2)
    for i in range(0, len(audio), CHUNK):
        yield audio[i:i + CHUNK]
        await asyncio.sleep(0.02)


def _engine(brain) -> VoiceEngine:
    return VoiceEngine(
        EngineSettings(turn_detection=TurnSettings(min_silence_ms=400)),
        stt=FakeSTTRuntime(fake_spec("stt", step_s=0)),
        llm=BrainLLM(brain),
        tts=FakeTTSRuntime(fake_spec("tts", step_s=0, sample_rate=16000)),
    )


async def test_a_spoken_turn_reaches_your_brain_and_its_reply_is_spoken():
    heard = []

    async def brain(messages):
        heard.append([(m.role, m.content) for m in messages])
        yield "Hi there."
        yield " How can I help?"

    engine = _engine(brain)
    await engine.initialize()
    events = []
    try:
        audio = b"".join([chunk async for chunk in engine.run_pipeline(
            _mic(_speech()), system_prompt="You are a test.", on_event=events.append)])
    finally:
        await engine.shutdown()

    assert len(heard) == 1, "one spoken turn, one call to the brain"
    roles = [role for role, _ in heard[0]]
    assert roles[0] == "system" and roles[-1] == "user"
    assert heard[0][-1][1].endswith("samples"), "the fake recogniser's transcript of what was said"
    assert len(audio) > 0, "the reply was spoken"
    replies = [e for e in events if e.get("type") == "response"]
    assert any("How can I help?" in e.get("text", "") for e in replies)


async def test_silence_never_calls_the_brain():
    called = []

    async def brain(messages):
        called.append(messages)
        yield "should not happen"

    engine = _engine(brain)
    await engine.initialize()
    try:
        audio = b"".join([c async for c in engine.run_pipeline(_mic(b"", trailing_silence_s=1.0))])
    finally:
        await engine.shutdown()
    assert called == [] and audio == b""


async def test_an_engine_without_speech_models_says_what_is_missing():
    engine = VoiceEngine(llm=BrainLLM(lambda messages: "hi"))
    with pytest.raises(ValueError, match="stt"):
        await engine.initialize()


# ---- the brain adapter on its own -----------------------------------------------------------

def _request(**kwargs) -> LLMRequest:
    return LLMRequest(messages=[Message("system", "s"), Message("user", "hello")], **kwargs)


async def _reply(llm: BrainLLM, request=None) -> str:
    return "".join([c.text async for c in llm.generate(request or _request())])


@pytest.mark.parametrize("brain", [
    lambda messages: "plain text",
    lambda messages: ["plain", " text"],
    lambda messages: iter(["plain", " text"]),
])
async def test_a_brain_can_return_text_or_pieces(brain):
    assert await _reply(BrainLLM(brain)) == "plain text"


async def test_a_coroutine_brain_works():
    async def brain(messages):
        await asyncio.sleep(0)
        return f"you said {messages[-1].content}"

    assert await _reply(BrainLLM(brain)) == "you said hello"


async def test_the_reply_ends_with_stop():
    chunks = [c async for c in BrainLLM(lambda m: "hi").generate(_request())]
    assert chunks[-1].finish_reason == "stop" and chunks[0].text == "hi"


async def test_an_interruption_stops_the_agent_generator():
    stopped = []
    cancel = CancelToken()

    async def brain(messages):
        try:
            for word in ["one", " two", " three", " four"]:
                yield word
        finally:
            stopped.append(True)

    gen = BrainLLM(brain).generate(_request(cancel=cancel))
    assert (await gen.__anext__()).text == "one"
    cancel.cancel("barge-in")
    with pytest.raises(Cancelled):
        await gen.__anext__()
    assert stopped == [True], "the agent's own generator was closed, so it stops working too"


async def test_tools_belong_to_the_brain():
    with pytest.raises(InvalidRequest):
        await _reply(BrainLLM(lambda m: "x"), _request(tools=(ToolSpec("t", "d", {"type": "object"}),)))


def test_a_brain_must_be_callable():
    with pytest.raises(TypeError):
        BrainLLM("not a function")
