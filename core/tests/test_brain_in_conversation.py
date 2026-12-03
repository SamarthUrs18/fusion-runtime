"""A brain inside a real conversation: what it is told, how it is stopped, what it may block.

Real voice detection on a real recording; speech to text and text to speech are the fakes.
"""
import asyncio
import wave
from pathlib import Path

import numpy as np
import pytest

from fusion_runtime_core import BrainLLM, EngineSettings, TurnSettings, VADSettings, VoiceEngine
from fusion_runtime_core.testing.fakes import FakeSTTRuntime, FakeTTSRuntime, fake_spec

FIXTURES = Path(__file__).parent / "fixtures"


def _speech() -> bytes:
    with wave.open(str(FIXTURES / "hello.wav")) as w:
        return w.readframes(w.getnframes())


SPEECH = _speech()  # 1.7 s; the fake recogniser "hears" it as "27904 samples" and so on


def _silence(seconds: float, rate: int = 16000) -> bytes:
    return bytes(int(rate * seconds) * 2)


async def _mic(pcm: bytes, rate: int = 16000):
    """A microphone at real time, 20 ms a chunk."""
    size = int(rate * 0.02) * 2
    for i in range(0, len(pcm), size):
        yield pcm[i:i + size]
        await asyncio.sleep(0.02)


def _engine(brain, **settings) -> VoiceEngine:
    return VoiceEngine(
        EngineSettings(turn_detection=TurnSettings(min_silence_ms=400), **settings),
        stt=FakeSTTRuntime(fake_spec("stt", step_s=0)),
        llm=BrainLLM(brain),
        tts=FakeTTSRuntime(fake_spec("tts", step_s=0, sample_rate=16000)),
    )


async def _converse(engine: VoiceEngine, audio, **kwargs) -> bytes:
    await engine.initialize()
    out = bytearray()
    try:
        async for pcm in engine.run_pipeline(audio, system_prompt="s", **kwargs):
            out.extend(pcm)
    finally:
        await engine.shutdown()
    return bytes(out)


async def test_a_48_khz_microphone_is_heard_like_a_16_khz_one():
    async def heard_at(rate: int, audio: bytes):
        heard = []

        async def brain(messages):
            heard.append(messages[-1].content)
            yield "x."

        await _converse(_engine(brain, sample_rate=rate), _mic(audio, rate))
        return heard

    at_16k = await heard_at(16000, SPEECH + _silence(1.5))
    up = np.repeat(np.frombuffer(SPEECH, dtype=np.int16), 3).tobytes()
    at_48k = await heard_at(48000, up + _silence(1.5, 48000))
    assert len(at_16k) == len(at_48k) == 1
    samples = lambda text: int(text.split()[0])  # noqa: E731
    assert abs(samples(at_48k[0]) - samples(at_16k[0])) < 1600  # within 0.1 s of each other


@pytest.mark.parametrize("rate", [0, 4000, 16000.0, "16000"])
async def test_a_microphone_rate_that_cant_work_is_refused_at_start(rate):
    engine = _engine(lambda m: "x", sample_rate=rate)
    with pytest.raises(ValueError, match="sample_rate"):
        await engine.initialize()


def test_voice_detection_has_no_rate_of_its_own():
    with pytest.raises(TypeError):
        VADSettings(sample_rate=8000)
