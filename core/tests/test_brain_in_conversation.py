"""A brain inside a real conversation: what it is told, how it is stopped, what it may block.

Real voice detection on a real recording; speech to text and text to speech are the fakes.
"""
import asyncio
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from fusion_runtime_core import (
    BrainLLM,
    BrainTurn,
    EngineSettings,
    TurnSettings,
    VADSettings,
    VoiceEngine,
)
from fusion_runtime_core.brain import _turn_argument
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


class LoopWatch:
    """The longest the event loop went without running a 10 ms timer."""

    def __init__(self):
        self.worst_ms = 0.0
        self._task = None

    async def __aenter__(self):
        async def beat():
            last = time.perf_counter()
            while True:
                await asyncio.sleep(0.01)
                now = time.perf_counter()
                self.worst_ms = max(self.worst_ms, (now - last - 0.01) * 1000)
                last = now
        self._task = asyncio.create_task(beat())
        return self

    async def __aexit__(self, *exc):
        self._task.cancel()


async def test_two_conversations_at_once_are_told_apart():
    seen = []

    async def brain(messages, turn):
        seen.append(turn)
        yield "ok."

    engine = _engine(brain)
    await engine.initialize()

    async def one():
        async for _ in engine.run_pipeline(_mic(SPEECH + _silence(1.2)), system_prompt="s"):
            pass

    await asyncio.gather(one(), one())
    await engine.shutdown()
    assert len(seen) == 2 and all(isinstance(t, BrainTurn) for t in seen)
    assert seen[0].session_id and seen[0].session_id != seen[1].session_id
    assert seen[0].turn_id and seen[0].replaces is None


async def test_carrying_on_after_a_pause_tells_the_brain_which_turn_it_replaces():
    """The user pauses, the brain is asked, they carry on: the second call replaces the first."""
    calls = []

    async def brain(messages, turn):
        calls.append((turn.turn_id, turn.replaces, messages[-1].content))
        yield "Okay. "
        await asyncio.sleep(0.3)
        yield "Let me do that for you now. "
        await asyncio.sleep(1.0)
        yield "Done."

    await _converse(_engine(brain), _mic(SPEECH + _silence(0.6) + SPEECH + _silence(2.5)))
    (first, _, said_first), (second, replaces, said_both) = calls
    assert replaces == first and second != first
    assert said_both.startswith(said_first) and len(said_both) > len(said_first)


def test_the_turn_is_given_only_to_brains_that_ask_for_it():
    async def plain(messages): ...
    async def positional(messages, context): ...
    async def named(messages, turn): ...
    async def keyword(messages, *, turn): ...
    async def optional_turn(messages, turn=None): ...
    async def other_default(messages, history=None): ...
    def sync_two(messages, context): ...

    class Agent:
        async def __call__(self, messages, turn): ...

        async def respond(self, messages, stream=True): ...

    assert _turn_argument(plain) is None
    assert _turn_argument(positional) == "positional" == _turn_argument(sync_two)
    assert _turn_argument(named) == _turn_argument(keyword) == _turn_argument(optional_turn) == "keyword"
    assert _turn_argument(Agent()) == "keyword"
    assert _turn_argument(other_default) is None, "a defaulted second parameter isn't the turn"
    assert _turn_argument(Agent().respond) is None
    assert _turn_argument(lambda m: "x") is None


async def test_a_brain_with_an_optional_history_parameter_gets_no_turn():
    got = []

    async def brain(messages, history=None):
        got.append(history)
        yield "ok."

    await _converse(_engine(brain), _mic(SPEECH + _silence(1.5)))
    assert got == [None]


async def test_a_plain_function_brain_runs_off_the_event_loop():
    def brain(messages):
        time.sleep(0.6)  # a blocking model call
        return "done."

    async with LoopWatch() as watch:
        audio = await _converse(_engine(brain), _mic(SPEECH + _silence(1.5)))
    assert audio and watch.worst_ms < 150


async def test_a_plain_generator_brain_runs_off_the_event_loop_and_is_closed_when_cut_off():
    log = []

    def brain(messages):
        said = 0
        try:
            for word in ["one", " two", " three", " four", " five."]:
                time.sleep(0.5)
                said += 1
                yield word
        finally:
            log.append(said)  # how far it got when it was closed

    async with LoopWatch() as watch:
        await _converse(_engine(brain), _mic(SPEECH + _silence(1.2) + SPEECH + _silence(3.5)))
    assert watch.worst_ms < 150
    await asyncio.sleep(0.6)  # a piece being made when cut off finishes, then it is closed
    cut_off, answered = log
    assert cut_off < 5 and answered == 5


async def test_plain_function_brains_answer_as_many_at_once_as_the_brain_says_it_can():
    def brain(messages):
        time.sleep(0.5)  # a blocking model call
        return "done."

    from fusion_runtime_core.contract import LLMRequest, Message

    llm = BrainLLM(brain)  # max_concurrency 64
    started, finished = time.monotonic(), []

    async def one():
        async for _ in llm.generate(LLMRequest(messages=[Message("user", "hi")])):
            pass
        finished.append(time.monotonic() - started)

    await asyncio.gather(*(one() for _ in range(8)))
    await llm.close()
    assert max(finished) < 0.9, f"answers queued for threads: {sorted(round(t, 1) for t in finished)}"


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
