"""How often someone still talking is transcribed: the default, a pace of your own, and slow models."""
import asyncio
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from fusion_runtime_core import (
    BrainLLM,
    FunctionSTT,
    FunctionTTS,
    SteadyPace,
    TranscribePace,
    VoiceEngine,
)
from fusion_runtime_core.contract import Transcript
from fusion_runtime_core.engine.streaming import TurnTranscriber

FIXTURES = Path(__file__).parent / "fixtures"
SECOND = bytes(32000)  # of 16 kHz 16-bit audio


class AtPauses(TranscribePace):
    """Only when the person pauses: one pass per pause, for a slow model nobody watches live."""

    name = "at-pauses"

    def next_after(self, *, took_s, turn_s):
        return None


class Broken(TranscribePace):
    name = "broken"

    def __init__(self, answer):
        self.answer = answer

    def next_after(self, *, took_s, turn_s):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


async def passes(pace, seconds=12, took=0.0, monkeypatch=None):
    """Feed speech a tenth of a second at a time: after how many seconds was each pass made?"""
    made = []
    clock = [0.0]
    monkeypatch.setattr("fusion_runtime_core.engine.streaming.time.perf_counter", lambda: clock[0])

    async def transcribe(pcm):
        made.append(round(len(pcm) / 32000, 1))
        clock[0] += took
        return Transcript(text="words")

    transcriber = TurnTranscriber(transcribe, pace=pace)
    for _ in range(seconds * 10):
        await transcriber.feed(SECOND[:3200])
    return made, transcriber


async def test_a_fast_model_is_asked_every_second_as_before(monkeypatch):
    made, _ = await passes(None, seconds=5, took=0.4, monkeypatch=monkeypatch)
    assert made == [1.0, 2.0, 3.0, 4.0, 5.0]


async def test_a_slow_model_is_asked_less_often_and_never_for_more_than_half_the_time(monkeypatch):
    made, _ = await passes(None, seconds=12, took=2.0, monkeypatch=monkeypatch)
    assert made == [1.0, 5.0, 9.0]


async def test_the_pace_remembers_the_models_speed_in_the_next_turn(monkeypatch):
    made, transcriber = await passes(None, seconds=1, took=2.0, monkeypatch=monkeypatch)
    transcriber.reset()
    for _ in range(39):
        await transcriber.feed(SECOND[:3200])
    assert made == [1.0]
    await transcriber.feed(SECOND[:3200])
    assert made == [1.0, 4.0]


async def test_waiting_for_pauses_still_transcribes_every_word(monkeypatch):
    made, transcriber = await passes(AtPauses(), seconds=6, monkeypatch=monkeypatch)
    assert made == []
    await transcriber.finalize()
    assert made == [6.0]


@pytest.mark.parametrize("answer", [RuntimeError("no"), 0, -1, "soon", True, float("nan"), float("inf")])
async def test_a_broken_pace_is_logged_once_and_the_default_takes_over(monkeypatch, answer):
    logged = []
    monkeypatch.setattr("fusion_runtime_core.engine.streaming.telemetry.emit", lambda name, **f: logged.append((name, f["pace"])))
    made, _ = await passes(Broken(answer), seconds=3, monkeypatch=monkeypatch)
    assert made == [1.0, 2.0, 3.0] and logged == [("stt.pace_failed", "broken")]


async def test_words_being_transcribed_at_a_pause_are_not_asked_for_again_by_speech(monkeypatch):
    release, made = asyncio.Event(), []

    async def transcribe(pcm):
        made.append(len(pcm) / 32000)
        await release.wait()
        return Transcript(text="words")

    transcriber = TurnTranscriber(transcribe)
    transcriber.buffer.extend(SECOND * 3)
    pause = asyncio.create_task(transcriber.finalize())
    await asyncio.sleep(0)
    assert await transcriber.feed(SECOND[:3200]) is None  # 0.1 s of new speech, not 3.1
    release.set()
    await pause
    assert made == [3.0]


def test_settings_that_make_no_sense_are_refused():
    for bad in ({"every_s": 0}, {"every_s": "1"}, {"max_busy": 0}, {"max_busy": 1.5}):
        with pytest.raises(ValueError, match="SteadyPace"):
            SteadyPace(**bad)
    assert SteadyPace(0.5).next_after(took_s=0.1, turn_s=1) == 0.5


# ---- in a conversation

def speech(*names) -> bytes:
    out = []
    for name in names:
        with wave.open(str(FIXTURES / name)) as w:
            samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        loud = np.flatnonzero(np.abs(samples) > 500)
        out.append(samples[loud[0]:loud[-1]])
    return np.concatenate(out).tobytes()


async def converse(pcm: bytes, took: float, pace=None):
    """One turn with a speech model that takes `took` seconds a pass: (what the brain was asked each
    time, seconds from the end of speech to the first time)."""
    asked, ended = [], []

    async def transcribe(audio):
        await asyncio.sleep(took)
        return f"heard {len(audio) / 32000:.1f} seconds of it"

    async def brain(messages):
        asked.append((messages[-1].content, time.monotonic()))
        yield "Okay."

    async def synthesize(text):
        yield bytes(2400)

    async def mic():
        started = time.monotonic()
        audio = pcm + bytes(32000 * 12)
        for sent, i in enumerate(range(0, len(audio), 640), start=1):
            if not ended and i >= len(pcm):
                ended.append(time.monotonic())
            yield audio[i:i + 640]
            await asyncio.sleep(max(0.0, started + sent * 0.02 - time.monotonic()))
            if asked and ended and time.monotonic() - max(asked[-1][1], ended[0]) > 1.0:
                return

    engine = VoiceEngine(stt=FunctionSTT(transcribe), llm=BrainLLM(brain),
                         tts=FunctionTTS(synthesize, sample_rate=24000), transcribe_pace=pace)
    await engine.initialize()
    async for _ in engine.run_pipeline(mic(), system_prompt=""):
        pass
    await engine.shutdown()
    return [text for text, _ in asked], asked[0][1] - ended[0]


async def test_a_slow_model_does_not_fall_behind_the_person_talking():
    """A pass of 1.3 s for every second of speech used to pile up: asked 3 to 5 s after they stopped."""
    asked, delay = await converse(speech("hello.wav", "order_1042.wav"), took=1.3)
    assert len(asked) == 1
    assert delay < 3.1  # at worst a pass that had just started, then the last words, 1.3 s each


@pytest.mark.parametrize("pace", [None, AtPauses()])
async def test_words_coming_late_do_not_end_the_turn_while_they_are_talking(pace):
    """With 2 s a pass, transcripts are seconds apart: that isn't the person having stopped."""
    pcm = speech("hello.wav", "order_1042.wav", "hello.wav", "order_1042.wav", "hello.wav")
    asked, delay = await converse(pcm, took=2.0, pace=pace)
    assert len(asked) == 1 and 0 < delay < 4.8
    assert float(asked[0].split()[1]) > 9  # seconds of speech: all of it, not the first part
