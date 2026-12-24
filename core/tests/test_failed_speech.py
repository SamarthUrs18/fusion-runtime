"""Speech requests that fail, in a real conversation: a hosted speech API answers 503 now and then,
and one of those mustn't leave the agent deaf, or end the call."""
import asyncio
import wave
from pathlib import Path

import pytest

from fusion_runtime_core import (
    BargeInState,
    BrainLLM,
    EngineSettings,
    FunctionSTT,
    FunctionTTS,
    TurnSettings,
    VoiceEngine,
    Wait,
    WaitRule,
)

FIXTURES = Path(__file__).parent / "fixtures"
with wave.open(str(FIXTURES / "hello.wav")) as _w:
    SPEECH = _w.readframes(_w.getnframes())  # 1.7 s
LISTEN = 1.4  # silence after speech: the turn ends and is answered


def _silence(seconds: float) -> bytes:
    return bytes(int(16000 * seconds) * 2)


async def _mic(*parts):
    pcm = b"".join(p if isinstance(p, bytes) else _silence(p) for p in parts)
    for i in range(0, len(pcm), 640):
        yield pcm[i:i + 640]
        await asyncio.sleep(0.02)


class Call:
    """One conversation with speech functions that fail when told to."""

    def __init__(self, stt_fails=lambda n: False, tts_fails=lambda text: False, reply=("Okay.",), wait_rules=None,
                 greeting=None, **turns):
        self.asked, self.events, self.heard, self.said, self.brain_saw = [], [], 0, [], []

        async def transcribe(pcm16):
            self.heard += 1
            if stt_fails(self.heard):
                raise ConnectionError("503 from the speech API")
            return "hello there"

        async def synthesize(text):
            if tts_fails(text):
                raise ConnectionError("503 from the voice API")
            self.said.append(text.strip())
            yield bytes(24000 // 10 * 2)

        async def brain(messages):
            self.asked.append(messages[-1].content)
            self.brain_saw.append([(m.role, m.content) for m in messages])
            for piece in reply:
                yield piece

        self.greeting = greeting
        self.engine = VoiceEngine(
            EngineSettings(turn_detection=TurnSettings(min_silence_ms=300, **turns)),
            stt=FunctionSTT(transcribe), tts=FunctionTTS(synthesize, sample_rate=24000), llm=BrainLLM(brain),
            wait_rules=wait_rules)

    async def run(self, *audio):
        await self.engine.initialize()
        try:
            async for _ in self.engine.run_pipeline(_mic(*audio), system_prompt="", on_event=self.events.append,
                                                    barge_in=BargeInState(), greeting=self.greeting):
                pass
        finally:
            await self.engine.shutdown()
        return self

    @property
    def errors(self):
        return [e for e in self.events if e["type"] == "error"]


async def test_one_failed_transcription_loses_nothing():
    """The first request fails; the same audio is transcribed again, and the caller is answered."""
    call = await Call(stt_fails=lambda n: n == 1).run(SPEECH, LISTEN, SPEECH, LISTEN)
    assert call.asked == ["hello there", "hello there"]
    assert call.said == ["Okay.", "Okay."] and call.errors == []


async def test_a_turn_that_cant_be_transcribed_is_reported_and_the_next_one_is_answered():
    failing = {"on": True}
    call = Call(stt_fails=lambda n: failing["on"])

    async def recovers():
        while not call.errors:
            await asyncio.sleep(0.01)
        failing["on"] = False

    watch = asyncio.create_task(recovers())
    await call.run(SPEECH, LISTEN, SPEECH, LISTEN)
    watch.cancel()
    assert call.asked == ["hello there"], "the second question was never answered"
    [error] = call.errors
    assert error["conversation_continues"] is True and error["turn_id"] == "t1" and error["stage"] == "stt"


async def test_speech_to_text_that_stays_down_ends_the_conversation_with_its_error():
    call = Call(stt_fails=lambda n: True, max_failed_turns=2)
    with pytest.raises(Exception, match="503 from the speech API"):
        await call.run(SPEECH, LISTEN, SPEECH, LISTEN, SPEECH, LISTEN)
    assert call.asked == [] and len(call.errors) == 1


async def test_a_failed_sentence_fails_its_turn_and_the_next_one_is_answered():
    """What was said before it failed is remembered; the sentences after it aren't said out of place."""
    down = {"on": True}

    def fails(text):
        return down["on"] and "Second" in text

    call = Call(tts_fails=fails, reply=("First part.", " Second part.", " Third part."), resume_window_ms=0)

    async def recovers():
        while not call.errors:
            await asyncio.sleep(0.01)
        down["on"] = False

    watch = asyncio.create_task(recovers())
    await call.run(SPEECH, LISTEN, SPEECH, LISTEN)
    watch.cancel()
    assert call.said == ["First part.", "First part.", "Second part.", "Third part."]
    [error] = call.errors
    assert error["stage"] == "tts" and error["turn_id"] == "t1"
    assert call.brain_saw[1] == [("user", "hello there"), ("assistant", "First part."), ("user", "hello there")]


async def test_text_to_speech_that_stays_down_ends_the_conversation_with_its_error():
    call = Call(tts_fails=lambda text: True, max_failed_turns=2)
    with pytest.raises(Exception, match="503 from the voice API"):
        await call.run(SPEECH, LISTEN, SPEECH, LISTEN, SPEECH, LISTEN)
    assert len(call.asked) == 2 and len(call.errors) == 1


async def test_a_greeting_that_cant_be_said_doesnt_end_the_call():
    call = await Call(tts_fails=lambda text: "Hi" in text, greeting="Hi, how can I help?").run(0.3, SPEECH, LISTEN)
    assert [e["stage"] for e in call.errors] == ["tts"]
    assert call.said == ["Okay."]
    assert call.brain_saw == [[("user", "hello there")]], "the brain was told of a greeting nobody heard"


async def test_an_acknowledgement_that_cant_be_said_is_left_out():
    class MmHm(WaitRule):
        def wait(self, transcript, *, acknowledged="", language=None):
            return Wait(600, acknowledge=None if acknowledged else "Mm-hm.", acknowledge_after_ms=200)

    call = await Call(tts_fails=lambda text: "Mm" in text, wait_rules=[MmHm()]).run(SPEECH, 2.0)
    assert call.said == ["Okay."] and call.asked == ["hello there"] and call.errors == []


@pytest.mark.parametrize("answer", [
    Wait(1000, acknowledge="Mm-hm.", acknowledge_after_ms=None), Wait(float("nan")), Wait(400, acknowledge=7), 500,
])
async def test_a_bad_wait_rule_answer_is_skipped_and_the_caller_is_answered(answer):
    class Bad(WaitRule):
        def wait(self, transcript, **_):
            return answer

    call = await Call(wait_rules=[Bad()]).run(SPEECH, LISTEN)
    assert call.asked == ["hello there"] and call.said == ["Okay."]


def test_a_wait_rule_class_is_refused_when_the_engine_is_made():
    from fusion_runtime_core.turns.numbers import NumbersReadOut

    with pytest.raises(TypeError, match=r"NumbersReadOut\(\), not NumbersReadOut"):
        Call(wait_rules=[NumbersReadOut])
    with pytest.raises(TypeError, match="list of rules"):
        Call(wait_rules="numbers")
