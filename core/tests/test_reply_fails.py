"""What the caller hears when a reply can't be made. Real engine and voice detector, fake models."""
import asyncio
import time

import numpy as np
import pytest
from test_call import RATE, SETTINGS, SPEECH, mic

from fusion_runtime_core import Call, EngineSettings, FunctionSTT, FunctionTTS, TurnSettings, Voice
from fusion_runtime_core.call import KEEPS_FAILING

SORRY = "Sorry, could you say that again?"
LATER = "Please call us later."


class Line:
    """One conversation played in real time. `fails(n)` says whether the brain's nth answer fails."""

    def __init__(self, fails=lambda n: False, *, stt_fails=lambda: False, tts_fails=lambda: False, ends=lambda n: False,
                 seconds=0.6, settings=SETTINGS, **words):
        self.asked, self.said, self.events, self.made = [], [], [], []
        self.until, self.over_at = 0.0, None

        async def brain(messages, turn):
            self.asked.append([(m.role, m.content) for m in messages])
            n = len(self.asked)
            if fails(n):
                raise ConnectionError("429 from the model")
            yield f"Answer {n}."
            if ends(n):
                turn.call.end()

        async def transcribe(pcm16):
            if stt_fails():
                raise ConnectionError("503 from the speech API")
            return "where is my order"

        async def synthesize(text):
            if tts_fails():
                raise ConnectionError("503 from the voice API")
            self.made.append(text.strip())
            yield np.full(int(RATE * seconds), 2000, dtype=np.int16).tobytes()

        self.call = Call()
        self.voice = Voice(brain, stt=FunctionSTT(transcribe), tts=FunctionTTS(synthesize, sample_rate=RATE),
                           settings=settings, **words)

    def hear(self, event):
        self.events.append(event)
        if event["type"] == "interrupted":
            self.until = 0.0
        if event["type"] == "response" and event.get("is_final"):
            self.said.append(event["text"].strip())

    async def run(self, audio):
        async with asyncio.timeout(25):
            try:
                async for pcm in self.voice.run(audio, call=self.call, on_event=self.hear,
                                                playing=lambda: time.monotonic() < self.until):
                    self.until = max(self.until, time.monotonic()) + len(pcm) / 2 / self.voice.output_rate
            finally:
                self.over_at = time.monotonic()
                await self.voice.close()
        return self

    def count(self, kind):
        return sum(event["type"] == kind for event in self.events)


async def test_the_caller_is_asked_to_say_it_again_and_is_then_answered():
    line = await Line(fails=lambda n: n == 1, if_reply_fails=SORRY).run(mic(SPEECH, 2.0, SPEECH, 1.5, then_wait=False))
    assert line.said == [SORRY, "Answer 2."] and line.count("error") == 1
    # the model isn't told of the turn that failed, or of the apology
    assert line.asked[1] == [("user", "where is my order")]


async def test_without_it_nothing_is_said_as_before():
    line = await Line(fails=lambda n: n == 1).run(mic(SPEECH, 2.0, SPEECH, 1.5, then_wait=False))
    assert line.said == ["Answer 2."] and line.count("error") == 1


async def test_it_is_said_when_the_callers_words_are_what_was_lost():
    line = Line(stt_fails=lambda: line.count("error") == 0, if_reply_fails=SORRY)
    await line.run(mic(SPEECH, 2.5, SPEECH, 1.5, then_wait=False))
    assert line.said == [SORRY, "Answer 1."]


async def test_it_is_ready_made_so_it_is_said_with_the_speech_service_down():
    line = Line(tts_fails=lambda: bool(line.asked), if_reply_fails=SORRY)
    await line.run(mic(SPEECH, 2.0, then_wait=False))
    assert line.said[-1] == SORRY and line.made[0] == SORRY and "Answer 1." not in line.made
    assert line.until > 0, "the caller heard nothing"


async def test_after_the_goodbye_the_call_ends_instead():
    """They said "okay" as the goodbye ended, and the reply to that failed (1 Jan, a daily limit)."""
    line = await Line(fails=lambda n: n == 2, ends=lambda n: n == 1, seconds=3.0,
                      if_reply_fails=SORRY).run(mic(SPEECH, 1.5, SPEECH))
    assert len(line.asked) == 2 and line.said == ["Answer 1."]
    assert line.call.ended and line.count("ended") == 1


async def test_a_reply_after_the_goodbye_makes_it_an_ordinary_call_again():
    line = await Line(fails=lambda n: n == 3, ends=lambda n: n == 1, seconds=3.0, if_reply_fails=SORRY).run(
        mic(SPEECH, 1.5, SPEECH, 4.5, SPEECH, 1.5, then_wait=False))
    assert line.said == ["Answer 1.", "Answer 2.", SORRY] and not line.call.ended


@pytest.mark.parametrize("given, said", [({}, KEEPS_FAILING), ({"if_replies_keep_failing": LATER}, LATER)])
async def test_replies_that_keep_failing_end_the_call_once_that_has_been_heard(given, said):
    settings = EngineSettings(turn_detection=TurnSettings(min_silence_ms=400, max_failed_turns=2))
    line = Line(fails=lambda n: True, settings=settings, seconds=1.5, if_reply_fails=SORRY, **given)
    with pytest.raises(Exception, match="429 from the model") as failure:
        await line.run(mic(SPEECH, 3.0, SPEECH, 1.0, SPEECH))  # the last is over the goodbye, which isn't cut off
    assert line.said == [SORRY, said] and line.count("interrupted") == 0
    assert 0 <= line.over_at - line.until < 1.0, "the call ended before the goodbye was heard, or long after"
    assert failure.value.fusion_turn_id == "t2"


async def test_talking_over_it_stops_it_and_is_answered():
    line = await Line(fails=lambda n: n == 1, seconds=3.0, if_reply_fails=SORRY).run(
        mic(SPEECH, 1.5, SPEECH, 1.5, then_wait=False))
    assert line.count("interrupted") == 1 and line.said == [SORRY, "Answer 2."]


async def test_someone_already_speaking_again_is_listened_to_instead():
    line = Line(if_reply_fails=SORRY)
    speaking_again = asyncio.Event()

    async def slow_to_fail(messages, turn):
        line.asked.append(messages[-1].content)
        if len(line.asked) == 1:
            await speaking_again.wait()
            raise ConnectionError("429 from the model")
        yield "Here it is."

    async def audio():
        async for frame in mic(SPEECH, 1.2, then_wait=False):
            yield frame
        for i, start in enumerate(range(0, len(SPEECH), 640)):
            if i == 12:  # 240 ms in: heard, and not yet long enough to count as cutting in
                speaking_again.set()
            yield SPEECH[start:start + 640]
            await asyncio.sleep(0.02)
        async for frame in mic(1.5, then_wait=False):
            yield frame

    line.voice = Voice(slow_to_fail, stt=line.voice._stt, tts=line.voice._tts, settings=SETTINGS, if_reply_fails=SORRY)
    await line.run(audio())
    assert line.said == ["Here it is."] and line.count("error") == 1


async def test_a_greeting_that_fails_asks_nobody_to_repeat_themselves():
    line = Line(if_reply_fails=SORRY, greeting="Hello.")
    original = line.voice._tts.synthesize

    async def synthesize(request):
        if "Hello" in request.text:
            raise ConnectionError("503 from the voice API")
        async for chunk in original(request):
            yield chunk

    line.voice._tts.synthesize = synthesize
    await line.run(mic(0.8, then_wait=False))
    assert line.said == ["Hello."] and line.count("error") == 1


def test_the_words_are_checked():
    def voice(**words):
        return Voice(lambda m: "hi", stt=FunctionSTT(lambda a: ""), tts=FunctionTTS(lambda t: b"", sample_rate=RATE), **words)

    with pytest.raises(ValueError, match="if_reply_fails must be the words"):
        voice(if_reply_fails=" ")
    with pytest.raises(ValueError, match="goes with if_reply_fails"):
        voice(if_replies_keep_failing=LATER)
    with pytest.raises(ValueError, match="can't use {{variables}}"):
        voice(if_reply_fails="Sorry {{name}}, say that again?")
