"""The call itself: who is calling, and the agent hanging up. Real engine and voice detector, fake models."""
import asyncio
import contextlib
import threading
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from fusion_runtime_core import (
    BrainLLM,
    Call,
    EngineSettings,
    FunctionSTT,
    FunctionTTS,
    TurnSettings,
    Voice,
    VoiceEngine,
    current_call,
    hang_up,
    tool,
)
from fusion_runtime_core.contract import (
    Capabilities,
    LLMChunk,
    LLMRequest,
    LLMRuntime,
    Message,
    ToolCall,
)
from fusion_runtime_core.contract.common import ModelSpec
from fusion_runtime_core.engine import orchestrator
from fusion_runtime_core.tools import ToolError

RATE = 24000
SETTINGS = EngineSettings(turn_detection=TurnSettings(min_silence_ms=400))
with wave.open(str(Path(__file__).parent / "fixtures" / "hello.wav")) as w:
    SPEECH = w.readframes(w.getnframes())


async def mic(*parts, then_wait=True):
    """Recordings (bytes) and silences (seconds) in real time, then silence for as long as the call lasts."""
    for part in (*parts, *([20.0] if then_wait else [])):
        pcm = part if isinstance(part, bytes) else bytes(int(16000 * part) * 2)
        for i in range(0, len(pcm), 640):
            yield pcm[i:i + 640]
            await asyncio.sleep(0.02)


async def transcribe(pcm16: bytes) -> str:
    return "that is all thank you"


def speaks(seconds):
    async def synthesize(text: str):
        yield np.full(int(RATE * seconds), 2000, dtype=np.int16).tobytes()
    return FunctionTTS(synthesize, sample_rate=RATE)


def make_voice(brain, seconds=1.0, **kwargs) -> Voice:
    return Voice(brain, stt=FunctionSTT(transcribe), tts=speaks(seconds), settings=SETTINGS, **kwargs)


async def converse(voice, audio, report=True, **kwargs):
    """Run one conversation, playing its audio in real time: (seconds of audio, when playing ended, events)."""
    until, seconds, events = 0.0, 0.0, []

    def hear(event):
        nonlocal until
        events.append(event["type"])
        if event["type"] == "interrupted":
            until = 0.0

    playing = {"playing": lambda: time.monotonic() < until} if report else {}
    async for pcm in voice.run(audio, on_event=hear, **playing, **kwargs):
        length = len(pcm) / 2 / voice.output_rate
        seconds += length
        until = max(until, time.monotonic()) + length
    return seconds, until, events


# ---- ending a call, in an app

@pytest.mark.parametrize("report", [True, False])
async def test_the_agent_hangs_up_once_its_goodbye_has_been_heard(report):
    async def brain(messages, turn):
        yield "Goodbye!"
        turn.call.end()

    call = Call()
    voice = make_voice(brain)
    seconds, until, events = await converse(voice, mic(SPEECH), report=report, call=call)
    late = time.monotonic() - until
    await voice.close()
    assert seconds == pytest.approx(1.0, abs=0.01) and 0 <= late < 1.0
    assert events[-1] == "ended" and call.ended and not call.ending


async def test_talking_over_the_goodbye_keeps_the_call_going():
    asked = []

    async def brain(messages, turn):
        asked.append(turn.call.ending)
        yield "Goodbye!"
        turn.call.end()

    call = Call()
    voice = make_voice(brain, seconds=3.0)
    _, _, events = await converse(voice, mic(SPEECH, 2.0, SPEECH), call=call)  # talks over the first goodbye
    await voice.close()
    assert asked == [False, False]  # asked again, on a call that was no longer ending
    assert events.count("interrupted") == 1 and events.count("ended") == 1 and call.ended


async def speaks_as_it_ends(goodbye="Goodbye!", hears="that is all thank you", said=SPEECH):
    """A caller who starts to speak in the last moment of the first goodbye: (times the brain was asked,
    events, how long after that goodbye the call lasted). `hears` is what's transcribed of it."""
    asked, over, speaking = [], None, False

    async def brain(messages, turn):
        asked.append(messages[-1].content)
        yield goodbye
        turn.call.end()

    async def hear_it(pcm16):
        return hears if speaking else "what time do you open"

    async def caller():
        nonlocal speaking
        async for frame in mic(SPEECH, then_wait=False):
            yield frame
        while over is None or time.monotonic() < over - 0.1:
            yield bytes(640)
            await asyncio.sleep(0.02)
        speaking = True
        async for frame in mic(said):
            yield frame

    voice = Voice(brain, stt=FunctionSTT(hear_it), tts=speaks(1.5), settings=SETTINGS)
    call, until, events = Call(), 0.0, []
    async with asyncio.timeout(25):
        async for pcm in voice.run(caller(), call=call, playing=lambda: time.monotonic() < until,  # noqa: B023
                                   on_event=lambda event: events.append(event["type"])):
            until = max(until, time.monotonic()) + len(pcm) / 2 / voice.output_rate
            if len(asked) == 1:
                over = until
    lasted = time.monotonic() - over
    await voice.close()
    assert events.count("ended") == 1 and call.ended
    return asked, events, lasted


async def test_a_caller_who_starts_to_speak_as_the_goodbye_ends_is_heard_out():
    asked, events, _ = await speaks_as_it_ends(hears="wait, one more thing")
    assert asked == ["what time do you open", "wait, one more thing"]
    assert "interrupted" not in events  # the goodbye had been heard: there was nothing to cut off


@pytest.mark.parametrize("sound", ["no words", "a click", "its own voice"])
async def test_a_sound_as_the_goodbye_ends_does_not_keep_the_call_open(sound):
    goodbye = "Thank you for calling, goodbye and have a lovely day."
    hears = {"no words": "", "a click": "you", "its own voice": goodbye}[sound]
    said = SPEECH[len(SPEECH) // 4:len(SPEECH) // 4 + 6400] if sound == "a click" else SPEECH
    asked, _, lasted = await speaks_as_it_ends(goodbye, hears, said)
    assert len(asked) == 1 and lasted < 3.0


async def test_noise_that_never_stops_does_not_keep_the_call_open(monkeypatch):
    monkeypatch.setattr(orchestrator, "STILL_SPEAKING_LIMIT_S", 1.0)
    asked, _, lasted = await speaks_as_it_ends(hears="", said=SPEECH * 8)
    assert len(asked) == 1 and lasted < 2.5


async def test_an_app_can_end_a_call_while_the_person_is_speaking():
    call = Call()
    voice = make_voice(lambda messages: "never asked")
    await voice.load()
    run = asyncio.create_task(converse(voice, mic(SPEECH * 4), call=call))
    await asyncio.sleep(1.0)
    started = time.monotonic()
    call.end()  # nothing is being said, so there are no last words to answer
    _, _, events = await asyncio.wait_for(run, 2.0)
    assert time.monotonic() - started < 0.5 and "ended" in events and call.ended
    await voice.close()


async def test_cutting_in_while_the_goodbye_is_still_being_made_keeps_the_call_going():
    asked = []

    async def brain(messages, turn):
        asked.append(len(messages))
        turn.call.end()
        yield "Goodbye, and thank you. "
        await asyncio.sleep(3.0 if len(asked) == 1 else 0)
        yield "Have a nice day."

    voice = make_voice(brain, seconds=0.5)
    _, _, events = await converse(voice, mic(SPEECH, 1.2, SPEECH))
    await voice.close()
    assert len(asked) == 2 and events.count("ended") == 1


@pytest.mark.parametrize("from_thread", [False, True])
async def test_an_app_can_end_a_call_that_is_just_listening(from_thread):
    call = Call(info={"user_id": 42})
    voice = make_voice(lambda messages: "never asked")
    await voice.load()
    run = asyncio.create_task(converse(voice, mic(), call=call))
    await asyncio.sleep(0.3)
    started = time.monotonic()
    threading.Thread(target=call.end).start() if from_thread else call.end()
    seconds, _, events = await asyncio.wait_for(run, 2.0)
    assert time.monotonic() - started < 0.5 and seconds == 0 and events == ["ended"]
    call.end()  # already over: nothing happens
    await voice.close()


async def test_a_greeting_is_said_in_full_when_the_call_was_ended_before_it_began():
    call = Call()
    call.end()
    voice = make_voice(lambda messages: "never asked", greeting="We are closed today.")
    seconds, until, events = await converse(voice, mic(), call=call)
    assert seconds == pytest.approx(1.0, abs=0.01) and time.monotonic() >= until and events[-1] == "ended"
    await voice.close()


async def test_a_client_stuck_on_playing_does_not_hold_the_line_for_ever(monkeypatch):
    monkeypatch.setattr(orchestrator, "STILL_PLAYING_LIMIT_S", 0.5)

    async def brain(messages, turn):
        turn.call.end()
        yield "Goodbye!"

    voice = make_voice(brain, seconds=0.2)
    async with contextlib.aclosing(voice.run(mic(SPEECH), playing=lambda: True)) as audio:
        await asyncio.wait_for(_drain(audio), 8.0)
    await voice.close()


async def _drain(audio):
    async for _ in audio:
        pass


async def test_the_person_leaving_is_not_the_agent_ending_it():
    call = Call()
    voice = make_voice(lambda messages: "Okay.", seconds=0.1)
    _, _, events = await converse(voice, mic(SPEECH, 1.0, then_wait=False), call=call)
    await voice.close()
    assert "ended" not in events and not call.ended


async def test_a_call_is_one_conversation():
    call = Call()
    voice = make_voice(lambda messages: "Okay.")
    await converse(voice, mic(0.1, then_wait=False), call=call)
    with pytest.raises(ValueError, match="already been used"):
        await converse(voice, mic(0.1, then_wait=False), call=call)
    with pytest.raises(TypeError, match="call="):
        await converse(voice, mic(0.1, then_wait=False), call={"user_id": 1})
    await voice.close()


def test_a_callers_number_is_not_shown_when_a_call_is_printed():
    assert "5550100" not in repr(Call("+15550100001", "+15550100999", info={"phone": "+15550100001"}))


# ---- who is calling

@pytest.mark.parametrize("kind", ["async", "plain", "plain iterator"])
async def test_a_brain_and_what_it_calls_know_whose_call_it_is(kind):
    seen = []

    def deeper():
        seen.append(current_call().info["user_id"])

    async def async_brain(messages, turn):
        assert turn.call.id == turn.session_id
        deeper()
        yield "Okay."
        deeper()

    def plain(messages):
        deeper()
        return "Okay."

    def plain_iterator(messages):
        deeper()
        yield "Okay."
        deeper()

    brain = {"async": async_brain, "plain": plain, "plain iterator": plain_iterator}[kind]
    voice = make_voice(brain, seconds=0.1)

    async def talk(user_id):
        await converse(voice, mic(SPEECH, 1.0, then_wait=False), call=Call(info={"user_id": user_id}))

    await asyncio.gather(talk(1), talk(2))  # two people at once, each with their own
    await voice.close()
    assert sorted(seen) == ([1, 2] if kind == "plain" else [1, 1, 2, 2])
    assert current_call() is None


@pytest.mark.parametrize("is_async", [True, False])
async def test_a_langgraph_tool_can_see_the_caller_and_end_the_call(is_async):
    pytest.importorskip("langgraph")
    from test_langgraph_brain import AIMessage, InMemorySaver, lc_tool, model, react_graph

    def finish() -> str:
        """Finish the call."""
        call = current_call()
        call.end()
        return f"done for {call.caller}"

    async def finish_async() -> str:
        """Finish the call."""
        return finish()

    llm = model(AIMessage(content="", tool_calls=[{"name": "finish", "args": {}, "id": "c1"}]), "Goodbye!")
    the_tool = lc_tool("finish")(finish_async if is_async else finish)
    call = Call("+15550100001")
    voice = make_voice(react_graph(llm, [the_tool], InMemorySaver()), seconds=0.2)
    _, _, events = await converse(voice, mic(SPEECH), call=call)
    await voice.close()
    assert ("tool", "done for +15550100001") in llm.seen[1]
    assert events[-1] == "ended" and call.ended


async def test_a_tool_gets_the_call_and_the_model_never_sees_it():
    @tool
    async def my_orders(call: Call, status: str = "open") -> str:
        """The caller's orders."""
        return f"{status} orders of {call.caller}"

    @tool
    def plain(call: Optional[Call] = None) -> str:
        """A plain function."""
        assert current_call() is call
        return call.caller

    call = Call("+15550100001")
    assert list(my_orders.parameters["properties"]) == ["status"] and "required" not in my_orders.parameters
    assert (await my_orders.run('{"status": "late"}', call)).content == "late orders of +15550100001"
    assert (await plain.run("{}", call)).content == "+15550100001"
    assert await my_orders(call) == "open orders of +15550100001"  # still the plain function
    refused = await my_orders.run('{"call": {"caller": "+1999"}}', call)  # a model can't pretend to be someone
    assert not refused.ok and refused.error == "bad_arguments"
    assert (await my_orders.run("{}")).ok  # run on its own, in a test: a Call with nobody in it


async def test_a_parameter_merely_named_call_is_the_models():
    @tool
    def buy(call: str) -> str:
        """Buy a call option."""
        return call

    assert list(buy.parameters["properties"]) == ["call"] and (await buy.run('{"call": "X"}', Call())).content == "X"
    with pytest.raises(ToolError, match="twice"):
        @tool
        def two(a: Call, b: Call) -> str:
            """Two."""


# ---- hang_up: a model ending the call

class Scripted(LLMRuntime):
    def __init__(self, *replies):
        super().__init__(ModelSpec(stage="llm", runtime="scripted", model="scripted"))
        self.replies, self.requests = list(replies), []

    capabilities = Capabilities(tools=True, max_concurrency=4)

    async def load(self): ...

    async def close(self): ...

    async def generate(self, request: LLMRequest):
        self.requests.append(request)
        words, *tools = self.replies.pop(0)
        if words:
            yield LLMChunk(text=words)
        yield LLMChunk(finish_reason="tool_calls" if tools else "stop",
                       tool_calls=tuple(ToolCall(f"c{i}", name, "{}") for i, name in enumerate(tools)))


async def run_engine(llm, *audio, tools=(hang_up,)):
    engine = VoiceEngine(SETTINGS, stt=FunctionSTT(transcribe), llm=llm, tts=speaks(0.3))
    await engine.initialize()
    call, events, seconds = Call(), [], 0.0
    async for pcm in engine.run_pipeline(mic(*audio), "", tools=tools, call=call, on_event=events.append):
        seconds += len(pcm) / 2 / RATE
    await engine.shutdown()
    said = [e["text"] for e in events if e["type"] == "response" and e["is_final"]]
    return call, said, seconds


async def test_a_goodbye_said_with_the_hang_up_is_said_once():
    llm = Scripted(["Goodbye!", "hang_up"])
    call, said, seconds = await run_engine(llm, SPEECH)
    assert call.ended and said == ["Goodbye!"] and len(llm.requests) == 1
    assert seconds == pytest.approx(0.3, abs=0.01)


async def test_a_hang_up_without_words_is_followed_by_a_goodbye():
    llm = Scripted(["", "hang_up"], ["Goodbye!"])
    call, said, _ = await run_engine(llm, SPEECH)
    assert call.ended and said == ["Goodbye!"]
    assert llm.requests[1].tools == () and "ends after your next words" in llm.requests[1].messages[-1].content


async def test_a_tool_of_your_own_that_ends_the_call_has_its_result_said_first():
    @tool
    def place_order(call: Call) -> str:
        """Place the order."""
        call.end()
        return "order 1042 placed"

    llm = Scripted(["Let me do that.", "place_order"], ["Order 1042 is placed. Goodbye!"])
    call, said, _ = await run_engine(llm, SPEECH, tools=(place_order,))
    assert call.ended and said == ["Let me do that. Order 1042 is placed. Goodbye!"]


async def test_a_tool_that_hangs_up_after_the_caller_cut_in_does_not_end_the_call():
    ran = []

    @tool
    async def place_order(call: Call) -> str:
        """Place the order."""
        ran.append(call)
        if len(ran) == 1:
            await asyncio.sleep(1.6)  # they start talking meanwhile, and then it asks to end the call
        call.end()
        return "placed"

    llm = Scripted(["One moment.", "place_order"], ["", "place_order"], ["Goodbye!"])
    call, said, _ = await run_engine(llm, SPEECH, 0.8, SPEECH, tools=(place_order,))
    assert len(ran) == 2 and len(llm.requests) == 3  # they were answered, and only then did it hang up
    assert call.ended and said[-1] == "Goodbye!"


async def test_a_brain_wrapped_by_hand_still_works_without_a_call():
    async def brain(messages, turn):
        assert turn.call is None and current_call() is None
        yield "Okay."

    request = LLMRequest(messages=[Message(role="user", content="hi")])
    assert [c.text async for c in BrainLLM(brain).generate(request)] == ["Okay.", ""]
