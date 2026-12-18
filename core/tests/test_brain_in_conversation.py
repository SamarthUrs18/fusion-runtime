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
    BargeInState,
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


def _engine(brain, turns=None, **settings) -> VoiceEngine:
    return VoiceEngine(
        EngineSettings(turn_detection=TurnSettings(min_silence_ms=400, **(turns or {})), **settings),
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


# ---- what the brain is told ----------------------------------------------------------------------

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


async def test_a_brain_cut_off_while_thinking_is_replaced_even_after_the_resume_window():
    """Cut off before saying anything, its words carry into the next message however late that
    comes: the brain must hear that the earlier turn is replaced."""
    calls = []

    async def brain(messages, turn):
        calls.append((turn.turn_id, turn.replaces, messages[-1].content))
        if len(calls) == 1:
            await asyncio.sleep(6)  # running a tool; the user speaks again 2.6 s after their turn
        yield "Okay."

    await _converse(_engine(brain), _mic(SPEECH + _silence(2.6) + SPEECH + _silence(2.0)))
    (first, _, said_first), (_, replaces, said_both) = calls
    assert replaces == first and said_both.startswith(said_first)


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


# ---- interrupting -----------------------------------------------------------------------------

async def test_talking_over_a_reply_that_is_still_playing_interrupts_it_when_playback_is_reported():
    """Generating counts by itself; audio still playing counts once the app says so."""
    events = []

    async def brain(messages):
        yield "This is the first sentence of a fairly long answer that takes a while to say. "
        yield "And this is the second sentence, which is just as long as the first one was. "

    barge_in = BargeInState()
    engine = _engine(brain)
    await engine.initialize()
    async for _ in engine.run_pipeline(_mic(SPEECH + _silence(0.9) + SPEECH + _silence(1.5)), system_prompt="s",
                                       barge_in=barge_in, on_event=lambda e: events.append(e["type"])):
        barge_in.set_playing(True)  # the app's speaker: still playing what it was given
    await engine.shutdown()
    assert "interrupted" in events


async def test_a_brain_that_is_still_thinking_stops_when_the_user_talks_over_it():
    log = []

    async def brain(messages):
        log.append("called")
        try:
            await asyncio.sleep(6)  # thinking, or running a tool
            yield "Here is a long answer."
        finally:
            log.append(("closed", time.monotonic()))

    def on_event(e):
        if e["type"] == "interrupted":
            log.append(("interrupted", time.monotonic()))

    await _converse(_engine(brain), _mic(SPEECH + _silence(1.2) + SPEECH + _silence(1.5)), on_event=on_event)
    interrupted = next(t for name, t in (x for x in log if isinstance(x, tuple)) if name == "interrupted")
    closed = next(t for name, t in (x for x in log if isinstance(x, tuple)) if name == "closed")
    assert closed - interrupted < 0.5, "the brain was left thinking after the user cut in"



class _SlowTTS(FakeTTSRuntime):
    """Speech that takes a while to make, like Kokoro on a laptop CPU."""

    async def synthesize(self, request):
        await asyncio.sleep(1.5)
        async for chunk in super().synthesize(request):
            yield chunk


async def test_a_sentence_still_being_synthesized_when_the_user_cuts_in_is_never_sent():
    """The reply's text was ready, its first sentence was being turned into speech, and the user
    talked over it. That sentence used to go out after "interrupted", so they heard the old
    answer anyway (found on a CPU Mac, 5 Dec 2026)."""
    log = []

    async def brain(messages):
        yield "This is the answer to what you asked first. "
        yield "It has a second sentence too."

    engine = VoiceEngine(
        EngineSettings(turn_detection=TurnSettings(min_silence_ms=400)),
        stt=FakeSTTRuntime(fake_spec("stt", step_s=0)),
        llm=BrainLLM(brain),
        tts=_SlowTTS(fake_spec("tts", step_s=0, sample_rate=16000)),
    )

    def on_event(e):
        if e["type"] == "interrupted" or (e["type"] == "transcript" and e.get("is_final")):
            log.append((time.monotonic(), e["type"]))

    await engine.initialize()
    try:
        async for _ in engine.run_pipeline(_mic(SPEECH + _silence(0.9) + SPEECH + _silence(4.0)), system_prompt="s",
                                           on_event=on_event):
            log.append((time.monotonic(), "audio"))
    finally:
        await engine.shutdown()
    kinds = [kind for _, kind in log]
    assert "interrupted" in kinds
    cut = kinds.index("interrupted")
    next_turn = kinds.index("transcript", cut) if "transcript" in kinds[cut:] else len(kinds)
    assert "audio" not in kinds[cut:next_turn], f"the interrupted reply was still spoken: {kinds}"
    assert "audio" in kinds[next_turn:], "the next turn should be answered"

async def test_a_reply_cut_off_while_it_plays_is_remembered_as_far_as_it_was_heard():
    """7 Dec 2026: the caller heard "Our return policy is simple." and cut in; the model was told
    it had said the whole answer. Now the history, the final event and the "interrupted" event
    all hold what was heard, and the reply gets one final event, not two."""
    asked, events, cut_off = [], [], []

    async def brain(messages):
        asked.append([(m.role, m.content) for m in messages[1:]])
        cut_off.append([m.cut_off for m in messages if m.role == "assistant"])
        if len(asked) == 1:
            yield "First sentence of the answer, which is long enough to take a while. "
            yield "Second sentence of the answer, which is also long enough to take a while. "
            yield "Third sentence of the answer, which takes about as long as the others do. "
            yield "Fourth sentence, the last one, which the caller should never get to hear."
        else:
            yield "Sure."

    barge_in = BargeInState()
    engine = _engine(brain, turns={"resume_window_ms": 0})  # a new question, not the first one carried on
    await engine.initialize()
    try:
        async for _ in engine.run_pipeline(_mic(SPEECH + _silence(0.9) + SPEECH + _silence(2.0)), system_prompt="s",
                                           barge_in=barge_in, on_event=events.append):
            barge_in.set_playing(True)  # the app's speaker, still playing what it was given
    finally:
        await engine.shutdown()

    interrupted = next(e for e in events if e["type"] == "interrupted")
    remembered = dict(asked[1])["assistant"]
    assert remembered == interrupted["heard"] and interrupted["turn_id"] == "t1"
    assert remembered.startswith("First sentence") and "Fourth" not in remembered
    assert cut_off[1] == [True], "a brain is told the reply it remembers was cut off"
    first_turn = events[:next(i for i, e in enumerate(events) if e["type"] == "transcript" and e.get("is_final")
                              and i > events.index(interrupted))]
    finals = [e for e in first_turn if e["type"] == "response" and e.get("is_final")]
    assert len(finals) == 1, f"one final reply event per turn, got {finals}"


async def test_cutting_in_on_an_unheard_reply_and_carrying_on_keeps_the_earlier_turns():
    """13 Dec 2026, a live call on a CPU Mac: the reply was written, the user cut in while it was
    still being made into speech, and kept talking. The turn was logged "completed", and the
    earlier exchange vanished from the history: the unheard reply was taken out, then carrying on
    took back the turn before it as well."""
    asked, events = [], []

    async def brain(messages):
        asked.append([(m.role, m.content) for m in messages[1:]])
        yield ("Hello there." if len(asked) == 1 else "Please tell me your order number." if len(asked) == 2
               else "Okay.")

    engine = VoiceEngine(
        EngineSettings(turn_detection=TurnSettings(min_silence_ms=400)),
        stt=FakeSTTRuntime(fake_spec("stt", step_s=0)),
        llm=BrainLLM(brain),
        tts=_SlowTTS(fake_spec("tts", step_s=0, sample_rate=16000)),
    )
    audio = SPEECH + _silence(4.0) + SPEECH + _silence(0.9) + SPEECH + _silence(4.0)
    await engine.initialize()
    try:
        async for _ in engine.run_pipeline(_mic(audio), system_prompt="s", on_event=events.append):
            pass
    finally:
        await engine.shutdown()

    assert len(asked) == 3, asked
    first, second, third = asked
    said_first, said_second = first[-1][1], second[-1][1]
    assert third[:2] == [("user", said_first), ("assistant", "Hello there.")], third
    assert third[-1][0] == "user" and third[-1][1].startswith(said_second) and len(third) == 3, third
    resumed = next(e for e in events if e["type"] == "turn_resumed")
    interrupted = next(e for e in events if e["type"] == "interrupted")
    assert resumed["replaces"] == interrupted["turn_id"] and interrupted["heard"] == ""
    outcomes = [e["summary"].get("outcome") for e in events if e["type"] == "turn.trace"]
    assert outcomes[:2] == ["completed", "interrupted"], outcomes


async def test_the_failure_that_ends_the_conversation_names_its_turn():
    events = []
    with pytest.raises(RuntimeError, match="timed out") as raised:
        await _converse(_engine(_Brain(fails_on={1, 2}), turns={"max_failed_turns": 2}), _mic(_turns(3)),
                        on_event=events.append)
    assert raised.value.fusion_turn_id == "t2"
    summaries = {e["turn_id"]: e["summary"].get("outcome") for e in events if e["type"] == "turn.trace"}
    assert summaries.get("t2") == "error"


# ---- what an agent holds across its pieces stays its own -------------------------------------

def _anyio():
    return pytest.importorskip("anyio")  # not a core dependency; agents' SDKs bring it


async def _said(brain) -> str:
    said = []

    def on_event(e):
        if e["type"] == "response" and e.get("is_final"):
            said.append(e["text"])

    await _converse(_engine(brain), _mic(SPEECH + _silence(2.0)), on_event=on_event)
    return said[-1] if said else ""


async def test_an_asyncio_time_limit_held_across_pieces():
    """The limit belongs to the task that entered it: read in another task, it never fires."""
    async def brain(messages):
        try:
            async with asyncio.timeout(0.3):
                yield "First part. "
                await asyncio.sleep(2)  # a slow step
                yield "Second part."
        except TimeoutError:
            yield "Sorry, that took too long."

    assert await _said(brain) == "First part. Sorry, that took too long."


async def test_an_agent_that_turns_the_stop_into_its_own_error_leaves_nothing_unretrieved():
    """Stopped mid-thought, an SDK may raise its own error: nobody waits for it, and asyncio must
    not report it as a "Future exception was never retrieved"."""
    import gc

    class AgentStopped(Exception):
        pass

    async def brain(messages):
        try:
            await asyncio.sleep(6)
            yield "Long answer."
        except asyncio.CancelledError:
            raise AgentStopped("stopped by the user")

    loop = asyncio.get_running_loop()
    reported = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _, context: reported.append(context.get("message")))
    try:
        await _converse(_engine(brain), _mic(SPEECH + _silence(1.2) + SPEECH + _silence(2.0)))
        gc.collect()
        await asyncio.sleep(0.1)
    finally:
        loop.set_exception_handler(previous)
    assert reported == []


async def test_an_anyio_time_limit_held_across_pieces():
    anyio = _anyio()

    async def brain(messages):
        with anyio.fail_after(30):
            yield "First part. "
            await asyncio.sleep(0.05)
            yield "Second part."

    assert await _said(brain) == "First part. Second part."


async def test_an_anyio_task_group_held_across_pieces():
    anyio = _anyio()

    async def brain(messages):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(anyio.sleep, 0.01)
            yield "First part. "
            await asyncio.sleep(0.05)
            yield "Second part."

    assert await _said(brain) == "First part. Second part."


async def test_an_agents_own_time_limit_still_fires():
    """A stuck call inside the agent's 0.3 s limit ends at 0.3 s, as it would outside the engine:
    that turn fails, and the conversation goes on."""
    errors = []

    async def brain(messages):
        async with asyncio.timeout(0.3):
            yield "First part. "
            await asyncio.sleep(2)
            yield "Second part."

    started = time.monotonic()

    def on_event(e):
        if e["type"] == "error":
            errors.append((e["error_type"], time.monotonic() - started))

    await _converse(_engine(brain), _mic(SPEECH + _silence(3.5)), on_event=on_event)
    (kind, at), = errors
    assert kind == "TimeoutError" and at < 3.5, "the stuck call ran its full 2 s"


# ---- plain functions never block the engine ---------------------------------------------------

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


# ---- the microphone's rate ----------------------------------------------------------------------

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


# ---- hanging up -----------------------------------------------------------------------------------

async def test_hanging_up_mid_reply_closes_the_brain_at_once():
    log = []

    async def brain(messages):
        try:
            for i in range(50):
                yield f"Word {i} of the reply. "
                await asyncio.sleep(0.02)
        finally:
            log.append("closed")

    engine = _engine(brain)
    await engine.initialize()
    conversation = engine.run_pipeline(_mic(SPEECH + _silence(5)), system_prompt="s")
    async for _ in conversation:
        break  # the first audio: the app hangs up
    await conversation.aclose()
    assert log == ["closed"], "the brain was left open until garbage collection"
    await engine.shutdown()


# ---- one failed turn doesn't end the conversation ---------------------------------------------

class _Brain:
    """Fails on the turns listed, answers the others, and remembers what it was asked."""

    def __init__(self, fails_on):
        self.fails_on, self.asked = set(fails_on), []

    async def __call__(self, messages):
        self.asked.append([(m.role, m.content) for m in messages[1:]])
        if len(self.asked) in self.fails_on:
            raise RuntimeError("model API timed out")
        yield f"Answer {len(self.asked)}."


def _turns(n: int, gap_s: float = 1.2) -> bytes:
    return b"".join(SPEECH + _silence(gap_s) for _ in range(n)) + _silence(1.0)


async def test_a_failed_turn_is_reported_and_the_next_one_answered():
    brain, events = _Brain(fails_on={1}), []
    await _converse(_engine(brain), _mic(_turns(2)), on_event=events.append)
    errors = [e for e in events if e["type"] == "error"]
    said = [e["text"] for e in events if e["type"] == "response" and e.get("is_final")]
    assert len(errors) == 1 and errors[0]["conversation_continues"] is True
    assert errors[0]["turn_id"] == "t1" and errors[0]["error_type"] == "RuntimeError" and errors[0]["code"]
    assert said == ["Answer 2."]
    # The failed turn left nothing behind: the second question arrives on its own.
    assert len(brain.asked[1]) == 1 and brain.asked[1][0][0] == "user"
    assert brain.asked[1][0][1] == brain.asked[0][-1][1]


async def test_failures_in_a_row_end_the_conversation_and_a_success_resets_the_count():
    with pytest.raises(RuntimeError, match="timed out"):
        await _converse(_engine(_Brain(fails_on={1, 2}), turns={"max_failed_turns": 2}), _mic(_turns(3)))

    events = []
    brain = _Brain(fails_on={1, 3})  # fail, answer, fail: never two in a row
    await _converse(_engine(brain, turns={"max_failed_turns": 2}), _mic(_turns(3)), on_event=events.append)
    assert len(brain.asked) == 3 and sum(e["type"] == "error" for e in events) == 2


async def test_an_interrupted_or_hung_up_turn_is_not_an_error():
    events = []

    async def brain(messages):
        await asyncio.sleep(6)  # thinking when the user cuts in
        yield "Here is a long answer."

    await _converse(_engine(brain), _mic(SPEECH + _silence(1.2) + SPEECH + _silence(1.5)), on_event=events.append)
    assert "interrupted" in [e["type"] for e in events]
    assert not [e for e in events if e["type"] == "error"]

    events.clear()
    engine = _engine(brain)
    await engine.initialize()
    conversation = engine.run_pipeline(_mic(SPEECH + _silence(5)), system_prompt="s", on_event=events.append)
    task = asyncio.ensure_future(conversation.__anext__())
    await asyncio.sleep(3.0)  # the brain is thinking: the app hangs up
    task.cancel()
    await asyncio.wait({task})
    await conversation.aclose()
    await engine.shutdown()
    assert not [e for e in events if e["type"] == "error"]


async def test_a_reply_that_swallows_the_stop_is_still_stopped():
    """An LLM runtime (not BrainLLM, which checks the cancel token) that catches the cancellation
    and goes on producing words must not keep the engine waiting."""
    from fusion_runtime_core.engine.orchestrator import _Reader

    async def stubborn():
        while True:
            try:
                await asyncio.sleep(6)
            except asyncio.CancelledError:
                pass  # ignores being stopped
            yield "more"

    reader = _Reader(stubborn())
    piece = reader.next()
    await asyncio.sleep(0.05)
    await asyncio.wait_for(reader.stop(), 1.0)
    assert not piece.done() or piece.cancelled()
