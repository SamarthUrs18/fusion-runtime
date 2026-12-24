"""
Regression tests for turn-completion timing in PipelineOrchestrator._llm_stage.

The bug these guard against: turn-completion used to be decided reactively,
the instant a new STT result arrived — checking accumulated silence *right
then*. But STT only ever produces a new result once new speech has
accumulated (VAD drops silence upstream before it reaches STT), so that
"silence" reading was really the pause *before* the new speech started, not
a pause *after* the user stopped talking. Every ordinary mid-sentence
breath satisfied it, cutting turns off mid-thought.

The fix makes an independent watcher poll `turn_state.silence_ms`
continuously and fire only once *forward*, real-time silence crosses a
threshold — a short one for confidently-complete-sounding text, a longer
one otherwise. These tests drive `turn_state.silence_ms` directly (bypassing
real VAD/audio) so they're fast and deterministic, with a fake LLM so no
model loading is needed.
"""
import asyncio
import contextlib
import time

import pytest
from fusion_runtime.config import PipelineConfig
from fusion_runtime.contract import Capabilities, LLMChunk, TurnDetector, TurnPrediction
from fusion_runtime.engine import PipelineOrchestrator
from fusion_runtime.engine.barge_in import BargeInState
from fusion_runtime.engine.conversation import Conversation
from fusion_runtime.engine.streaming import PartialTranscript
from fusion_runtime.telemetry import ListSink, telemetry
from fusion_runtime.vad import TurnState


class FakeLLM:
    """Replies instantly with a canned token, so tests are fast and only
    exercise the turn-timing logic, not real generation. Records what it was
    asked, so tests can assert on the transcript the pipeline built."""

    def __init__(self):
        self.user_messages = []

    async def generate(self, request):

        messages = request.messages
        self.user_messages.append(
            next(m.content for m in reversed(messages) if m.role == "user")
        )
        yield LLMChunk(text="ok")
        yield LLMChunk(finish_reason="stop")


class FakeDetector(TurnDetector):
    """A turn detector model stand-in: a fixed probability, optional delay or failure."""

    def __init__(self, probability=0.5, delay_s=0.0, fail=False, uses_audio=False, uses_history=False):
        from fusion_runtime.contract import ModelSpec

        super().__init__(ModelSpec(stage="turn", runtime="fake", model=""))
        self.probability, self.delay_s, self.fail = probability, delay_s, fail
        self.uses_audio, self.uses_history = uses_audio, uses_history
        self.requests = []

    @property
    def capabilities(self):
        return Capabilities(max_concurrency=4)

    async def load(self):
        pass

    async def predict(self, request):
        self.requests.append(request)
        await asyncio.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("detector model crashed")
        return TurnPrediction(self.probability)


def make_orchestrator(min_confident_ms: int = 100, min_silence_ms: int = 400, max_silence_ms: int = 900,
                      detector=None) -> PipelineOrchestrator:
    orch = PipelineOrchestrator.__new__(PipelineOrchestrator)
    orch.config = PipelineConfig()
    orch.config.turn_detection.min_confident_silence_ms = min_confident_ms
    orch.config.turn_detection.min_silence_ms = min_silence_ms
    orch.config.turn_detection.max_silence_ms = max_silence_ms
    orch.turn_detector = detector  # None: silence only, the default
    orch.llm = FakeLLM()
    return orch


async def stt_once_then_stall(text: str):
    """Yields one STT result, then hangs forever without closing — like a
    live session where the user might still say more later."""
    yield PartialTranscript(text=text, confidence=1.0, latency_ms=0)
    await asyncio.Event().wait()


async def hold_then_grow_silence(turn_state: TurnState, hold_ms: float):
    """Simulates VAD: silence stays at 0 (as if speech were ongoing) for
    `hold_ms`, then grows continuously — a controllable stand-in for real
    frame-level VAD, driven directly instead of through audio."""
    turn_state.vad_active = True
    loop = asyncio.get_event_loop()
    start = loop.time()
    while True:
        elapsed_ms = (loop.time() - start) * 1000
        turn_state.silence_ms = max(0.0, elapsed_ms - hold_ms)
        # every turn had a sentence's worth of speech, so none is too short to answer
        turn_state.speech_ms = max(turn_state.speech_ms, 1000.0)
        await asyncio.sleep(0.01)


async def cancel_and_wait(task: asyncio.Task):
    """Cancel a task and actually wait for the cancellation to land before
    doing anything else with what it was operating on — cancelling a task
    driving an async generator's __anext__() and immediately calling
    aclose() on that generator races the cancellation's delivery and
    raises "aclose(): asynchronous generator is already running"."""
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


async def next_token_checkpoints(gen, checkpoints):
    """Checks whether `gen.__anext__()` has produced a value by each time
    in `checkpoints` (seconds from now), *without* ever cancelling the
    underlying call — a plain `asyncio.wait_for(gen.__anext__(), ...)`
    that times out cancels that call, which for an async generator ends up
    closing it entirely, making every later `__anext__()` raise
    StopAsyncIteration instead of waiting. `asyncio.shield` keeps the call
    alive across a timed-out checkpoint so a later checkpoint can still
    observe its eventual result.

    Returns (results, task): `results` aligned with `checkpoints` (value or
    None per checkpoint, stopping early once a value arrives), and the
    underlying task (caller should cancel it during cleanup if unused).
    """
    task = asyncio.ensure_future(gen.__anext__())
    results = []
    elapsed = 0.0
    for checkpoint in checkpoints:
        try:
            value = await asyncio.wait_for(asyncio.shield(task), timeout=checkpoint - elapsed)
            results.append(value)
            break
        except asyncio.TimeoutError:
            results.append(None)
        elapsed = checkpoint
    return results, task


async def first_reply_times(orch, text, checkpoints, turn_state=None):
    turn_state = turn_state or TurnState()
    driver = asyncio.create_task(hold_then_grow_silence(turn_state, hold_ms=0))
    gen = orch._llm_stage(stt_once_then_stall(text), "system prompt",
                          turn_state=turn_state)
    try:
        results, task = await next_token_checkpoints(gen, checkpoints)
        await cancel_and_wait(task)
        return results
    finally:
        driver.cancel()
        await gen.aclose()


class TestTurnTiming:
    async def test_default_waits_the_configured_silence_even_after_punctuation(self):
        """Whisper writes "Hello." for a greeting the user hasn't finished ("hello ... my name is").
        Punctuation must not shorten the wait: that's what cut people off mid-sentence."""
        results = await first_reply_times(make_orchestrator(min_silence_ms=400), "Hello.", [0.25, 0.6])
        assert results[0] is None, "answered before the configured silence, because of a full stop"
        assert results[-1] == "ok"

    async def test_likely_finished_prediction_answers_after_the_short_wait(self):
        detector = FakeDetector(probability=0.95)
        results = await first_reply_times(make_orchestrator(min_confident_ms=100, min_silence_ms=400, detector=detector),
                                          "Book a table for two at seven.", [0.3])
        assert results[-1] == "ok"
        assert detector.requests[0].transcript == "Book a table for two at seven."

    async def test_mid_thought_prediction_waits_longer(self):
        detector = FakeDetector(probability=0.05)
        orch = make_orchestrator(min_silence_ms=400, max_silence_ms=900, detector=detector)
        results = await first_reply_times(orch, "I would like a table for", [0.6, 1.2])
        assert results[0] is None, "a likely mid-thought pause got the normal wait"
        assert results[-1] == "ok"

    async def test_failing_detector_keeps_the_default_wait_and_warns_once(self):
        sink = ListSink()
        telemetry.add_sink(sink)
        try:
            orch = make_orchestrator(min_silence_ms=300, detector=FakeDetector(fail=True))
            results = await first_reply_times(orch, "Hello there", [0.6])
        finally:
            telemetry.remove_sink(sink)
        assert results[-1] == "ok"
        failures = sink.named("turn.detector_failed")
        assert len(failures) == 1 and failures[0].error is not None

    async def test_slow_detector_never_holds_the_turn(self):
        orch = make_orchestrator(min_confident_ms=50, min_silence_ms=300, detector=FakeDetector(0.95, delay_s=5))
        results = await first_reply_times(orch, "Thanks, bye.", [0.2, 0.6])
        assert results[0] is None and results[-1] == "ok"

    async def test_audio_and_history_detectors_get_what_they_declare(self):
        detector = FakeDetector(probability=0.95, uses_audio=True, uses_history=True)
        orch = make_orchestrator(min_confident_ms=50, detector=detector)
        turn_state = TurnState()
        turn_state.speech_audio.extend(b"\x01\x00" * 1600)
        await first_reply_times(orch, "Yes please.", [0.4], turn_state=turn_state)
        request = detector.requests[0]
        assert request.audio == b"\x01\x00" * 1600
        assert request.history == ()
        assert turn_state.speech_audio == bytearray(), "turn audio must be cleared once the turn is answered"

    async def test_does_not_fire_while_speech_is_still_ongoing(self):
        """The actual regression case: text that already looks complete,
        but real (forward) silence never accumulates because the user is
        still talking. Must never fire, no matter how long we wait — this
        is exactly what broke when the old code checked silence only at
        the moment new STT text arrived instead of continuously."""
        orch = make_orchestrator(min_confident_ms=100, min_silence_ms=400)
        turn_state = TurnState()
        turn_state.vad_active = True
        turn_state.speech_ms = 1000.0  # a sentence's worth, so it isn't too short to answer
        turn_state.silence_ms = 0.0  # held at 0 throughout — "still speaking"

        gen = orch._llm_stage(
            stt_once_then_stall("Hello there."),
            "system prompt",
            turn_state=turn_state,
        )
        try:
            results, task = await next_token_checkpoints(gen, [0.6])  # well past both thresholds
            assert results[-1] is None, "fired even though forward silence never actually accumulated"
        finally:
            await cancel_and_wait(task)
            await gen.aclose()

    async def test_flushes_pending_transcript_when_source_ends(self):
        """A finite audio source (e.g. the test fixtures, or a closing
        connection) should still get its last turn processed, not dropped
        silently just because no more silence-watcher ticks make sense."""
        orch = make_orchestrator(min_confident_ms=100, min_silence_ms=400)
        turn_state = TurnState()
        turn_state.vad_active = True
        turn_state.speech_ms = 1000.0  # a sentence's worth, so it isn't too short to answer
        turn_state.silence_ms = 0.0  # never crosses either threshold

        async def finite_stt_stream():
            yield PartialTranscript(text="I did not finish", confidence=1.0, latency_ms=0)

        tokens = [
            tok
            async for tok in orch._llm_stage(
                finite_stt_stream(),
                "system prompt",
                turn_state=turn_state,
            )
        ]
        assert [t for t in tokens if t] == ["ok"], "pending transcript should be flushed as a final turn when the source ends"

    async def test_supersedes_rather_than_concatenates_stt_results(self):
        """Each PartialTranscript restates the whole turn so far (see PartialTranscript's
        docstring). Appending them instead of replacing stacks overlapping
        re-transcriptions of the same speech, which is what produced
        transcripts like "but I cannot. but I can't speak to you right. but
        I can't speak to you right now. ..." from one ordinary sentence."""
        orch = make_orchestrator(min_confident_ms=100, min_silence_ms=400)
        turn_state = TurnState()
        turn_state.vad_active = True
        turn_state.speech_ms = 1000.0  # a sentence's worth, so it isn't too short to answer
        turn_state.silence_ms = 0.0

        async def growing_stt_stream():
            # Successive re-transcriptions of one utterance, each superseding
            # the last — exactly what the real STT emits as a turn grows.
            yield PartialTranscript(text="I can't", confidence=1.0, latency_ms=0)
            yield PartialTranscript(text="I can't speak", confidence=1.0, latency_ms=0)
            yield PartialTranscript(text="I can't speak to you now.", confidence=1.0, latency_ms=0)

        async for _ in orch._llm_stage(
            growing_stt_stream(),
            "system prompt",
            turn_state=turn_state,
        ):
            pass

        assert orch.llm.user_messages == ["I can't speak to you now."], (
            f"expected the latest full transcript, got {orch.llm.user_messages!r}"
        )

    async def test_fires_via_wall_clock_fallback_when_vad_is_unavailable(self):
        """The exact bug this guards against: Silero VAD silently failing
        to load (it did, once — a torch/torchaudio ABI mismatch from an
        unrelated dependency upgrade) left `turn_state.vad_active` False
        forever. The watcher used to require vad_active to do anything at
        all, so nothing ever fired — a permanent, silent hang with a live
        mic and zero output, on an infinite (real websocket) audio stream
        with no "end of source" flush to fall back on. Turn completion
        must still work from wall-clock idle time alone when VAD can't be
        trusted, not just when the source eventually ends."""
        orch = make_orchestrator(min_confident_ms=100, min_silence_ms=400)
        turn_state = TurnState()
        turn_state.vad_active = False  # VAD unavailable, exactly like the real failure
        turn_state.silence_ms = 0.0    # and therefore never meaningfully updated

        gen = orch._llm_stage(
            stt_once_then_stall("Hello there."),  # never closes — like a live session
            "system prompt",
            turn_state=turn_state,
        )
        try:
            results, task = await next_token_checkpoints(gen, [0.6])
            assert results[-1] == "ok", "must still fire via wall-clock fallback when VAD never activates"
        finally:
            await cancel_and_wait(task)
            await gen.aclose()


class TestInterruptedReplies:
    async def test_unspoken_words_of_a_cut_off_reply_never_start_the_next_reply(self):
        """ "Your table is booked for—" (interrupted) must not come back as
        "Your table is booked for Sure, 8 pm works." in the next reply."""
        from fusion_runtime.engine.text import speakable_segments

        orch = make_orchestrator(min_silence_ms=50)
        orch.config.turn_detection.resume_window_ms = 0
        barge_in = BargeInState()
        replies = [["Your", " table", " is", " booked", " for"], ["Sure", ",", " 8", " pm", " works", "."]]
        answered = asyncio.Event()

        class LLM:
            async def generate(self, request):
                words = replies.pop(0)
                for i, word in enumerate(words):
                    if replies and i == 4:
                        barge_in.fire()  # the caller talks over the first reply
                    yield LLMChunk(text=word)
                answered.set()
                yield LLMChunk(finish_reason="stop")

        orch.llm = LLM()
        turn_state = TurnState()
        driver = asyncio.create_task(hold_then_grow_silence(turn_state, hold_ms=0))

        async def stt():
            yield PartialTranscript(text="Book a table.", confidence=1.0, latency_ms=0)
            await asyncio.sleep(0.3)
            yield PartialTranscript(text="Actually make it 8 pm.", confidence=1.0, latency_ms=0)

        try:
            tokens = orch._llm_stage(stt(), "sys",
                                     turn_state=turn_state, barge_in=barge_in)
            segments = [segment async for segment in speakable_segments(tokens)]
        finally:
            driver.cancel()
        assert segments == ["Your table is booked", "Sure, 8 pm works."] or segments == ["Sure, 8 pm works."]
        assert not any("booked" in s and "Sure" in s for s in segments)



class TestResumedTurns:
    async def test_speaking_right_after_a_pause_joins_the_previous_turn(self):
        """ "hello" ... pause ... "my name is Priya": the reply to "hello" gets cut off by the
        user continuing, so the LLM must see one message, not two separate turns."""
        orch = make_orchestrator(min_silence_ms=50)
        calls = []
        first_reply_started = asyncio.Event()

        class RecordingLLM:
            async def generate(self, request):
                calls.append([(m.role, m.content) for m in request.messages])
                first_reply_started.set()
                yield LLMChunk(text="Hi!")
                yield LLMChunk(finish_reason="stop")

        orch.llm = RecordingLLM()
        barge_in = BargeInState()
        turn_state = TurnState()
        driver = asyncio.create_task(hold_then_grow_silence(turn_state, hold_ms=0))

        async def stt():
            yield PartialTranscript(text="Hello.", confidence=1.0, latency_ms=0)
            await first_reply_started.wait()
            await asyncio.sleep(0.05)
            barge_in.fire()  # the user talked over the reply to "hello"
            yield PartialTranscript(text="My name is Priya.", confidence=1.0, latency_ms=0)

        try:
            async for _ in orch._llm_stage(stt(), "sys",
                                           turn_state=turn_state, barge_in=barge_in, conversation=Conversation("sys")):
                pass
        finally:
            driver.cancel()
        assert calls[1] == [("system", "sys"), ("user", "Hello. My name is Priya.")]

    async def test_a_later_interruption_is_a_new_turn(self):
        orch = make_orchestrator(min_silence_ms=50)
        orch.config.turn_detection.resume_window_ms = 100
        calls = []
        replied = asyncio.Event()

        class RecordingLLM:
            async def generate(self, request):
                calls.append([m.content for m in request.messages])
                replied.set()
                yield LLMChunk(text="Hi!")
                yield LLMChunk(finish_reason="stop")

        orch.llm = RecordingLLM()
        barge_in = BargeInState()
        turn_state = TurnState()
        driver = asyncio.create_task(hold_then_grow_silence(turn_state, hold_ms=0))

        async def stt():
            yield PartialTranscript(text="Hello.", confidence=1.0, latency_ms=0)
            await replied.wait()
            await asyncio.sleep(0.3)  # well past the resume window
            barge_in.fire()
            yield PartialTranscript(text="What are your hours?", confidence=1.0, latency_ms=0)

        try:
            async for _ in orch._llm_stage(stt(), "sys",
                                           turn_state=turn_state, barge_in=barge_in, conversation=Conversation("sys")):
                pass
        finally:
            driver.cancel()
        assert calls[1] == ["sys", "Hello.", "Hi!", "What are your hours?"]


class TestNumbersReadOutInPieces:
    """13 Dec: "my order number is one zero" ... 0.75 s ... "four three" was answered in two halves,
    and on 15 Dec "it is 1 0" was looked up as order 104."""

    async def test_words_ending_in_a_number_wait_longer(self):
        orch = make_orchestrator(min_silence_ms=400)
        results = await first_reply_times(orch, "My order number is 1-0.", [0.6, 1.4])
        assert results[0] is None, "answered the first half of a number after the usual wait"
        assert results[-1] == "ok"

    async def test_a_longer_usual_wait_is_never_shortened(self):
        orch = make_orchestrator(min_silence_ms=1500)  # Turns(wait_ms=1500); a number's own wait is 1 s
        results = await first_reply_times(orch, "My order number is 104.", [1.25, 1.9])
        assert results[0] is None, "cut in on a number sooner than on other words"
        assert results[-1] == "ok"

    async def test_number_wait_zero_turns_it_off(self):
        orch = make_orchestrator(min_silence_ms=400)
        orch.config.turn_detection.number_wait_ms = 0
        assert (await first_reply_times(orch, "My order number is 1-0.", [0.7]))[-1] == "ok"

    async def test_a_turn_detector_decides_instead(self):
        orch = make_orchestrator(min_confident_ms=100, min_silence_ms=400, detector=FakeDetector(probability=0.95))
        assert (await first_reply_times(orch, "Order 1042.", [0.5]))[-1] == "ok"


async def resumed_calls(pause_s: float, cut_in_after_s: float, window_ms: int = 200, wait_ms: int = 50):
    """The caller says "Hello.", pauses `pause_s`, and carries on; the cut-in counts `cut_in_after_s`
    after the reply started. Returns what the brain was asked each time."""
    orch = make_orchestrator(min_silence_ms=wait_ms)
    orch.config.turn_detection.resume_window_ms = window_ms
    calls = []
    replied = asyncio.Event()

    class RecordingLLM:
        async def generate(self, request):
            calls.append([m.content for m in request.messages])
            replied.set()
            yield LLMChunk(text="Hi!")
            await asyncio.sleep(1)  # still answering when the caller carries on
            yield LLMChunk(finish_reason="stop")

    orch.llm = RecordingLLM()
    barge_in = BargeInState()
    turn_state = TurnState()
    driver = asyncio.create_task(hold_then_grow_silence(turn_state, hold_ms=0))

    async def stt():
        stopped = time.monotonic()
        turn_state.speech_ended_at = stopped  # on the audio's arrival clock
        yield PartialTranscript(text="Hello.", confidence=1.0, latency_ms=0)
        await replied.wait()
        await asyncio.sleep(cut_in_after_s)
        barge_in.fire(speech_started_at=stopped + pause_s)
        turn_state.speech_ended_at = time.monotonic()
        turn_state.speech_ms = 1000.0  # the cut-in was words, not a click
        yield PartialTranscript(text="My name is Priya.", confidence=1.0, latency_ms=0)

    try:
        async for _ in orch._llm_stage(stt(), "sys", turn_state=turn_state, barge_in=barge_in,
                                       conversation=Conversation("sys")):
            pass
    finally:
        driver.cancel()
    return calls


class TestResumedOnTheCallersOwnPause:
    async def test_a_short_pause_joins_even_when_the_cut_in_counted_late(self):
        """The cut-in counts after the wait before answering, the speech it takes and any lag: here
        long after the window, but the caller only paused 100 ms."""
        calls = await resumed_calls(pause_s=0.1, cut_in_after_s=0.4)
        assert calls[1] == ["sys", "Hello. My name is Priya."]

    async def test_the_wait_before_answering_doesnt_use_the_window_up(self):
        """Waiting 600 ms with a 200 ms window: a pause of 700 ms is 100 ms after the turn ended."""
        calls = await resumed_calls(pause_s=0.7, cut_in_after_s=0.2, wait_ms=600)
        assert calls[1] == ["sys", "Hello. My name is Priya."]
        calls = await resumed_calls(pause_s=1.2, cut_in_after_s=0.7, wait_ms=600)
        assert calls[1] == ["sys", "Hello.", "Hi!", "My name is Priya."]

    async def test_a_long_pause_is_a_new_turn_even_when_the_cut_in_counted_quickly(self):
        calls = await resumed_calls(pause_s=2.0, cut_in_after_s=0.05)  # after "Hi!" was said
        assert calls[1] == ["sys", "Hello.", "Hi!", "My name is Priya."]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


async def test_hanging_up_leaves_no_pending_wait_behind():
    """Pod, 2 and 3 Nov: a caller hung up while the pipeline waited for their next turn, the wait
    was left pending, and Python printed "Task was destroyed but it is pending!" mid-way through
    the next call when the garbage collector found it."""
    orch = make_orchestrator()
    gen = orch._llm_stage(stt_once_then_stall("hello"), "system prompt", turn_state=TurnState())
    step = asyncio.ensure_future(gen.__anext__())
    await asyncio.sleep(0.05)  # no silence after "hello": still waiting for the turn to end
    assert not step.done()
    await cancel_and_wait(step)  # the call ends
    await gen.aclose()
    await asyncio.sleep(0)
    left = [t for t in asyncio.all_tasks() if not t.done() and "Event.wait" in repr(t.get_coro())]
    assert left == []


async def stt_silent_forever():
    """STT that never hears a word: noise, a cough, a TV in the next room."""
    await asyncio.Event().wait()
    yield  # pragma: no cover


async def test_noise_without_words_is_dropped_after_the_pause():
    """Pod, 3 Nov: sound the voice detector took for speech, with no words in it, kept the turn
    open. Every later sound joined it, the turn limit counted it all as one turn of speech, and
    a call with background noise ended after 60 s."""
    from fusion_runtime.telemetry.trace import SessionTrace

    sink = ListSink()
    telemetry.add_sink(sink)
    orch = make_orchestrator(min_silence_ms=300)
    turn_state = TurnState(vad_active=True, heard_speech=True)
    flushed = []
    turn_state.start_next_turn = lambda: flushed.append(True)

    async def nothing_left():
        return None

    turn_state.finalize_transcript = nothing_left
    trace = SessionTrace()
    trace.listening_turn().mark("speech_start")
    stt_reset = asyncio.Event()
    driver = asyncio.create_task(hold_then_grow_silence(turn_state, hold_ms=0))
    gen = orch._llm_stage(stt_silent_forever(), "system prompt", None, turn_state, stt_reset, trace=trace)
    step = asyncio.ensure_future(gen.__anext__())
    try:
        await asyncio.sleep(0.6)
        assert not step.done(), "nothing to answer"
        assert flushed == [True] and stt_reset.is_set() and turn_state.heard_speech is False
        assert trace.listening is None, "the next sound starts a new turn"
        assert [e.name for e in sink.events if e.name in ("turn.no_words", "turn.summary")] == [
            "turn.no_words", "turn.summary"]
        assert sink.named("turn.summary")[0].attrs["outcome"] == "no_words"
    finally:
        telemetry.remove_sink(sink)
        driver.cancel()
        await cancel_and_wait(step)
        await gen.aclose()


async def test_late_last_words_are_answered_not_dropped():
    """The pause came before the STT's next partial: the words finalized on demand are the turn."""
    orch = make_orchestrator(min_silence_ms=300)
    turn_state = TurnState(vad_active=True, heard_speech=True)
    turn_state.start_next_turn = lambda: None

    async def last_words():
        return PartialTranscript(text="yes please", confidence=1.0, latency_ms=0)

    turn_state.finalize_transcript = last_words
    driver = asyncio.create_task(hold_then_grow_silence(turn_state, hold_ms=0))
    gen = orch._llm_stage(stt_silent_forever(), "system prompt", turn_state=turn_state)
    try:
        assert await asyncio.wait_for(gen.__anext__(), 2.0) == "ok"
        assert orch.llm.user_messages == ["yes please"]
    finally:
        driver.cancel()
        await gen.aclose()



async def say_turns(orch, turns, trace=None):
    """Each (speech_ms, words) is said, then a pause long enough to end it. Returns the replies' tokens."""
    turn_state = TurnState(vad_active=True)

    async def stt():
        for speech_ms, words in turns:
            turn_state.silence_ms = 0.0
            turn_state.speech_ms = speech_ms
            yield PartialTranscript(text=words, confidence=1.0, latency_ms=0)
            for _ in range(30):  # 300 ms of silence, past the 50 ms wait
                await asyncio.sleep(0.01)
                turn_state.silence_ms += 10

    return [token async for token in orch._llm_stage(stt(), "sys", turn_state=turn_state, trace=trace)
            if isinstance(token, str)]


class TestTooShortToBeWords:
    """Phone calls, 15 Dec: a 160 ms sound as the call connected came out of Whisper as
    "Thank you." and was answered right after the greeting. Short real words measure 380-600 ms
    to the voice detector (a caller's "Okay" was 480 ms), so VAD min_speech_ms (250) sits between."""

    async def test_a_sound_too_short_to_be_words_is_not_answered(self):
        from fusion_runtime.telemetry.trace import SessionTrace

        sink = ListSink()
        telemetry.add_sink(sink)
        orch = make_orchestrator(min_silence_ms=50)
        try:
            await say_turns(orch, [(160, "Thank you."), (480, "Okay.")], trace=SessionTrace())
        finally:
            telemetry.remove_sink(sink)
        assert orch.llm.user_messages == ["Okay."], "the blip was answered, or joined the real turn"
        dropped = sink.named("turn.too_short")
        assert len(dropped) == 1 and dropped[0].attrs["speech_ms"] == 160 and dropped[0].attrs["needed_ms"] == 250
        assert "text" not in dropped[0].attrs, "what was said is logged only when content logging is on"
        assert [e.attrs["outcome"] for e in sink.named("turn.summary")][0] == "too_short"

    async def test_short_real_words_are_answered(self):
        orch = make_orchestrator(min_silence_ms=50)
        await say_turns(orch, [(384, "No."), (250, "Hi.")])
        assert orch.llm.user_messages == ["No.", "Hi."]

    async def test_min_speech_ms_sets_the_bar_and_zero_turns_it_off(self):
        orch = make_orchestrator(min_silence_ms=50)
        orch.config.vad.min_speech_ms = 500
        await say_turns(orch, [(480, "Okay."), (600, "Where is my order?")])
        assert orch.llm.user_messages == ["Where is my order?"]

        orch = make_orchestrator(min_silence_ms=50)
        orch.config.vad.min_speech_ms = 0
        await say_turns(orch, [(30, "Thank you.")])
        assert orch.llm.user_messages == ["Thank you."]

    async def test_without_the_voice_detector_every_turn_counts(self):
        """No detector, no measure of speech: dropping turns then would drop all of them."""
        orch = make_orchestrator(min_silence_ms=50)
        turn_state = TurnState(vad_active=False)

        async def stt():
            yield PartialTranscript(text="Hello.", confidence=1.0, latency_ms=0)

        async for _ in orch._llm_stage(stt(), "sys", turn_state=turn_state):
            pass
        assert orch.llm.user_messages == ["Hello."]


async def say_with_pauses(orch, pieces, barge_in=None, trace=None):
    """The caller says each (words, pause_s) and pauses; returns (what was emitted, the brain's questions)."""
    turn_state = TurnState(vad_active=True)
    emitted = []

    async def stt():
        heard = ""
        for words, pause_s in pieces:
            heard = f"{heard} {words}".strip()
            turn_state.silence_ms = 0.0
            turn_state.speech_ms = max(turn_state.speech_ms, 1000.0)
            yield PartialTranscript(text=heard, confidence=1.0, latency_ms=0)
            for _ in range(int(pause_s * 100)):
                await asyncio.sleep(0.01)
                turn_state.silence_ms += 10

    tokens = [t async for t in orch._llm_stage(stt(), "sys", emitted.append, turn_state=turn_state,
                                                barge_in=barge_in, trace=trace, conversation=Conversation("sys"))]
    return emitted, tokens


class TestWaitRules:
    """People read out phone numbers a few digits at a time and wait for an "mm-hm" before going on."""

    async def test_each_piece_is_acknowledged_and_the_number_answered_once(self):
        from fusion_runtime_core.turns.numbers import NumbersReadOut

        orch = make_orchestrator(min_silence_ms=50)
        orch.wait_rules = [NumbersReadOut(400, acknowledge="Mm-hm.", acknowledge_after_ms=100, then_wait_ms=300)]
        emitted, tokens = await say_with_pauses(orch, [("My number is 98 45", 0.25), ("32 10", 0.6)])
        said = [e["text"] for e in emitted if e.get("type") == "response"]
        assert said[:2] == ["Mm-hm.", "Mm-hm."] and all(e.get("acknowledgement") for e in emitted[:2])
        assert orch.llm.user_messages == ["My number is 98 45 32 10"], "answered a piece, not the whole number"
        assert tokens.count("Mm-hm.") == 2

    async def test_read_back(self):
        from fusion_runtime_core.turns.numbers import NumbersReadOut

        orch = make_orchestrator(min_silence_ms=50)
        orch.wait_rules = [NumbersReadOut(400, acknowledge="repeat", acknowledge_after_ms=100, then_wait_ms=300)]
        emitted, _ = await say_with_pauses(orch, [("It's 98 45", 0.25), ("32 10", 0.6)])
        assert [e["text"] for e in emitted if e.get("acknowledgement")] == ["9, 8, 4, 5.", "3, 2, 1, 0."]

    async def test_the_acknowledgement_is_not_kept_in_the_conversation(self):
        from fusion_runtime_core.turns.numbers import NumbersReadOut

        orch = make_orchestrator(min_silence_ms=50)
        seen = []

        class RecordingLLM:
            async def generate(self, request):
                seen.append([(m.role, m.content) for m in request.messages])
                yield LLMChunk(text="Thanks.")
                yield LLMChunk(finish_reason="stop")

        orch.llm = RecordingLLM()
        orch.wait_rules = [NumbersReadOut(400, acknowledge="Mm-hm.", acknowledge_after_ms=100, then_wait_ms=300)]
        await say_with_pauses(orch, [("It's 98 45", 0.25), ("32 10", 0.6)])
        assert seen == [[("system", "sys"), ("user", "It's 98 45 32 10")]]

    async def test_no_rules_means_the_usual_wait(self):
        orch = make_orchestrator(min_silence_ms=50)
        orch.wait_rules = []
        await say_with_pauses(orch, [("My number is 98 45", 0.25), ("32 10", 0.4)])
        assert orch.llm.user_messages == ["My number is 98 45", "My number is 98 45 32 10"]

    async def test_a_failing_rule_is_logged_and_skipped(self):
        from fusion_runtime_core.contract.turn import WaitRule

        class Broken(WaitRule):
            name = "broken"

            def wait(self, transcript, **_):
                raise RuntimeError("bug in the rule")

        sink = ListSink()
        telemetry.add_sink(sink)
        orch = make_orchestrator(min_silence_ms=50)
        orch.wait_rules = [Broken()]
        try:
            await say_with_pauses(orch, [("Hello.", 0.3), ("Bye.", 0.3)])
        finally:
            telemetry.remove_sink(sink)
        assert orch.llm.user_messages == ["Hello.", "Hello. Bye."] or orch.llm.user_messages[0] == "Hello."
        failed = sink.named("turn.wait_rule_failed")
        assert len(failed) == 1 and failed[0].attrs["rule"] == "broken"
