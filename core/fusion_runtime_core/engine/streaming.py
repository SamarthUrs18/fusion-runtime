"""Streaming transcription on top of STT runtimes that transcribe whole utterances.

Whisper-style models aren't streaming: they take a clip and return text. To
show partial transcripts and find the end of a turn, the engine re-transcribes
the turn's audio so far as new speech arrives, every second or less often when
the model is slow (`turns/pace.py`). When the user
pauses, whatever was said since the last partial is transcribed too
(`TurnTranscriber.finalize`), so a turn never ends on a stale transcript that
is missing its last words. This strategy lives in the engine, not in a
runtime, so every such model gets it. A model that does transcribe as the audio
arrives (Deepgram's and Sarvam's services do) gets it once instead, over a live
connection (`LiveTranscriber`), with everything after it the same.
"""
import asyncio
import math
import time
from dataclasses import dataclass
from typing import AsyncIterator, Awaitable, Callable, Optional, Set

from fusion_runtime_core.contract import (
    AdapterError,
    AuthFailed,
    InvalidRequest,
    NoAnswer,
    STTStream,
    TranscribePace,
    Transcript,
)
from fusion_runtime_core.telemetry import describe_error, telemetry
from fusion_runtime_core.turns.pace import SteadyPace

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2
# With a pace that waits for a pause (None), someone who never pauses is still checked this often
NO_PAUSE_S = 10.0


@dataclass
class PartialTranscript:
    """A streaming transcription result.

    `text` is **cumulative for the current turn**: each result restates the
    whole turn transcribed so far, superseding the previous one, rather than
    carrying only newly recognized words. Consumers must *replace* their
    running transcript with it, not append; appending overlapping
    re-transcriptions is what produced garbled, duplicated transcripts.
    Every result is partial: whether the turn is over is decided by turn
    detection, never by the transcript's punctuation.
    `audio_bytes` is how much of the turn's audio it covers.
    """

    text: str
    confidence: float
    latency_ms: float
    language: Optional[str] = None
    audio_bytes: int = 0


Transcribe = Callable[[bytes], Awaitable[Transcript]]


class TurnTranscriber:
    """The current turn's speech, and its transcripts.

    Each emission re-transcribes the whole turn so far, not a sliding
    sub-window: a sub-window re-transcribed audio the previous step had
    already covered, and stitching overlapping results produced garbled,
    duplicated transcripts. Transcribing the full turn also gives Whisper real
    context. `max_window_s` (Whisper's context length) caps the worst case.

    `reset()` starts a new turn. A transcription that was running when the
    turn was reset belongs to the old turn and is dropped, so it can't leak
    into the next one.
    """

    def __init__(self, transcribe: Transcribe, step_s: float = 1.0, max_window_s: float = 30.0,
                 min_final_s: float = 0.15, pace: Optional[TranscribePace] = None):
        self._transcribe = transcribe
        self._pace = pace if pace is not None else SteadyPace(step_s)
        self._last_took_s = 0.0  # kept from turn to turn: the model's speed doesn't change with them
        self.max_bytes = int(max_window_s * SAMPLE_RATE) * BYTES_PER_SAMPLE
        self.min_final_bytes = int(min_final_s * SAMPLE_RATE) * BYTES_PER_SAMPLE
        self.buffer = bytearray()
        self.transcribed_bytes = 0  # how much of the buffer the latest transcript covers
        self._asked_bytes = 0  # how much of it the latest pass covers, finished or not
        self.epoch = 0
        self.step_bytes: Optional[int] = self._next_step()  # new speech before the next pass; None: not until a pause

    @property
    def untranscribed_bytes(self) -> int:
        return len(self.buffer) - self.transcribed_bytes

    def due_s(self) -> float:
        """Seconds from one transcript to the next while the person keeps talking."""
        step_s = NO_PAUSE_S if self.step_bytes is None else self.step_bytes / BYTES_PER_SAMPLE / SAMPLE_RATE
        return step_s + self._last_took_s

    def reset(self) -> None:
        self.buffer.clear()
        self.transcribed_bytes = self._asked_bytes = 0
        self.epoch += 1
        self.step_bytes = self._next_step()

    def _next_step(self) -> Optional[int]:
        turn_s = len(self.buffer) / BYTES_PER_SAMPLE / SAMPLE_RATE
        try:
            seconds = self._pace.next_after(took_s=self._last_took_s, turn_s=turn_s)
            if seconds is None:
                return None
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"next_after() answers seconds above 0, or None, not {seconds!r}")
        except Exception as e:
            name = getattr(self._pace, "name", None) or type(self._pace).__name__
            self._pace = SteadyPace()  # for the rest of the call, so this is logged once
            telemetry.emit("stt.pace_failed", level="warning", stage="stt", pace=name, error=describe_error(e, "stt"),
                           impact="the default pace is used for the rest of the call")
            return self._next_step()
        return int(seconds * SAMPLE_RATE) * BYTES_PER_SAMPLE

    async def feed(self, chunk: bytes) -> Optional[PartialTranscript]:
        """Add speech; transcribe the turn again once the pace's amount of new speech has arrived."""
        self.buffer.extend(chunk)
        # Counted from the latest pass, finished or not: one that's running has those words already
        if self.step_bytes is not None and len(self.buffer) - self._asked_bytes >= self.step_bytes:
            return await self._run()
        return None

    async def finalize(self) -> Optional[PartialTranscript]:
        """Transcribe the words said since the last partial, if there are enough to matter."""
        if self.untranscribed_bytes < self.min_final_bytes:
            return None
        return await self._run()

    async def _run(self) -> Optional[PartialTranscript]:
        epoch, covered = self.epoch, len(self.buffer)
        window = bytes(self.buffer[-self.max_bytes:]) if covered > self.max_bytes else bytes(self.buffer)
        self._asked_bytes = covered
        started = time.perf_counter()
        try:
            result = await self._transcribe(window)
        except Exception:
            if epoch != self.epoch:
                return None  # the turn ended while this ran: nothing waits for its words
            raise
        self._last_took_s = time.perf_counter() - started
        self.step_bytes = self._next_step()
        if epoch != self.epoch:
            return None  # the turn ended while this ran: its words belong to that turn
        self.transcribed_bytes = max(self.transcribed_bytes, covered)
        text = result.text
        return PartialTranscript(
            text=text,
            confidence=result.confidence if result.confidence is not None else 0.0,
            latency_ms=self._last_took_s * 1000,
            language=result.language,
            audio_bytes=covered,
        )

    async def stream(self, audio_chunks: AsyncIterator[bytes],
                     reset_signal: Optional[asyncio.Event] = None,
                     on_failure: Optional[Callable[[Exception], None]] = None) -> AsyncIterator[PartialTranscript]:
        """Partial transcripts as speech arrives, and a final one when the audio ends.

        `reset_signal`, when set by the caller, starts a new turn on the next chunk.
        `on_failure` is told of a request that failed, and the stream goes on: the audio is still
        here, so the next pass covers it too. Without it, the error is raised.
        """
        async for chunk in audio_chunks:
            if reset_signal is not None and reset_signal.is_set():
                self.reset()
                reset_signal.clear()
            try:
                result = await self.feed(chunk)
            except Exception as e:
                if on_failure is None:
                    raise
                on_failure(e)
                continue
            if result is not None:
                yield result

        # The stream ended (disconnect, or a finite source) with audio that never
        # reached a turn boundary. Skipped if a reset is pending: a turn already
        # consumed this audio and no later chunk came to process the reset (VAD
        # drops trailing silence). Re-transcribing that tail on its own used to
        # surface as a spurious extra turn (a stray "day." after "...today?").
        if reset_signal is not None and reset_signal.is_set():
            self.reset()
            reset_signal.clear()
            return
        if self.untranscribed_bytes > 0:
            try:
                result = await self._run()
            except Exception as e:
                if on_failure is None:
                    raise
                on_failure(e)
                return
            if result is not None:
                yield result


class LiveTranscriber:
    """As TurnTranscriber, for a runtime that transcribes audio as it arrives (`STTRuntime.open_stream`).

    Each piece of speech is sent once, where TurnTranscriber sends the whole turn again on every pass:
    with a service paid by the second, that would be paid for each time. The turn's audio is kept
    until the turn ends, so when a connection breaks, a new one hears the turn from its start.
    """

    RETRY_AFTER_S = 1.0  # between attempts to connect while they talk; a turn's end tries at once
    NOISE_S = 1.0  # less speech than this that the service has nothing to say about is a cough, not a fault
    RESEND_S = 60.0  # the most of a turn a new connection is sent

    def __init__(self, open_stream: Callable[[], Awaitable[STTStream]], min_final_s: float = 0.15) -> None:
        self._open = open_stream
        self.min_final_bytes = int(min_final_s * SAMPLE_RATE) * BYTES_PER_SAMPLE
        self.buffer = bytearray()  # this turn's speech
        self._sent = 0  # how much of it this connection has been sent
        self._final = 0  # and how much of it the final words cover
        self._stream: Optional[STTStream] = None
        self._opening: Optional[asyncio.Task] = None
        self._retry_at = 0.0
        self._sending = asyncio.Lock()
        self._changed = asyncio.Event()
        self._said = ""  # the text last given out
        self._shorter_than = 0  # a new connection starts from nothing: wait until it has caught up with this
        self._closing: Set[asyncio.Task] = set()
        self.epoch = 0

    def due_s(self) -> float:
        """Seconds from one transcript to the next while the person keeps talking."""
        return 1.0

    def reset(self) -> None:
        unfinished = self._sent - self._final
        self.buffer.clear()
        self._sent = self._final = 0
        self._said, self._shorter_than = "", 0
        self.epoch += 1
        if self._stream is None:
            return
        if unfinished >= self.min_final_bytes:
            self._drop()  # its words are still on their way, and would land in the next turn
            self._shorter_than = 0
            self._connect()
        else:
            self._stream.start_turn()

    # ---- the connection

    def _connect(self) -> None:
        if self._opening is None:
            self._opening = asyncio.create_task(self._open())
            self._opening.add_done_callback(self._opened)

    def _opened(self, task: asyncio.Task) -> None:
        if not task.cancelled():
            task.exception()  # retrieved here; whoever needs the connection is told
        self._changed.set()

    def _take(self) -> STTStream:
        """The connection just opened. Raises why, if it couldn't be."""
        task, self._opening = self._opening, None
        try:
            stream = task.result()
        except Exception:
            self._retry_at = time.monotonic() + self.RETRY_AFTER_S
            raise
        stream.on_change = self._changed.set
        self._stream = stream
        return stream

    def _drop(self) -> None:
        """Let go of the connection. The next one gets the turn from its start."""
        stream, self._stream = self._stream, None
        self._sent = max(0, len(self.buffer) - int(self.RESEND_S * SAMPLE_RATE) * BYTES_PER_SAMPLE)
        self._final = 0
        if stream is not None:
            self._shorter_than = max(self._shorter_than, len(stream.text))
            stream.on_change = lambda: None
            task = asyncio.create_task(stream.close())
            self._closing.add(task)
            task.add_done_callback(self._closed)

    def _closed(self, task: asyncio.Task) -> None:
        self._closing.discard(task)
        if not task.cancelled():
            task.exception()  # it's gone either way

    def _current(self) -> Optional[STTStream]:
        """The connection if there is one, without waiting. A failure is raised once, and retried."""
        if self._stream is not None:
            error = self._stream.error
            if error is None:
                return self._stream
            waiting = self._sent > self._final
            self._drop()
            self._connect()
            if waiting:
                raise error
            return None  # lost between turns: nothing was missed
        if self._opening is None:
            if time.monotonic() >= self._retry_at:
                self._connect()
            return None
        return self._take() if self._opening.done() else None

    async def _connected(self) -> STTStream:
        if self._stream is not None and self._stream.error is not None:
            self._drop()
        while self._stream is None:
            self._connect()
            await asyncio.wait({self._opening})
            if self._stream is None and self._opening is not None:  # else taken meanwhile, by feed()
                self._take()
        return self._stream

    async def _send(self, stream: STTStream) -> None:
        async with self._sending:
            while self._stream is stream and self._sent < len(self.buffer):
                piece = bytes(self.buffer[self._sent:])
                self._sent = len(self.buffer)
                await stream.send(piece)

    # ---- the turn

    async def feed(self, chunk: bytes) -> None:
        """Send more speech. What can't be sent yet is kept, and goes once there's a connection."""
        self.buffer.extend(chunk)
        stream = self._current()
        if stream is not None:
            try:
                await self._send(stream)
            except Exception:
                if self._stream is stream:
                    self._drop()
                    self._connect()
                raise

    async def finalize(self) -> Optional[PartialTranscript]:
        """The turn's final words so far, if more was said since the last time."""
        if len(self.buffer) - self._final < self.min_final_bytes:
            return None
        epoch, started, unheard_s = self.epoch, time.perf_counter(), 0.0
        for last_try in (False, True):
            stream = None
            try:
                stream = await self._connected()
                if epoch != self.epoch:
                    return None  # the turn ended meanwhile: nothing waits for its words
                await self._send(stream)
                covered = self._sent
                unheard_s = (covered - self._final) / BYTES_PER_SAMPLE / SAMPLE_RATE
                await stream.finish()
                break
            except (AuthFailed, InvalidRequest):
                raise  # it would be refused again
            except NoAnswer:
                if epoch != self.epoch:
                    return None
                if unheard_s < self.NOISE_S:
                    break  # a noise it has nothing to say about, or its best guess at a short word
                if last_try:
                    # Two connections took it and stayed open: there are no words in it (a TV, traffic).
                    # Failing the turn instead would let a noisy room end the call.
                    if not stream.text:
                        telemetry.emit("stt.no_answer", level="warning", stage="stt", audio_s=round(unheard_s, 1),
                                       impact="taken as sound without words",
                                       hint="if somebody was speaking, the speech service isn't keeping up")
                    break
                if self._stream is stream:
                    self._drop()
            except Exception:
                if epoch != self.epoch:
                    return None
                if stream is not None and self._stream is stream:
                    self._drop()
                if last_try:
                    raise
        if epoch != self.epoch or self._stream is not stream:
            return None
        self._final = covered
        self._shorter_than = 0
        self._said = stream.text
        return self._transcript(stream, (time.perf_counter() - started) * 1000)

    def _transcript(self, stream: STTStream, latency_ms: float) -> PartialTranscript:
        # How far a guess reaches isn't known: only what finish() settled is sure to be covered
        return PartialTranscript(text=stream.text, confidence=0.0, latency_ms=latency_ms, language=stream.language,
                                 audio_bytes=self._final)

    def _news(self) -> Optional[PartialTranscript]:
        """What they've said so far, when it isn't what was given out last."""
        stream = self._stream
        if stream is None or not stream.text or stream.text == self._said or len(stream.text) < self._shorter_than:
            return None
        self._said, self._shorter_than = stream.text, 0
        return self._transcript(stream, 0.0)

    async def stream(self, audio_chunks: AsyncIterator[bytes],
                     reset_signal: Optional[asyncio.Event] = None,
                     on_failure: Optional[Callable[[Exception], None]] = None) -> AsyncIterator[PartialTranscript]:
        """As TurnTranscriber.stream: partial transcripts as speech arrives, a final one when it ends."""
        async def send_all() -> None:
            async for chunk in audio_chunks:
                if reset_signal is not None and reset_signal.is_set():
                    self.reset()
                    reset_signal.clear()
                try:
                    await self.feed(chunk)
                except Exception as e:
                    if on_failure is None:
                        raise
                    on_failure(e)

        self._connect()  # now, so the first words don't wait for it
        sender = asyncio.create_task(send_all())
        sender.add_done_callback(lambda _: self._changed.set())
        try:
            while not sender.done():
                await self._changed.wait()
                self._changed.clear()
                news = self._news()
                if news is not None:
                    yield news
            sender.result()
            if reset_signal is not None and reset_signal.is_set():
                self.reset()  # a turn already took this audio (see TurnTranscriber.stream)
                reset_signal.clear()
                return
            try:
                result = await self.finalize()
            except Exception as e:
                if on_failure is None:
                    raise
                on_failure(e)
                return
            if result is not None:
                yield result
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
            self.close()

    def close(self) -> None:
        opening, self._opening = self._opening, None
        if opening is not None:
            if opening.done() and not opening.cancelled() and opening.exception() is None:
                self._stream = self._stream or opening.result()
            opening.cancel()
        self._drop()


async def rolling_transcripts(
    audio_chunks: AsyncIterator[bytes],
    transcribe: Transcribe,
    reset_signal: Optional[asyncio.Event] = None,
    step_s: float = 1.0,
    max_window_s: float = 30.0,
) -> AsyncIterator[PartialTranscript]:
    """Partial transcripts for a stream of speech (see TurnTranscriber)."""
    transcriber = TurnTranscriber(transcribe, step_s=step_s, max_window_s=max_window_s)
    async for result in transcriber.stream(audio_chunks, reset_signal):
        yield result


def raise_if_error(result) -> Transcript:
    """STT runtimes report per-request failures in the result slot; the engine raises them."""
    if isinstance(result, AdapterError):
        raise result
    return result
