"""Streaming transcription on top of STT runtimes that transcribe whole utterances.

Whisper-style models aren't streaming: they take a clip and return text. To
show partial transcripts and find the end of a turn, the engine re-transcribes
the turn's audio so far as new speech arrives, every second or less often when
the model is slow (`turns/pace.py`). When the user
pauses, whatever was said since the last partial is transcribed too
(`TurnTranscriber.finalize`), so a turn never ends on a stale transcript that
is missing its last words. This strategy lives in the engine, not in a
runtime, so every such model gets it and a real streaming model can replace
it later.
"""
import asyncio
import math
import time
from dataclasses import dataclass
from typing import AsyncIterator, Awaitable, Callable, Optional

from fusion_runtime_core.contract import AdapterError, TranscribePace, Transcript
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
