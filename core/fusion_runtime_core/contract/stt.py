"""Speech-to-text runtime contract."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Union

from fusion_runtime_core.contract.common import AdapterError, ModelRuntime, Request, RuntimeFailure

PCM16_BYTES_PER_SAMPLE = 2


@dataclass(kw_only=True)
class STTRequest(Request):
    """One utterance to transcribe: mono signed 16-bit little-endian PCM."""

    audio: bytes
    sample_rate: int = 16000
    prompt: Optional[str] = None  # context hint (names, earlier text), if the model supports one


@dataclass
class Transcript:
    text: str
    language: Optional[str] = None  # detected or used
    confidence: Optional[float] = None
    duration_s: float = 0.0
    extra: dict = field(default_factory=dict)


STTResult = Union[Transcript, AdapterError]


class NoAnswer(RuntimeFailure):
    """STTStream.finish(): the service took the audio, and never said what was in it."""


class STTStream(ABC):
    """One conversation's live connection to a speech model that transcribes audio as it arrives.

    The engine sends speech only (silence is left out), in order, and decides itself when a turn is
    over: a service's own turn detection should be off. `text` is what was said since `start_turn()`,
    best guess included. After a pause the engine calls `finish()`, which waits until that text is
    final. The person may then carry on: more audio comes, and `text` grows.

    A connection that breaks sets `error` and calls `on_change`. The engine opens another and sends
    the turn's audio again, so nothing said is lost.
    """

    def __init__(self) -> None:
        self.on_change: Callable[[], None] = lambda: None  # call it when `text` or `error` changes
        self.error: Optional[AdapterError] = None
        self.language: Optional[str] = None  # detected, if the service says

    @property
    @abstractmethod
    def text(self) -> str:
        """The turn's words so far."""

    @abstractmethod
    def start_turn(self) -> None:
        """Forget the text: what's sent from now on belongs to the next turn."""

    @abstractmethod
    async def send(self, pcm: bytes) -> None:
        """More speech, 16-bit mono PCM at 16 kHz. Raises an AdapterError if the connection is gone."""

    @abstractmethod
    async def finish(self) -> None:
        """Return once `text` covers everything sent, and won't change. Raises NoAnswer if the service
        doesn't say, another AdapterError if the connection breaks."""

    @abstractmethod
    async def close(self) -> None:
        """End the connection. Must be safe to call more than once."""


class STTRuntime(ModelRuntime):
    stage = "stt"

    @abstractmethod
    async def transcribe(self, requests: Sequence[STTRequest]) -> List[STTResult]:
        """Transcribe a batch of utterances.

        Returns one result per request, in the same order. A request that
        fails or is cancelled gets an AdapterError in its slot (Cancelled for
        cancellation) instead of failing the whole batch. The engine sends at
        most `capabilities.max_batch` requests per call.
        """

    async def open_stream(self, language: Optional[str] = None, session_id: Optional[str] = None) -> STTStream:
        """A live connection for one conversation, for a runtime whose `capabilities.streaming_input` is
        True: the engine then uses this instead of `transcribe`. Raises an AdapterError if it can't connect."""
        raise NotImplementedError(f"{type(self).__name__} doesn't transcribe live")


class TranscribePace:
    """How often a turn is transcribed again while the person is still talking.

    Only for following them as they speak (live text, wait rules and turn detectors that read the
    words so far). When they pause, what hasn't been transcribed yet always is, so a slower pace
    costs fresher words, never lost ones.

    One pace is shared by every call at once, so keep no state on it. `next_after` is called on the
    event loop after each pass, so it must be quick (no I/O). One that raises, or answers something
    other than seconds, is logged once per call and the default pace takes over.
    """

    name: str = "pace"

    def next_after(self, *, took_s: float, turn_s: float) -> Optional[float]:
        """Seconds of new speech before the next pass, or None to wait until they pause (someone who
        never does is still checked every 10 s or so).

        took_s   how long this call's last pass took, waiting for the model included; 0 before the first
        turn_s   seconds of speech in the turn so far
        """
        raise NotImplementedError
