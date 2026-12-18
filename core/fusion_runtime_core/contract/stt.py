"""Speech-to-text runtime contract."""
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Union

from fusion_runtime_core.contract.common import AdapterError, ModelRuntime, Request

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
