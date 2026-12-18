"""Turn detection runtime contract: has the user finished their turn?

Silence alone is a poor signal: people pause mid-sentence ("I'd like a table
for... four"), and waiting long enough to be safe makes every reply feel slow.
A turn detector looks at what was said (and, if it wants, the conversation so
far and the audio) and returns how likely it is that the user is done. The
engine turns that into how much silence to wait for:

    likely done        (>= likely_threshold)     short wait   (min_confident_silence_ms)
    unsure                                       normal wait  (min_silence_ms)
    likely mid-thought (< unlikely_threshold)    long wait    (max_silence_ms)

So a detector never ends a turn by itself: silence still has to confirm it,
and a slow or failing detector only leaves the default wait in place; it
can never hang a call.

Detectors can be text models (end-of-utterance classifiers over the
transcript and recent messages), audio models (prosody: pitch and pace at
the end of speech), heuristics, or a call to a service. Declare what you use
with `uses_audio` / `uses_history` so the engine only collects what's needed.
"""
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Sequence

from fusion_runtime_core.contract.common import ModelRuntime, Request
from fusion_runtime_core.contract.llm import Message


@dataclass(kw_only=True)
class TurnRequest(Request):
    transcript: str  # what the user has said this turn so far (latest cumulative transcript)
    history: Sequence[Message] = ()  # earlier messages in the call, oldest first (when uses_history)
    audio: Optional[bytes] = None  # this turn's speech, 16-bit mono PCM (when uses_audio), most recent last
    sample_rate: int = 16000
    silence_ms: float = 0.0  # silence since the user last spoke, for detectors that weigh it themselves


@dataclass
class TurnPrediction:
    end_of_turn: float  # probability in [0, 1] that the user has finished speaking
    extra: dict = field(default_factory=dict)  # detector-specific details, for logs


class TurnDetector(ModelRuntime):
    stage = "turn"
    uses_audio: bool = False
    uses_history: bool = False
    refines_wait: bool = True  # False for detectors whose answer never changes (the built-in silence detector)

    @abstractmethod
    async def predict(self, request: TurnRequest) -> TurnPrediction:
        """How likely is it that the user has finished their turn?

        Must not block the event loop (run model inference in a thread).
        Should answer in well under 100 ms; the engine keeps using the last
        answer while a new one is computed. Raise Cancelled if the request
        is cancelled, InvalidRequest for an empty transcript.
        """


@dataclass(frozen=True)
class Wait:
    """A wait rule's answer: how long to wait before answering, and what to say meanwhile, if anything.

    ms                    silence before the turn ends. With `acknowledge`, counted from when the
                          acknowledgement finished playing, so saying it doesn't use up the caller's time.
    acknowledge           said while the turn stays open ("Mm-hm.", or digits read back), after the
                          caller has paused `acknowledge_after_ms`. It isn't a reply: the brain isn't
                          asked, it isn't kept in the conversation, and talking over it is the caller
                          carrying on, not cutting in. Said once for the same words.
    """

    ms: int
    acknowledge: Optional[str] = None
    acknowledge_after_ms: int = 600


class WaitRule:
    """How long to wait before answering, from the words said so far.

    The agent answers after `min_silence_ms` (Turns wait_ms) of silence. A rule changes that for
    words that usually go on after a pause ("my number is 98 45 ..."), and can have the agent
    acknowledge each piece the way a person taking down a phone number does. Several rules can be
    given; when more than one answers, the longest wait wins. A turn detector's answer, when there
    is one, comes first.

    Rules are shared by every call at once, so keep no state on them: what this turn has already
    acknowledged is passed in. `wait` is called each time the words change, on the event loop, so it
    must be quick (no I/O). A rule that raises is logged once per call and skipped; it never holds a
    turn up.
    """

    name: str = "rule"

    def wait(self, transcript: str, *, acknowledged: str = "", language: Optional[str] = None) -> Optional[Wait]:
        """The wait for these words, or None to leave it to the other rules (or the default).

        transcript     what the caller has said this turn so far
        acknowledged   the transcript as it was when this turn was last acknowledged ("" if never)
        language       the language heard, when known
        """
        raise NotImplementedError
