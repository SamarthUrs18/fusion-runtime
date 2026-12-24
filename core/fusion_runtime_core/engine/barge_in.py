"""Interruption ("barge-in") state shared between generation and the watcher."""
import asyncio
import time
from dataclasses import dataclass, field
from typing import List, Optional

# Speech runs at roughly 14 characters a second; used only to guess how long a sentence whose audio
# was still being made would have lasted.
SECONDS_PER_CHAR = 0.07


@dataclass
class _Sentence:
    text: str
    round: int
    audio_s: float = 0.0
    complete: bool = False  # all of its audio was sent


@dataclass
class SpokenReply:
    """What of one reply went out as audio, sentence by sentence, and when the user began to hear it.

    A reply is written faster than it's spoken, so when the user cuts in, most of what the brain
    wrote was never heard. The conversation history records what was (`heard`), not the whole
    reply: otherwise the model goes on as if it had told the user things they never heard.
    """
    sentences: List[_Sentence] = field(default_factory=list)
    first_audio_at: Optional[float] = None  # time.monotonic() the first audio went out
    playback_started_at: Optional[float] = None  # when the client reported it started playing
    round: int = 0  # tool rounds: the reply after a tool call is a new round
    plays_until: Optional[float] = None  # time.monotonic() the audio sent so far can't have finished before
    turn_id: Optional[str] = None  # the turn this replies to (it may still be playing after that turn ended)
    failed: Optional[Exception] = None  # text-to-speech failed: nothing more of this reply is said

    def start_sentence(self, text: str) -> int:
        self.sentences.append(_Sentence(text=text.strip(), round=self.round))
        return len(self.sentences) - 1

    def add_audio(self, index: int, seconds: float) -> None:
        now = time.monotonic()
        if self.first_audio_at is None:
            self.first_audio_at = now
        self.plays_until = max(self.plays_until or now, now) + seconds
        self.sentences[index].audio_s += seconds

    def finish_sentence(self, index: int) -> None:
        self.sentences[index].complete = True

    def next_round(self) -> None:
        self.round += 1

    def heard(self, at: Optional[float], round: Optional[int] = None) -> str:
        """The words the user had heard by `at` (time.monotonic()), from `round` only if given.

        Playback starts when the client said it did (or when the first audio went out, for clients
        that don't say) and runs in real time from there. A sentence the user was in the middle of
        keeps the share of its words already spoken, as they are: no mark where it was cut, as small
        models repeat one word for word ("assist you,—", 13 Dec 2026). A cut_off flag on the stored
        message is planned instead.
        """
        start = self.first_audio_at
        if self.playback_started_at is not None and start is not None and self.playback_started_at > start:
            start = self.playback_started_at
        if start is None or at is None:
            return ""
        left = max(0.0, at - start)
        pieces: List[str] = []
        for sentence in self.sentences:
            if sentence.audio_s <= 0 or left <= 0:
                break
            if round is None or sentence.round == round:
                length = sentence.audio_s if sentence.complete else max(sentence.audio_s,
                                                                        len(sentence.text) * SECONDS_PER_CHAR)
                if left >= length and sentence.complete:
                    pieces.append(sentence.text)
                else:
                    spoken = min(left, sentence.audio_s) / length
                    words = sentence.text.split()
                    some = words[:int(len(words) * spoken)]
                    if some:
                        pieces.append(" ".join(some))
                    break
            left -= sentence.audio_s
        return " ".join(pieces)


@dataclass
class BargeInState:
    """Coordinates interruption ("barge-in") between the reply generation
    loop and an independent watcher task that keeps scanning incoming audio
    for real user speech while the bot is talking.

    "Talking" has two parts. `generating` covers the server producing a
    reply; `playing` is reported by the client and covers audio still coming
    out of its speaker — which usually outlasts generation by seconds, since
    text is produced faster than it's spoken. Watching generation alone left
    the end of every reply impossible to interrupt.

    Once an interruption fires, `speaking` stays False until the next reply
    starts, so a single interruption can't fire twice. The watcher still
    requires *sustained* speech, since a client without echo cancellation
    can't promise echo-free audio — see `_barge_in_watcher`.

    `speaking_since` (time.monotonic) is when the bot became audible. The
    watcher can lag behind the audio (model loading, a slow moment, audio
    sent faster than real time), so it compares each frame's *arrival* time
    against this, rather than asking whether the bot is speaking at the
    moment the frame gets processed. Otherwise the user's own words from
    just before the reply started count as talking over the bot.
    """
    generating: bool = False
    playing: bool = False
    interrupted: asyncio.Event = field(default_factory=asyncio.Event)
    speaking_since: Optional[float] = None
    fired_at: Optional[float] = None  # time.monotonic() of the latest interruption
    # When the caller started the speech that cut in, on the audio's arrival clock (None if unknown).
    # Earlier than fired_at by the speech it took to count, plus any lag in checking it.
    speech_started_at: Optional[float] = None
    _fired: bool = False
    # Held off: this speech must be heard in full (a greeting that says "this call is recorded").
    # Ends when the client reports it finished playing, or when the next reply starts.
    protected: bool = False
    # The reply being said now: what of it went out as audio, so a cut-off reply is recorded as heard
    reply: SpokenReply = field(default_factory=SpokenReply)
    # Set by the speech stage: replies' audio is recorded in `reply`. Without it (the conversation
    # loop driven on its own, with no speech) there's no knowing what was heard.
    audio_tracked: bool = False

    @property
    def speaking(self) -> bool:
        return (self.generating or self.playing) and not self._fired

    @property
    def fired(self) -> bool:
        """The user talked over the reply being made now. Reset when the next reply starts."""
        return self._fired

    @property
    def can_interrupt(self) -> bool:
        return self.speaking and not self.protected

    def protect(self):
        """Hold interruptions off until what's being said now has finished playing."""
        self.protected = True

    def mark_speaking(self):
        self.generating = True
        self.protected = False
        self._fired = False
        self.reply = SpokenReply()
        self.speaking_since = time.monotonic()
        self.interrupted.clear()

    def mark_acknowledging(self):
        """A short acknowledgement said while the caller is still taking their turn ("Mm-hm."). Said in
        full: talking over it is the caller carrying on, not cutting in, so it never fires. Recorded on
        its own, so the last reply's record (what was heard of it) is left as it was settled."""
        self._fired = False
        self.protected = True
        self.reply = SpokenReply()

    def mark_idle(self):
        self.generating = False
        self.interrupted.clear()

    def set_playing(self, playing: bool):
        if playing and not self.generating and not self.playing and self.speaking_since is None:
            self.speaking_since = time.monotonic()
        if playing and self.reply.first_audio_at is not None and self.reply.playback_started_at is None:
            self.reply.playback_started_at = time.monotonic()
        self.playing = playing
        if not playing and not self.generating:
            self.speaking_since = None
            self.protected = False  # the protected speech has been heard in full

    def fire(self, speech_started_at: Optional[float] = None):
        """Record an interruption: cancels in-flight generation and stops
        watching until the next reply starts."""
        self._fired = True
        self.fired_at = time.monotonic()
        self.speech_started_at = speech_started_at
        self.interrupted.set()
