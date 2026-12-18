"""How often speech is transcribed while someone is still talking.

Whisper-style models take a clip and return its text, so to follow someone as they speak the engine
transcribes their turn so far again and again. A fast model does that in a fraction of a second. A
slow one can take longer than the speech it was given: passes then queue up behind each other, and
the agent answers long after the person stopped (with 1.3 s a pass: 4.5 s late after 11 s of
speech, and worse the longer they talk; 19 Dec 2026).

    SteadyPace()                  # every second, less often when the model needs longer (the default)
    SteadyPace(every_s=0.5)       # live text sooner, for a fast model
    SteadyPace(max_busy=0.25)     # leave more of the machine to the rest

For a pace of your own, subclass fusion_runtime_core.contract.stt.TranscribePace. No pace loses
words: when the person pauses, whatever hasn't been transcribed yet always is.
"""
from typing import Optional

from fusion_runtime_core.contract.stt import TranscribePace


class SteadyPace(TranscribePace):
    """Transcribe again after every `every_s` seconds of new speech, or later if the last pass was slow.

    every_s    seconds of new speech between passes, when the model keeps up
    max_busy   the most of the time the model may spend on this, 0 to 1. At 0.5, a pass that took
               2 s is followed by one after 4 s of new speech. 1 lets it work without a break
    """

    name = "steady"

    def __init__(self, every_s: float = 1.0, *, max_busy: float = 0.5) -> None:
        if not isinstance(every_s, (int, float)) or isinstance(every_s, bool) or not 0.1 <= every_s <= 30:
            raise ValueError(f"SteadyPace(every_s=...) is seconds, 0.1 to 30, got {every_s!r}")
        if not isinstance(max_busy, (int, float)) or isinstance(max_busy, bool) or not 0 < max_busy <= 1:
            raise ValueError(f"SteadyPace(max_busy=...) is a share of the time, above 0 and up to 1, got {max_busy!r}")
        self.every_s, self.max_busy = float(every_s), float(max_busy)

    def next_after(self, *, took_s: float, turn_s: float) -> Optional[float]:
        return max(self.every_s, took_s / self.max_busy)

    def __repr__(self) -> str:
        return f"SteadyPace(every_s={self.every_s:g}, max_busy={self.max_busy:g})"
