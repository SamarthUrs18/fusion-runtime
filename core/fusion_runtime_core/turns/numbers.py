"""Numbers read out in pieces: wait for the rest, and optionally acknowledge each piece.

People read out phone, order and card numbers a few digits at a time, pausing between pieces, and
on a call they often wait for an "mm-hm" before going on. Answering the first piece looks up the
wrong order: on 13 Dec "my order number is one zero ... four three" was answered in two halves, and
on 15 Dec "it is 1 0" was looked up as order 104.

    NumbersReadOut()                        # after a number, wait 1 s instead of answering (the default)
    NumbersReadOut(acknowledge="Mm-hm.")    # and say "Mm-hm." after each piece of 3+ digits
    NumbersReadOut(acknowledge="repeat")    # or read each piece back: "9, 8, 4, 5."

Whisper writes the digits whatever the language, so this needs no word lists.
"""
from typing import Optional

from fusion_runtime_core.contract.turn import Wait, WaitRule
from fusion_runtime_core.engine.text import ends_in_number

REPEAT = "repeat"


def _digits(text: str) -> str:
    return "".join(ch for ch in text if ch.isdecimal())


class NumbersReadOut(WaitRule):
    """Wait longer when the words end in a number, and acknowledge each piece if asked to.

    wait_ms                after words ending in a number, the silence before answering
    acknowledge            None (just wait), a phrase to say ("Mm-hm."), or "repeat" to read the
                           new digits back
    acknowledge_after_ms   how long the caller pauses before the acknowledgement
    then_wait_ms           after an acknowledgement, how long the caller has to carry on, counted
                           from when it finished playing
    min_digits             new digits a piece needs to be acknowledged, so "a table for 4" isn't
    """

    name = "numbers"

    def __init__(self, wait_ms: int = 1000, *, acknowledge: Optional[str] = None, acknowledge_after_ms: int = 600,
                 then_wait_ms: int = 2000, min_digits: int = 3) -> None:
        for setting, value in (("wait_ms", wait_ms), ("acknowledge_after_ms", acknowledge_after_ms),
                               ("then_wait_ms", then_wait_ms), ("min_digits", min_digits)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"NumbersReadOut({setting}=...) must be a whole number, 0 or more, got {value!r}")
        if acknowledge is not None and (not isinstance(acknowledge, str) or not acknowledge.strip()):
            raise ValueError(f'NumbersReadOut(acknowledge=...) is a phrase to say or "repeat", got {acknowledge!r}')
        if acknowledge is not None and acknowledge_after_ms >= wait_ms:
            raise ValueError(
                f"NumbersReadOut(acknowledge_after_ms={acknowledge_after_ms}) must be shorter than "
                f"wait_ms={wait_ms}: the turn would end before the acknowledgement is said")
        self.wait_ms, self.acknowledge = wait_ms, acknowledge
        self.acknowledge_after_ms, self.then_wait_ms, self.min_digits = acknowledge_after_ms, then_wait_ms, max(1, min_digits)

    def wait(self, transcript: str, *, acknowledged: str = "", language: Optional[str] = None) -> Optional[Wait]:
        if not ends_in_number(transcript):
            return None
        if self.acknowledge is None:
            return Wait(self.wait_ms)
        new = _digits(transcript)[len(_digits(acknowledged)):] if acknowledged else _digits(transcript)
        if len(new) >= self.min_digits:
            phrase = ", ".join(new) + "." if self.acknowledge == REPEAT else self.acknowledge
            return Wait(self.then_wait_ms, acknowledge=phrase, acknowledge_after_ms=self.acknowledge_after_ms)
        # Nothing new to acknowledge: after an acknowledgement the caller gets their time to go on
        return Wait(self.then_wait_ms if acknowledged else self.wait_ms)

    def __repr__(self) -> str:
        ack = f", acknowledge={self.acknowledge!r}" if self.acknowledge is not None else ""
        return f"NumbersReadOut(wait_ms={self.wait_ms}{ack})"


def default_wait_rules(turn_config) -> list:
    """The rules when none are given: numbers read out in pieces, with TurnSettings.number_wait_ms."""
    number_wait = getattr(turn_config, "number_wait_ms", 0) or 0
    return [NumbersReadOut(number_wait)] if number_wait > 0 else []
