"""Numbers read out in pieces: the words so far end in a digit, so the agent waits longer."""
import pytest

from fusion_runtime_core.engine.text import ends_in_number


@pytest.mark.parametrize("text", ["My order number is 1-0.", "4, 3.", "it is 1 0", "Order 1042?", "(10)",
                                  "नंबर है १०।", "1-0…"])
def test_ends_in_a_number(text):
    assert ends_in_number(text)


@pytest.mark.parametrize("text", ["", "Hello.", "Order 10 please.", "one zero", "...", "It's 10 o'clock."])
def test_does_not(text):
    assert not ends_in_number(text)
