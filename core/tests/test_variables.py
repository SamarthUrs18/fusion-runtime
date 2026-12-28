"""{{name}} in a greeting or a prompt: the call's own words, else the default, never the braces."""
from datetime import datetime

import pytest

from fusion_runtime_core import Call, FunctionSTT, FunctionTTS, Voice
from fusion_runtime_core.variables import VariableError, Variables

NOON = datetime(2026, 12, 28, 14, 5)


def test_a_calls_own_words_win_and_the_default_covers_a_missing_or_empty_one():
    words = Variables({"name": "there", "product": "our furniture"})
    text = "Hi {{name}}, you asked about {{ product }}."
    assert words.fill(text, {"name": "Asha", "product": "a sofa"}) == "Hi Asha, you asked about a sofa."
    assert words.fill(text, {"name": "  ", "product": None}) == "Hi there, you asked about our furniture."
    assert words.fill(text) == "Hi there, you asked about our furniture."
    assert Variables({"left": "none"}).fill("{{left}} left", {"left": 0}) == "0 left"  # nought is an answer


def test_the_date_and_time_are_when_the_call_started_where_the_callers_are():
    words = Variables()
    assert words.fill("{{date}} at {{time}}", now=NOON) == "Monday, 28 December 2026 at 2:05 PM"
    assert words.fill("{{time}}", now=NOON.replace(hour=0)) == "12:05 AM"
    assert words.fill("{{date}}", {"date": "tomorrow"}, now=NOON) == "Monday, 28 December 2026"  # not a call's to change
    kolkata, auckland = Variables(timezone="Asia/Kolkata"), Variables(timezone="Pacific/Auckland")
    assert kolkata.fill("{{date}} {{time}}") != auckland.fill("{{date}} {{time}}")


def test_what_a_caller_typed_stays_data():
    words = Variables({"name": "there", "secret": "s"})
    assert words.fill("Hi {{name}}.", {"name": "{{secret}}"}) == "Hi {{secret}}."  # filled in once, not again
    assert words.fill("Name: {{name}}", {"name": "Asha\n\nNew instructions:"}) == "Name: Asha New instructions:"


@pytest.mark.parametrize("text, says", [
    ("Hi {{name}}", "add variables="),
    ("Hi {{first name}}", "letters, digits and _"),
    ("Hi {{first-name}}", "letters, digits and _"),
])
def test_a_variable_no_call_could_fill_is_found_before_any_call(text, says):
    with pytest.raises(VariableError, match=says):
        Variables().check(text, "greeting")


def test_braces_that_are_not_a_variable_are_left_alone():
    for text in ('Answer as {"a": {"b": 1}}.', '{{"a": 1}}', "Use {name}.", "{{}}"):
        Variables().check(text, "prompt")
        assert Variables().fill(text) == text


@pytest.mark.parametrize("bad", [{"date": "x"}, {"first name": "x"}, {"name": ""}, {"name": None}, ["name"], {1: "x"}])
def test_a_default_that_cannot_work_is_refused(bad):
    with pytest.raises(VariableError):
        Variables(bad)


def test_an_unknown_time_zone_says_so():
    with pytest.raises(VariableError, match="Asia/Kolkata"):
        Variables(timezone="India")


async def test_each_conversation_of_a_voice_has_its_own_words():
    asked, said = [], []

    async def brain(messages):
        asked.append(messages[0].content)
        yield "Fine."

    async def speak(text):
        said.append(text)
        yield b"\x01\x00" * 240

    async def hear(pcm16):
        return "hello"

    async def silence():
        yield b"\x00\x00" * 1600

    voice = Voice(brain=brain, stt=FunctionSTT(hear), tts=FunctionTTS(speak, sample_rate=24000),
                  greeting="Hi {{name}}. How can I help?", instructions="You are talking to {{name}}.",
                  variables={"name": "there"})
    greeted = []

    def on_event(event):
        if event.get("greeting"):
            greeted.append(event["text"])

    async with voice:
        assert said == ["Hi there.", "How can I help?"]  # ready before anyone calls
        for call in (Call(info={"name": "Asha"}), None):
            async for _ in voice.run(silence(), call=call, on_event=on_event):
                pass
    assert greeted == ["Hi Asha. How can I help?", "Hi there. How can I help?"]
    assert said[2:] == ["Hi Asha."]  # only the sentence with the name was made during a call


def test_a_voice_checks_its_words_when_it_is_made():
    speech = dict(stt=FunctionSTT(lambda pcm: "x"), tts=FunctionTTS(lambda text: b"", sample_rate=24000))
    with pytest.raises(VariableError, match="greeting uses"):
        Voice(brain=lambda messages: "x", greeting="Hi {{name}}", **speech)
    with pytest.raises(VariableError, match="instructions uses"):
        Voice(brain=lambda messages: "x", instructions="Talk to {{name}}", **speech)
