"""Passing a call to a person: call.transfer() and the transfer_to tool, in real conversations."""
import pytest
from test_call import SETTINGS, SPEECH, Scripted, converse, make_voice, mic, speaks, transcribe

from fusion_runtime_core import Call, FunctionSTT, VoiceEngine, tool, transfer_to
from fusion_runtime_core.call import NOBODY_ANSWERED, CantTransfer, transfer_target
from fusion_runtime_core.tools import ToolError, as_tools

DESK = "+15550100200"


async def run_engine(llm, *audio, tools, call, **kwargs):
    engine = VoiceEngine(SETTINGS, stt=FunctionSTT(transcribe), llm=llm, tts=speaks(0.3))
    await engine.initialize()
    events = []
    async for _ in engine.run_pipeline(mic(*audio), "Be brief.", tools=tools, call=call, on_event=events.append, **kwargs):
        pass
    await engine.shutdown()
    return [e["text"] for e in events if e["type"] == "response" and e["is_final"]], events


async def test_the_caller_is_put_through_once_the_agent_has_said_so():
    llm = Scripted(["", "transfer_call"], ["Connecting you now."])
    call = Call(via="twilio", can_transfer=True)
    said, events = await run_engine(llm, SPEECH, tools=[transfer_to(DESK, ring_s=20)], call=call)
    assert said == ["Connecting you now."] and events[-1]["type"] == "ended"
    assert call.ended and call.transferring_to.to == DESK and call.transferring_to.ring_s == 20
    assert "once you have told them so" in llm.requests[1].messages[-1].content
    assert DESK not in str(llm.requests), "the model is never told the number"


async def test_talking_over_it_takes_the_transfer_back():
    call = Call(can_transfer=True)

    async def brain(messages, turn):
        yield "Connecting you now."
        if turn.call.transferring_to is None and len(messages) < 3:
            turn.call.transfer(DESK)
        else:
            turn.call.end()

    voice = make_voice(brain, seconds=3.0)
    _, _, events = await converse(voice, mic(SPEECH, 2.0, SPEECH), call=call)
    await voice.close()
    assert events.count("interrupted") == 1 and call.ended and call.transferring_to is None


async def test_a_line_that_cant_transfer_offers_to_take_a_message():
    llm = Scripted(["", "transfer_call"], ["I can't put you through. Can I take a message?"], ["Goodbye!", "bye"])

    @tool
    def bye(call: Call) -> str:
        """Hang up."""
        call.end()
        return "ok"

    call = Call(via="websocket")
    said, _ = await run_engine(llm, SPEECH, 1.5, SPEECH, tools=[transfer_to(DESK), bye], call=call)
    assert said[0].startswith("I can't put you through") and call.transferring_to is None
    assert "can't be transferred" in llm.requests[1].messages[-1].content
    with pytest.raises(CantTransfer, match="websocket"):
        Call(via="websocket").transfer(DESK)


async def test_back_from_a_transfer_nobody_answered_the_agent_remembers_the_call():
    first = Call("+15550100001", via="twilio", provider_id="CA1", info={"plan": "gold"}, can_transfer=True)
    await run_engine(Scripted(["Connecting you now.", "transfer_call"]), SPEECH, tools=[transfer_to(DESK)], call=first)
    llm = Scripted(["Noted. Goodbye!", "hang_up"])
    from fusion_runtime_core import hang_up

    again = first._back_to_the_agent()
    said, _ = await run_engine(llm, 1.0, SPEECH, tools=[hang_up], call=again, greeting=NOBODY_ANSWERED)
    assert said == [NOBODY_ANSWERED, "Noted. Goodbye!"]
    assert (again.caller, again.info, again.can_transfer) == ("+15550100001", {"plan": "gold"}, True)
    messages = llm.requests[0].messages
    assert "nobody answered" in messages[0].content
    # The transfer isn't shown: seeing it, a 7B rang the person again when the caller said "Okay." (1 Jan)
    assert [(m.role, m.content) for m in messages[2:3]] == [("assistant", NOBODY_ANSWERED)] and not messages[2].tool_calls
    assert [m.role for m in messages[1:]] == ["user", "assistant", "user"]


async def test_after_nobody_answered_it_rings_again_only_when_the_model_insists():
    first = Call(via="twilio", can_transfer=True)
    await run_engine(Scripted(["Connecting you now.", "transfer_call"]), SPEECH, tools=[transfer_to(DESK)], call=first)
    again = first._back_to_the_agent()
    llm = Scripted(["", "transfer_call"], ["What's the message?"], ["", "transfer_call"], ["Trying them again."])
    said, _ = await run_engine(llm, 1.0, SPEECH, 1.5, SPEECH, tools=[transfer_to(DESK)], call=again, greeting=NOBODY_ANSWERED)
    assert said == [NOBODY_ANSWERED, "What's the message?", "Trying them again."]
    assert llm.requests[1].messages[-1].content.startswith("Not done: nobody answered")
    assert again.ended and again.transferring_to.to == DESK


def test_only_a_real_number_is_taken():
    assert transfer_target("+1 (555) 010-0200") == DESK and transfer_target("sip:desk@example.com") == "sip:desk@example.com"
    for bad in ("5550100200", "+0123456789", "", None, "sip:a@b><Hangup/>", "+1555010020x"):
        with pytest.raises(ValueError, match="country code"):
            transfer_target(bad)
    with pytest.raises(ValueError):
        transfer_to("5550100200")
    with pytest.raises(ValueError, match="ring_s"):
        Call(can_transfer=True).transfer(DESK, ring_s=0)
    with pytest.raises(ToolError, match="when"):
        transfer_to(DESK, when=" ")


def test_several_people_to_transfer_to():
    sales, billing = as_tools([transfer_to(DESK, to="sales", when="they want to buy"),
                               transfer_to("+15550100300", to="Billing team")])
    assert (sales.name, billing.name) == ("transfer_to_sales", "transfer_to_billing_team")
    assert "saying it does nothing" in sales.description  # without it Qwen 7B said so and didn't do it (1 Jan)
    assert "they want to buy" in sales.description and sales.parameters.get("properties", {}) == {}
