"""Per-call conversation history: sent to the LLM, trimmed to fit, honest about interruptions."""
from fusion_runtime.config import PipelineConfig
from fusion_runtime.contract import LLMChunk
from fusion_runtime.engine import PipelineOrchestrator
from fusion_runtime.engine.conversation import Conversation
from fusion_runtime.engine.streaming import PartialTranscript


def roles(messages):
    return [m.role for m in messages]


def test_first_turn_is_system_and_user():
    conversation = Conversation("be brief")
    assert [(m.role, m.content) for m in conversation.messages_for("hi")] == [("system", "be brief"), ("user", "hi")]


def test_previous_turns_are_included_in_order():
    conversation = Conversation("sys")
    conversation.add_turn("book a table", "For how many people?")
    messages = conversation.messages_for("for two")
    assert [(m.role, m.content) for m in messages] == [
        ("system", "sys"), ("user", "book a table"), ("assistant", "For how many people?"), ("user", "for two"),
    ]
    assert conversation.turns == 1


def test_message_limit_keeps_the_most_recent_exchanges():
    conversation = Conversation("sys", max_messages=4)
    for i in range(5):
        conversation.add_turn(f"q{i}", f"a{i}")
    messages = conversation.messages_for("now")
    assert [m.content for m in messages] == ["sys", "q3", "a3", "q4", "a4", "now"]
    assert len(conversation.history) <= 8  # memory stays bounded on long calls


def test_character_budget_drops_oldest_history_first_and_never_starts_on_a_reply():
    conversation = Conversation("s", max_chars=30)
    conversation.add_turn("first question", "first answer")  # 26 chars
    conversation.add_turn("q2", "a2")
    messages = conversation.messages_for("now")
    assert [m.content for m in messages] == ["s", "q2", "a2", "now"]
    assert roles(messages)[1] == "user"


def test_budget_from_context_leaves_room_for_the_reply():
    conversation = Conversation.for_context("s", n_ctx=2048, reply_tokens=256)
    assert conversation.max_chars == (2048 - 256) * 3


def test_interrupted_reply_is_kept_as_far_as_it_got():
    conversation = Conversation("sys")
    conversation.add_turn("tell me the hours", "We open at nine and", interrupted=True)
    assert conversation.history[-1].content == "We open at nine and"
    assert conversation.history[-1].cut_off


def test_only_a_reply_the_user_talked_over_is_marked_cut_off():
    conversation = Conversation("sys")
    finished = conversation.add_turn("hi", "Hello, how can I help?")
    assert not finished[-1].cut_off
    conversation.revise_reply(finished, "Hello,")  # talked over while it still played
    assert conversation.history[-1].content == "Hello," and conversation.history[-1].cut_off
    assert all(not m.cut_off for m in conversation.history if m.role == "user")


def test_the_cut_off_mark_never_reaches_a_model():
    """Small models copied a marker in the text word for word (13 Dec 2026), so the flag rides on
    the message and the request a model gets has the heard words only."""
    from fusion_runtime.contract import Message
    from fusion_runtime.runtimes.llama_cpp.llm import _to_openai
    from fusion_runtime.runtimes.openai_http.llm import _message

    cut = Message(role="assistant", content="We open at nine and", cut_off=True)
    for sent in (_message(cut), _to_openai(cut)):
        assert sent == {"role": "assistant", "content": "We open at nine and"}


def test_interruption_before_any_reply_carries_the_words_into_the_next_message():
    conversation = Conversation("sys")
    conversation.add_turn("I want to", "", interrupted=True)
    assert conversation.history == []
    assert [m.content for m in conversation.messages_for("change my order")] == ["sys", "I want to change my order"]
    conversation.add_turn("change my order", "Which order?")
    assert conversation.history[0].content == "I want to change my order"
    assert conversation.messages_for("the last one")[-1].content == "the last one"


class RecordingLLM:
    def __init__(self):
        self.calls = []

    async def generate(self, request):

        messages = request.messages
        self.calls.append([(m.role, m.content) for m in messages])
        yield LLMChunk(text="Sure.")
        yield LLMChunk(finish_reason="stop")


async def test_llm_stage_sends_history_on_later_turns():
    orch = PipelineOrchestrator.__new__(PipelineOrchestrator)
    orch.config = PipelineConfig()
    orch.llm = RecordingLLM()
    conversation = Conversation("sys")

    async def one_turn(text):
        yield PartialTranscript(text=text, confidence=1.0, latency_ms=0)

    for text in ("book a table", "for two"):
        async for _ in orch._llm_stage(one_turn(text), "sys",
                                       conversation=conversation):
            pass

    assert orch.llm.calls[0] == [("system", "sys"), ("user", "book a table")]
    assert orch.llm.calls[1] == [("system", "sys"), ("user", "book a table"), ("assistant", "Sure."), ("user", "for two")]
    assert orch.scheduler("llm").completed == 2 and orch.scheduler("llm").in_flight == 0


def test_retracting_a_turn_carries_the_words_and_drops_the_cut_off_reply():
    conversation = Conversation("sys")
    conversation.add_turn("book a table", "For how many?")
    conversation.add_turn("hello", "Hi! How can I")
    assert conversation.retract_last_turn() == "hello"
    assert conversation.has_carried_text
    messages = conversation.messages_for("my name is Priya")
    assert [m.content for m in messages] == ["sys", "book a table", "For how many?", "hello my name is Priya"]
    assert Conversation("sys").retract_last_turn() is None


def lookup_turn(conversation, user, result, reply):
    from fusion_runtime.contract import Message, ToolCall
    asked = Message(role="assistant", content="", tool_calls=(ToolCall("c1", "lookup", "{}"),))
    answered = Message(role="tool", content=result, name="lookup", tool_call_id="c1")
    conversation.add_turn(user, reply, steps=[asked, answered])


def test_a_turn_with_tools_is_trimmed_as_one_piece():
    conversation = Conversation("sys", max_messages=5)
    conversation.add_turn("hi", "Hello.")
    lookup_turn(conversation, "where is 1042", "shipped", "It shipped.")
    # Both turns are 6 messages; the older one goes whole, and the tool result keeps its call
    assert roles(conversation.messages_for("thanks")) == ["system", "user", "assistant", "tool", "assistant", "user"]


def test_retracting_a_turn_with_tools_removes_all_of_it():
    conversation = Conversation("sys")
    lookup_turn(conversation, "where is", "shipped", "It")
    assert conversation.retract_last_turn() == "where is"
    assert conversation.history == []
    assert conversation.messages_for("order 1042")[-1].content == "where is order 1042"


def test_old_tool_results_are_shortened_recent_ones_are_not():
    conversation = Conversation("sys")
    lookup_turn(conversation, "first", "x" * 2000, "One.")
    lookup_turn(conversation, "second", "y" * 2000, "Two.")
    lookup_turn(conversation, "third", "z" * 2000, "Three.")
    tool_results = [m.content for m in conversation.messages_for("now") if m.role == "tool"]
    assert len(tool_results[0]) < 600 and tool_results[0].endswith("(shortened)")
    assert tool_results[1:] == ["y" * 2000, "z" * 2000]
    assert len(conversation.history[2].content) == 2000  # stored in full; only the prompt is shortened


def test_a_lookup_with_no_words_after_it_is_still_kept():
    conversation = Conversation("sys")
    lookup_turn(conversation, "where is 1042", "shipped", "")
    assert roles(conversation.history) == ["user", "assistant", "tool"]
    assert not conversation.has_carried_text
