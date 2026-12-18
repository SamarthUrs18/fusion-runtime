"""A LangGraph agent as the brain, against the real library (fake chat models, no network).

What a voice call needs beyond a chat: only the reply's words are spoken (not tool calls or
results), and a graph that keeps memory is kept in step when a turn doesn't go as it thinks
(talked over, cut in mid-run, withdrawn because the user carried on).
"""
import asyncio
import warnings

import pytest

pytest.importorskip("langgraph")

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.tools import tool as lc_tool  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402

from fusion_runtime_core import langgraph_brain  # noqa: E402
from fusion_runtime_core.brain import BrainLLM, BrainTurn  # noqa: E402
from fusion_runtime_core.contract import CancelToken, LLMRequest, Message  # noqa: E402
from fusion_runtime_core.langgraph_brain import LangGraphBrain  # noqa: E402

warnings.filterwarnings("ignore", message=".*create_react_agent.*")


class Scripted(FakeMessagesListChatModel):
    """Answers from a list, and records what it was shown each time."""

    seen: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.seen.append([(m.type, m.content) for m in messages])
        return super()._generate(messages, *args, **kwargs)


def model(*replies):
    return Scripted(responses=[r if isinstance(r, AIMessage) else AIMessage(content=r) for r in replies], seen=[])


def chat_graph(llm, checkpointer=None, name="agent"):
    async def agent(state):
        return {"messages": [await llm.ainvoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node(name, agent)
    graph.add_edge(START, name)
    graph.add_edge(name, END)
    return graph.compile(checkpointer=checkpointer)


def react_graph(llm, tools, checkpointer):
    from langgraph.prebuilt import create_react_agent

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return create_react_agent(llm, tools=tools, checkpointer=checkpointer)


def user(text):
    return Message(role="user", content=text)


def said(text, cut_off=False):
    return Message(role="assistant", content=text, cut_off=cut_off)


async def reply(brain, messages, turn_id, session="call-1", replaces=None, stop_after=None):
    """Run one turn; `stop_after` pieces, then close it, as the engine does when the user cuts in."""
    pieces = []
    stream = brain([Message(role="system", content=""), *messages], BrainTurn(session, turn_id, replaces))
    try:
        async for piece in stream:
            pieces.append(piece)
            if stop_after is not None and len(pieces) >= stop_after:
                break
    finally:
        await stream.aclose()
    return "".join(pieces)


async def thread_messages(brain, session="call-1"):
    call = brain._calls[session]
    state = await brain.graph.aget_state({"configurable": {"thread_id": call.thread_id}})
    return [(m.type, m.content) for m in state.values.get("messages", [])], state.next


async def test_a_graph_with_memory_gets_only_the_new_words_and_remembers_the_rest():
    llm = model("We open at nine.", "Yes, on Sundays too.")
    brain = LangGraphBrain(chat_graph(llm, InMemorySaver()))
    assert await reply(brain, [user("When do you open?")], "t1") == "We open at nine."
    second = await reply(brain, [user("When do you open?"), said("We open at nine."), user("Sundays?")], "t2")
    assert second == "Yes, on Sundays too."
    assert llm.seen[1] == [("human", "When do you open?"), ("ai", "We open at nine."), ("human", "Sundays?")]


async def test_a_graph_without_memory_gets_the_whole_conversation_each_turn():
    llm = model("We open at nine.", "Yes.")
    brain = LangGraphBrain(chat_graph(llm))
    await reply(brain, [user("When do you open?")], "t1")
    await reply(brain, [user("When do you open?"), said("We open at nine."), user("Sundays?")], "t2")
    assert llm.seen[1] == [("human", "When do you open?"), ("ai", "We open at nine."), ("human", "Sundays?")]
    assert brain._calls == {}  # nothing kept per call


async def test_tool_calls_and_results_are_not_spoken():
    @lc_tool
    async def order_status(order_id: str) -> str:
        """Where an order is."""
        return "shipped on Monday, arriving Thursday"

    llm = model(AIMessage(content="", tool_calls=[{"name": "order_status", "args": {"order_id": "1042"}, "id": "c1"}]),
                "It arrives Thursday.")
    brain = LangGraphBrain(react_graph(llm, [order_status], InMemorySaver()))
    assert await reply(brain, [user("Where is 1042?")], "t1") == "It arrives Thursday."
    assert ("tool", "shipped on Monday, arriving Thursday") in llm.seen[1]


async def test_a_reply_the_user_talked_over_is_remembered_as_far_as_it_was_heard():
    llm = model("Our return policy is simple. You have thirty days.", "Sure.")
    brain = LangGraphBrain(chat_graph(llm, InMemorySaver()))
    await reply(brain, [user("Returns?")], "t1")
    await reply(brain, [user("Returns?"), said("Our return policy is simple.", cut_off=True), user("And refunds?")], "t2")
    assert llm.seen[1] == [("human", "Returns?"), ("ai", "Our return policy is simple."), ("human", "And refunds?")]
    messages, pending = await thread_messages(brain)
    assert ("ai", "Our return policy is simple. You have thirty days.") not in messages and not pending


async def test_cutting_in_while_a_tool_runs_leaves_no_half_finished_call_behind():
    """A model API refuses a history with a tool call and no result: the next turn would fail."""
    started = asyncio.Event()

    @lc_tool
    async def order_status(order_id: str) -> str:
        """Where an order is."""
        started.set()
        await asyncio.sleep(30)
        return "shipped"

    llm = model(AIMessage(content="Let me check.", tool_calls=[{"name": "order_status", "args": {"order_id": "1"},
                                                                 "id": "c1"}]),
                "Hello again.")
    brain = LangGraphBrain(react_graph(llm, [order_status], InMemorySaver()))
    assert await reply(brain, [user("Where is order 1?")], "t1", stop_after=1) == "Let me check."
    _, pending = await thread_messages(brain)
    assert pending, "the graph was stopped mid-run"

    answer = await reply(brain, [user("Where is order 1?"), said("Let me check.", cut_off=True), user("Hello?")], "t2")
    assert answer == "Hello again."
    assert llm.seen[1] == [("human", "Where is order 1?"), ("ai", "Let me check."), ("human", "Hello?")]
    messages, pending = await thread_messages(brain)
    assert not pending and all(kind != "tool" for kind, _ in messages)


async def test_a_reply_nobody_heard_is_forgotten_and_the_words_carry_on():
    llm = model("We open at nine.", "It's at 12 Park Street.")
    brain = LangGraphBrain(chat_graph(llm, InMemorySaver()))
    await reply(brain, [user("When do you")], "t1")
    # The user cut in before any of it played: the engine folds their words into the next message
    await reply(brain, [user("When do you where are you?")], "t2")
    assert llm.seen[1] == [("human", "When do you where are you?")]


async def test_a_withdrawn_turn_is_undone_when_the_user_carries_on():
    llm = model("Hello!", "Which order?", "Let me look up order 1042.")
    brain = LangGraphBrain(chat_graph(llm, InMemorySaver()))
    await reply(brain, [user("Hi")], "t1")
    await reply(brain, [user("Hi"), said("Hello!"), user("My order is")], "t2")
    await reply(brain, [user("Hi"), said("Hello!"), user("My order is 1042")], "t3", replaces="t2")
    assert llm.seen[2] == [("human", "Hi"), ("ai", "Hello!"), ("human", "My order is 1042")]
    messages, _ = await thread_messages(brain)
    assert ("human", "My order is") not in messages and ("ai", "Which order?") not in messages


async def test_undoing_the_first_turn_of_a_call_starts_a_fresh_thread():
    llm = model("Hello!", "Order 1042, one moment.")
    brain = LangGraphBrain(chat_graph(llm, InMemorySaver()))
    await reply(brain, [user("My order")], "t1")
    await reply(brain, [user("My order is 1042")], "t2", replaces="t1")
    assert llm.seen[1] == [("human", "My order is 1042")]
    assert brain._calls["call-1"].thread_id == "call-1#1"


async def test_calls_are_kept_apart():
    llm = model("Hi Asha.", "Hi Ravi.", "You're Asha.")
    brain = LangGraphBrain(chat_graph(llm, InMemorySaver()))
    await reply(brain, [user("I'm Asha")], "t1", session="a")
    await reply(brain, [user("I'm Ravi")], "t1", session="b")
    await reply(brain, [user("I'm Asha"), said("Hi Asha."), user("Who am I?")], "t2", session="a")
    assert ("human", "I'm Ravi") not in llm.seen[2]


async def test_only_the_named_nodes_are_spoken():
    router = model("billing")
    answer = model("Your bill is ten dollars.")

    async def route(state):
        return {"messages": [await router.ainvoke(state["messages"])]}

    async def respond(state):
        return {"messages": [await answer.ainvoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("route", route)
    graph.add_node("respond", respond)
    graph.add_edge(START, "route")
    graph.add_edge("route", "respond")
    graph.add_edge("respond", END)
    compiled = graph.compile()
    assert await reply(LangGraphBrain(compiled), [user("My bill?")], "t1") == "billingYour bill is ten dollars."
    assert await reply(LangGraphBrain(compiled, nodes=["respond"]), [user("My bill?")], "t1") == \
        "Your bill is ten dollars."


async def test_a_failing_graph_fails_the_turn_and_the_next_turn_starts_clean():
    calls = {"n": 0}

    async def agent(state):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("the database is down")
        return {"messages": [AIMessage(content="Back again.")]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_edge(START, "agent")
    graph.add_edge("agent", END)
    brain = LangGraphBrain(graph.compile(checkpointer=InMemorySaver()))
    with pytest.raises(RuntimeError, match="database is down"):
        await reply(brain, [user("Hi")], "t1")
    assert await reply(brain, [user("Hi"), user("Hello?")][1:], "t2") == "Back again."


async def test_only_recent_calls_are_tracked(monkeypatch):
    monkeypatch.setattr(langgraph_brain, "MAX_TRACKED_CALLS", 2)
    brain = LangGraphBrain(chat_graph(model("a.", "b.", "c."), InMemorySaver()))
    for session in ("x", "y", "z"):
        await reply(brain, [user("hi")], "t1", session=session)
    assert list(brain._calls) == ["y", "z"]


async def test_brain_llm_takes_a_compiled_graph_as_it_is():
    llm = BrainLLM(chat_graph(model("Hello there."), InMemorySaver()))
    request = LLMRequest(messages=[Message(role="system", content=""), user("Hi")], cancel=CancelToken(),
                         session_id="call-1", turn_id="t1")
    text = "".join([chunk.text async for chunk in llm.generate(request) if chunk.text])
    assert text == "Hello there."
    assert llm.spec.model.startswith("LangGraph")


def test_options_are_checked():
    graph = chat_graph(model("x"))
    with pytest.raises(TypeError, match="compiled LangGraph graph"):
        LangGraphBrain(object())
    with pytest.raises(TypeError, match="list of node names"):
        LangGraphBrain(graph, nodes="agent")
    with pytest.raises(TypeError, match="RunnableConfig"):
        LangGraphBrain(graph, config="x")
