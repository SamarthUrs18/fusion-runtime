"""A LangGraph agent as the engine's brain.

    from fusion_runtime_core import BrainLLM, LangGraphBrain

    llm = BrainLLM(graph)                                   # a compiled graph is enough
    llm = BrainLLM(LangGraphBrain(graph, nodes=["agent"]))  # with options

The graph is run with `stream_mode="messages"` and the text of its AI messages is spoken as it
streams: tool calls, tool results and the user's own words aren't. `nodes` limits that to the
nodes named (a graph whose router or grader is also a model shouldn't speak its verdicts).
Anything tagged `nostream` isn't spoken either, as in LangGraph's own streaming.

Memory. A graph compiled with a checkpointer keeps the conversation itself: each call is one
thread (`thread_id` = the call's session id) and each turn sends only what the user just said.
A graph without one gets the whole conversation on every turn, as the engine keeps it.

A voice call can undo a turn in ways a chat can't, and a graph with memory has to follow, or the
agent acts on words nobody heard:

- the user talked over the reply: the graph remembers its whole answer, the user heard part;
- the user cut in while the graph was still working (a tool call half done);
- the user paused, the agent was asked, and they carried on: that turn is withdrawn.

In each case the turn's state is rebuilt from the checkpoint before it, holding what was really
said: the user's words and the part of the reply they heard. What the graph did during a turn
that's rebuilt (a tool it ran) is no longer in its memory, so a tool with side effects should be
safe to run again. LangGraph's own checkpointer decides how long threads are kept: InMemorySaver
keeps every call's thread until the process ends; a server should use a persistent one.
"""
import itertools
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence

from fusion_runtime_core.brain import BrainTurn
from fusion_runtime_core.contract import Message
from fusion_runtime_core.telemetry import telemetry

MAX_TRACKED_CALLS = 4096  # calls whose last turn is remembered, for undoing it; oldest dropped first


def is_langgraph(obj: Any) -> bool:
    """A compiled LangGraph graph (Pregel), recognised without importing langgraph."""
    return all(hasattr(obj, name) for name in ("astream", "aget_state", "aupdate_state", "checkpointer"))


@dataclass
class _Call:
    """What one call's thread looked like, to undo its last turn."""

    thread_id: str
    before_turn: Dict[str, Any] = field(default_factory=dict)  # turn id -> checkpoint config before it
    finished: bool = True  # the last turn's stream ran to its end
    last_turn: Optional[str] = None
    restarts: int = 0


class LangGraphBrain:
    """Runs a compiled LangGraph graph for each turn of each call. See the module docstring."""

    def __init__(self, graph: Any, *, nodes: Optional[Sequence[str]] = None, config: Optional[Dict[str, Any]] = None,
                 messages_key: str = "messages"):
        if not is_langgraph(graph):
            raise TypeError(f"LangGraphBrain needs a compiled LangGraph graph (graph.compile()), "
                            f"not {type(graph).__name__}")
        if nodes is not None and (isinstance(nodes, str) or not all(isinstance(n, str) for n in nodes)):
            raise TypeError("nodes is a list of node names, for example nodes=['agent']")
        if config is not None and not isinstance(config, dict):
            raise TypeError("config is the RunnableConfig dict each run gets, for example {'recursion_limit': 20}")
        self.graph = graph
        self.nodes = frozenset(nodes) if nodes is not None else None
        self.config = dict(config or {})
        self.messages_key = messages_key
        self.__qualname__ = f"LangGraph:{getattr(graph, 'name', None) or type(graph).__name__}"  # BrainLLM's label
        self._calls: "OrderedDict[str, _Call]" = OrderedDict()

    @property
    def keeps_memory(self) -> bool:
        return self.graph.checkpointer not in (None, False)

    async def __call__(self, messages: List[Message], turn: BrainTurn) -> AsyncIterator[str]:
        if not self.keeps_memory:
            run_input = {self.messages_key: _as_dicts(messages)}
            async for text in self._stream(run_input, self._config(None)):
                yield text
            return

        call = self._call(turn.session_id)
        run_config = await self._prepare(call, messages, turn)
        call.last_turn, call.finished = turn.turn_id, False
        async for text in self._stream({self.messages_key: _as_dicts(messages[-1:])}, run_config):
            yield text
        call.finished = True

    # ---- memory: one thread per call, repaired when a turn didn't go as the graph thinks ----

    def _call(self, session_id: Optional[str]) -> _Call:
        key = session_id or "default"
        call = self._calls.get(key)
        if call is None:
            call = self._calls[key] = _Call(thread_id=key)
            while len(self._calls) > MAX_TRACKED_CALLS:
                self._calls.popitem(last=False)
        self._calls.move_to_end(key)
        return call

    async def _prepare(self, call: _Call, messages: List[Message], turn: BrainTurn) -> Dict[str, Any]:
        """The config to run this turn with, after making the thread match what was really said."""
        thread = self._config(call.thread_id)
        if turn.replaces is not None and turn.replaces in call.before_turn:
            # The user carried on: the withdrawn turn goes, and this one starts where it started.
            base = call.before_turn[turn.replaces]
            self._emit("brain.turn_replaced", turn, replaces=turn.replaces)
            return self._remember(call, turn, await self._rebuild(call, base, []))

        state = await self.graph.aget_state(thread)
        reason = None
        if call.last_turn is not None:
            if state.next:
                reason = "stopped mid-run"  # cut in while the graph was working
            elif not call.finished:
                reason = "reply not finished"
            elif len(messages) < 3 or messages[-2].role != "assistant":
                reason = "reply not heard"  # nothing was said back: the user's words carried on
            elif messages[-2].cut_off:
                reason = "reply cut off"
        if reason is None:
            return self._remember(call, turn, state.config if _checkpoint_of(state.config) else thread)
        # Rebuild the last turn from the checkpoint before it, as it was said and heard.
        heard = messages[-3:-1] if len(messages) >= 3 and messages[-2].role == "assistant" and \
            messages[-3].role == "user" else []
        self._emit("brain.turn_rebuilt", turn, reason=reason, rebuilt_turn=call.last_turn,
                   heard_chars=len(heard[-1].content) if heard else 0)
        base = call.before_turn.get(call.last_turn)
        return self._remember(call, turn, await self._rebuild(call, base, heard, messages))

    async def _rebuild(self, call: _Call, base: Optional[Dict[str, Any]], said: List[Message],
                       messages: Optional[List[Message]] = None) -> Dict[str, Any]:
        """A checkpoint holding the thread as it was at `base`, plus `said`. Without a checkpoint
        to go back to (the call's first turn), the call moves to a new thread holding everything
        said before this turn."""
        if base is None or not _checkpoint_of(base):
            call.restarts += 1
            call.thread_id = f"{call.thread_id.split('#')[0]}#{call.restarts}"
            base = self._config(call.thread_id)
            said = [m for m in (messages or [])[:-1] if m.role in ("user", "assistant")] if messages else said
        if not said:
            return base
        update = {self.messages_key: _as_dicts(said)}
        try:
            return await self.graph.aupdate_state(base, update)
        except Exception:  # a graph where it's ambiguous which node wrote it: record it as input
            return await self.graph.aupdate_state(base, update, as_node="__start__")

    def _remember(self, call: _Call, turn: BrainTurn, config: Dict[str, Any]) -> Dict[str, Any]:
        call.before_turn[turn.turn_id] = config
        for old in itertools.islice(list(call.before_turn), max(0, len(call.before_turn) - 4)):
            del call.before_turn[old]  # only the last few turns can still be undone
        return config

    # ---- running the graph ----

    def _config(self, thread_id: Optional[str]) -> Dict[str, Any]:
        config = dict(self.config)
        if thread_id is not None:
            config["configurable"] = {**self.config.get("configurable", {}), "thread_id": thread_id}
        return config

    async def _stream(self, run_input: Dict[str, Any], config: Dict[str, Any]) -> AsyncIterator[str]:
        stream = self.graph.astream(run_input, config, stream_mode="messages", subgraphs=True)
        try:
            async for item in stream:
                chunk, metadata = _message_event(item)
                text = self._spoken(chunk, metadata)
                if text:
                    yield text
        finally:
            await stream.aclose()  # the user cut in: the run stops here too

    def _spoken(self, chunk: Any, metadata: Dict[str, Any]) -> str:
        if getattr(chunk, "type", None) not in ("ai", "AIMessageChunk"):
            return ""  # the user's words, tool results, system notes
        tags = metadata.get("tags") or ()
        if "nostream" in tags or "langsmith:nostream" in tags:
            return ""
        if self.nodes is not None and metadata.get("langgraph_node") not in self.nodes:
            return ""
        return _text_of(getattr(chunk, "content", ""))

    def _emit(self, name: str, turn: BrainTurn, **fields: Any) -> None:
        telemetry.emit(name, level="info", stage="llm", session_id=turn.session_id, turn_id=turn.turn_id, **fields)


def _message_event(item: Any) -> tuple:
    """(message chunk, metadata) from a "messages" stream item, with or without subgraph namespaces."""
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], tuple) and isinstance(item[1], tuple):
        item = item[1]  # (namespace, (chunk, metadata)) when subgraphs=True
    chunk, metadata = item
    return chunk, metadata if isinstance(metadata, dict) else {}


def _text_of(content: Any) -> str:
    """Message content as text: a string, or content blocks (some providers), keeping text blocks only."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(block if isinstance(block, str) else str(block.get("text", ""))
                       for block in content
                       if isinstance(block, str) or (isinstance(block, dict) and block.get("type") == "text"))
    return ""


def _as_dicts(messages: Sequence[Message]) -> List[Dict[str, str]]:
    """The engine's messages as LangChain accepts them. An empty system message (the agent has no
    prompt of its own here) is left out."""
    return [{"role": m.role, "content": m.content} for m in messages
            if m.role in ("system", "user", "assistant") and (m.content or m.role != "system")]


def _checkpoint_of(config: Optional[Dict[str, Any]]) -> Optional[str]:
    return ((config or {}).get("configurable") or {}).get("checkpoint_id")
