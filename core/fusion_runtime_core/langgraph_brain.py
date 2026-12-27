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
A graph without one gets the whole conversation on every turn, as the engine keeps it. Either way
the graph is told, in a system message at the start, the instructions the voice was given and the
greeting the caller has already heard.

Questions. A graph that stops to ask (`interrupt("Cancel order 104, are you sure?")`, which needs a
checkpointer) has its question spoken, and the caller's next words, as text, are what `interrupt()`
returns. The question is text, or a dict with it under "question", "message", "prompt", "text" or
"description". If the caller's answer is withdrawn (they paused, then carried on), LangGraph can't
take a second answer to the same question, so the exchange is given to the graph as messages instead
and it decides again.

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
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple

from fusion_runtime_core.brain import BrainTurn
from fusion_runtime_core.contract import Message
from fusion_runtime_core.telemetry import telemetry

MAX_TRACKED_CALLS = 4096  # calls whose last turn is remembered, for undoing it; oldest dropped first


def is_langgraph(obj: Any) -> bool:
    """A compiled LangGraph graph (Pregel), recognised without importing langgraph."""
    return all(hasattr(obj, name) for name in ("astream", "aget_state", "aupdate_state", "checkpointer"))


@dataclass
class _Before:
    """Where a turn started, to go back to if it's undone."""

    config: Dict[str, Any]  # the checkpoint
    said: List[Message] = field(default_factory=list)  # and what was said since it (a question being answered)


@dataclass
class _Call:
    """What one call's thread looked like, to undo its last turn."""

    thread_id: str
    before_turn: Dict[str, _Before] = field(default_factory=dict)  # by turn id
    last_turn: Optional[str] = None
    finished: bool = True  # the last turn's stream ran to its end
    spoke: bool = False  # and it had something to say
    question: Optional[str] = None  # the id of the interrupt() it ended on, waiting for an answer
    last_reply: Optional[Message] = None  # the newest reply in the conversation when it was asked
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
        run_input, run_config = await self._prepare(call, messages, turn)
        call.last_turn, call.finished, call.spoke, call.question = turn.turn_id, False, False, None
        call.last_reply = _last_reply(messages)
        async for text in self._stream(run_input, run_config, call):
            call.spoke = True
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

    async def _prepare(self, call: _Call, messages: List[Message], turn: BrainTurn) -> Tuple[Any, Dict[str, Any]]:
        """What to run this turn with (input, config), after making the thread match what was really said."""
        withdrawn = call.before_turn.get(turn.replaces) if turn.replaces is not None else None
        if withdrawn is not None:
            # The user carried on: the withdrawn turn goes, and this one starts where it started.
            self._emit("brain.turn_replaced", turn, replaces=turn.replaces)
            return self._start(call, turn, messages, await self._rebuild(call, withdrawn, [], messages))

        state = await self.graph.aget_state(self._config(call.thread_id))
        before = call.before_turn.get(call.last_turn)
        # The last turn's words and the part of its reply they heard. A turn that failed, or that
        # nobody heard, left none: the newest reply is then still the one from the turn before it.
        heard = _last_exchange(messages) if _last_reply(messages) is not call.last_reply else []
        reason = None
        if before is not None:
            if call.question is not None and heard:
                self._emit("brain.question_answered", turn, asked_in=call.last_turn)
                self._remember(call, turn, _Before(before.config, [*before.said, *heard]))
                from langgraph.types import Command

                return Command(resume={call.question: messages[-1].content}), self._merged(state.config)
            if state.next:
                reason = "stopped mid-run"  # cut in while the graph was working
            elif not call.finished:
                reason = "reply not finished"
            elif call.spoke and not heard:
                reason = "reply not heard"  # nothing was said back: the user's words carried on
            elif heard and heard[-1].cut_off:
                reason = "reply cut off"
        if reason is None:
            return self._start(call, turn, messages, state.config if _checkpoint_of(state.config)
                               else self._config(call.thread_id))
        # Rebuild the last turn from the checkpoint before it, as it was said and heard.
        self._emit("brain.turn_rebuilt", turn, reason=reason, rebuilt_turn=call.last_turn,
                   heard_chars=len(heard[-1].content) if heard else 0)
        return self._start(call, turn, messages, await self._rebuild(call, before, heard, messages))

    def _start(self, call: _Call, turn: BrainTurn, messages: List[Message],
               config: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        """Run the user's new words from `config`. On an empty thread the system message goes first, and
        what was said before it: the caller came back from a transfer that nobody answered."""
        self._remember(call, turn, _Before(config))
        new = messages[-1:]
        if not _checkpoint_of(config):
            said = [m for m in messages[:-1] if m.role in ("user", "assistant") and m.content]
            new = [*_system(messages), *said, *new]
        return {self.messages_key: _as_dicts(new)}, self._merged(config)

    async def _rebuild(self, call: _Call, before: _Before, heard: List[Message],
                       messages: List[Message]) -> Dict[str, Any]:
        """A checkpoint holding the thread as it was before a turn, plus what was `heard` of it. Without
        a checkpoint to go back to (the call's first turn), the call moves to a new thread holding
        everything said before this turn."""
        base, said = before.config, [*before.said, *heard]
        if not _checkpoint_of(base):
            call.restarts += 1
            call.thread_id = f"{call.thread_id.split('#')[0]}#{call.restarts}"
            base = self._config(call.thread_id)
            said = [m for m in messages[:-1] if m.role in ("user", "assistant")]
            if said:
                said = [*_system(messages), *said]
        if not said:
            return base
        update = {self.messages_key: _as_dicts(said)}
        try:
            return await self.graph.aupdate_state(self._merged(base), update)
        except Exception:  # a graph where it's ambiguous which node wrote it: record it as input
            return await self.graph.aupdate_state(self._merged(base), update, as_node="__start__")

    def _remember(self, call: _Call, turn: BrainTurn, before: _Before) -> None:
        call.before_turn[turn.turn_id] = before
        for old in itertools.islice(list(call.before_turn), max(0, len(call.before_turn) - 4)):
            del call.before_turn[old]  # only the last few turns can still be undone

    # ---- running the graph ----

    def _config(self, thread_id: Optional[str]) -> Dict[str, Any]:
        return self._merged({"configurable": {"thread_id": thread_id}} if thread_id is not None else {})

    def _merged(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """The developer's config with this thread (and checkpoint) in it. A checkpoint's own config
        holds nothing else, so without this their settings were gone after the first turn."""
        merged = {**self.config, **{k: v for k, v in config.items() if k != "configurable"}}
        configurable = {**(self.config.get("configurable") or {}), **(config.get("configurable") or {})}
        if configurable:
            merged["configurable"] = configurable
        return merged

    async def _stream(self, run_input: Any, config: Dict[str, Any], call: Optional[_Call] = None) -> AsyncIterator[str]:
        stream = self.graph.astream(run_input, config, stream_mode=["messages", "updates"], subgraphs=True)
        question = None
        spoke = False
        try:
            async for namespace, mode, data in stream:
                if mode == "updates":
                    # A graph inside this one reports its question too: this graph's own is the one to answer
                    if not namespace and isinstance(data, dict) and data.get("__interrupt__") and question is None:
                        question = data["__interrupt__"][0]  # one at a time: the next is asked after this answer
                    continue
                text = self._spoken(*data)
                if text:
                    spoke = True
                    yield text
        finally:
            await stream.aclose()  # the user cut in: the run stops here too
        if question is not None:
            if call is None:
                raise RuntimeError("the graph called interrupt(), which needs memory to wait for the answer: "
                                   "compile it with a checkpointer, graph.compile(checkpointer=...)")
            text = _question_text(question.value)
            call.question = question.id
            yield f" {text}" if spoke else text

    def _spoken(self, chunk: Any, metadata: Any) -> str:
        metadata = metadata if isinstance(metadata, dict) else {}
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


def _last_reply(messages: Sequence[Message]) -> Optional[Message]:
    """The assistant message just before the user's new words, if there is one."""
    return messages[-2] if len(messages) >= 2 and messages[-2].role == "assistant" else None


def _last_exchange(messages: Sequence[Message]) -> List[Message]:
    """That reply and what the user said to get it."""
    if len(messages) >= 3 and messages[-2].role == "assistant" and messages[-3].role == "user":
        return list(messages[-3:-1])
    return []


def _system(messages: Sequence[Message]) -> List[Message]:
    return [m for m in messages[:1] if m.role == "system"]


def _question_text(value: Any) -> str:
    """What to say for interrupt(value)."""
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    if isinstance(value, dict):
        value = next((value[key] for key in ("question", "message", "prompt", "text", "description")
                      if isinstance(value.get(key), str)), value)
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise RuntimeError(f"the graph called interrupt() with a {type(value).__name__} that has no question to say: "
                       'use interrupt("Cancel order 104, are you sure?") or interrupt({"question": "..."})')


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
