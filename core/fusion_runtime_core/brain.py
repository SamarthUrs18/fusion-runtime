"""Bring your own brain: any agent as the engine's LLM.

The engine needs something that turns the conversation so far into a reply, streamed. That can
be a model (an LLM runtime), or an agent you already have, with its own memory, tools and model:

    from fusion_runtime_core import BrainLLM, VoiceEngine

    async def my_agent(messages):
        # messages: the system prompt, then the conversation (fusion_runtime_core.contract.Message);
        # the last one is what the user just said.
        async for piece in agent.stream(messages[-1].content):
            yield piece

    engine = VoiceEngine(stt=..., llm=BrainLLM(my_agent), tts=...)

A compiled LangGraph graph works as it is, `BrainLLM(graph)`, with its own memory and tools (see
fusion_runtime_core.langgraph_brain). For anything else, a few lines of function do it.

The function may be an async generator (best: speech starts with the first sentence), or return
a string, or an iterator of strings, directly or from a coroutine. Streamed text is spoken a
sentence at a time as it arrives. A plain `def` (not `async def`) and a plain iterator are run
on worker threads, so a slow one never holds up the engine; up to `max_concurrency` of them at
once. A thread can't be stopped from outside, though: when the user cuts in, a plain call (or the
piece a plain iterator is making) runs to its end, and only then is the iterator closed. Write
the brain as `async def` for it to stop in the middle of a wait.

An agent that keeps its own state can also take a second argument, `turn` (a BrainTurn):

    async def my_agent(messages, turn):
        ...

`turn.session_id` says which conversation this is: one engine runs any number at once, and each
gets its own. `turn.turn_id` names this turn within it. `turn.replaces` is set when the user
paused, the agent was asked, and they carried on talking: that earlier turn is withdrawn, and
`messages[-1]` now holds both parts of what they said. Anything the agent did or remembered for
the `replaces` turn should be undone or ignored, or it acts twice. `turn.call` is the conversation
itself: `turn.call.caller` is who is calling, and `turn.call.end()` hangs up once this reply has been
heard (see fusion_runtime_core.call). Code deeper in the agent, a LangGraph tool for example, gets it
from `current_call()`.

When the user interrupts, the engine stops asking for text and the generator is closed at once,
even in the middle of a long wait, so an agent written as `async for ... yield` stops there too
(put cleanup in `finally`). What the agent does with its own tools is its business: the engine
only hears the words.
"""
import asyncio
import contextvars
import inspect
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Optional

from fusion_runtime_core.call import Call, _running_for
from fusion_runtime_core.contract import (
    Capabilities,
    InvalidRequest,
    LLMChunk,
    LLMRequest,
    LLMRuntime,
    ModelSpec,
)

Brain = Callable[..., Any]

_END = object()


@dataclass(frozen=True)
class BrainTurn:
    """What the engine knows about the call it is making, for a brain with its own state."""

    session_id: Optional[str]  # the conversation: one run_pipeline call
    turn_id: Optional[str]  # this turn, unique within the conversation
    replaces: Optional[str] = None  # a withdrawn turn whose words are now part of this one
    call: Optional[Call] = None  # who is calling, and call.end()


class BrainLLM(LLMRuntime):
    """Wraps an agent function so the engine can use it where an LLM runtime goes."""

    def __init__(self, brain: Brain, *, name: Optional[str] = None, max_concurrency: int = 64):
        from fusion_runtime_core.langgraph_brain import LangGraphBrain, is_langgraph

        if is_langgraph(brain):  # a compiled LangGraph graph: run it (LangGraphBrain(graph, ...) for options)
            brain = LangGraphBrain(brain)
        if not callable(brain):
            raise TypeError("BrainLLM needs a function (async def brain(messages) -> text or async iterator of "
                            f"text) or a compiled LangGraph graph, not {type(brain).__name__}")
        label = name or getattr(brain, "__qualname__", None) or type(brain).__name__
        super().__init__(ModelSpec(stage="llm", runtime="brain", model=label))
        self.brain = brain
        self._max_concurrency = max_concurrency
        self._turn_argument = _turn_argument(brain)
        self._runs_on_loop = _is_async(brain)
        self._pool: Optional[ThreadPoolExecutor] = None  # for a plain `def` brain, made when needed

    @property
    def capabilities(self) -> Capabilities:
        # decodes_on_demand=False: an agent usually streams from somewhere else and runs ahead
        # of the caller, so waiting for its next piece isn't the engine's compute time.
        return Capabilities(streaming_output=True, max_concurrency=self._max_concurrency,
                            tools=False, decodes_on_demand=False)

    async def load(self) -> None:
        pass

    async def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    def _threads(self) -> ThreadPoolExecutor:
        if self._pool is None:
            # As many as there can be replies at once (threads start only as they're needed).
            self._pool = ThreadPoolExecutor(max_workers=self._max_concurrency, thread_name_prefix="fusion-brain")
        return self._pool

    async def generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        if request.tools:
            raise InvalidRequest("a BrainLLM brings its own tools: pass none to the engine")
        request.cancel.raise_if_cancelled()
        # An empty system prompt (an agent with no instructions of its own here) isn't passed on
        args: list = [[m for m in request.messages if m.role != "system" or m.content]]
        kwargs: dict = {}
        if self._turn_argument:
            turn = BrainTurn(request.session_id, request.turn_id, request.replaces_turn, request.call)
            if self._turn_argument == "positional":
                args.append(turn)
            else:
                kwargs["turn"] = turn
        with _running_for(request.call):  # current_call(), for everything the agent runs
            if self._runs_on_loop:
                result = self.brain(*args, **kwargs)
            else:  # a plain function may block (a model call, a lookup): never on the event loop
                result = await _in_thread(self._threads(), lambda: self.brain(*args, **kwargs))
            pieces = _as_async_pieces(result, self._threads)
            try:
                async for piece in pieces:
                    request.cancel.raise_if_cancelled()
                    if piece:
                        yield LLMChunk(text=str(piece))
            finally:
                await pieces.aclose()  # the user cut in, or the reply is done: stop the agent too
        yield LLMChunk(finish_reason="stop")


def _in_thread(pool: ThreadPoolExecutor, fn: Callable[..., Any], *args: Any) -> asyncio.Future:
    """Run fn on a worker thread, with this task's context (current_call() works there too)."""
    return asyncio.get_running_loop().run_in_executor(pool, contextvars.copy_context().run, fn, *args)


def _turn_argument(brain: Brain) -> Optional[str]:
    """How this brain takes the turn: to a parameter named `turn` (passed as `turn=`), or as a
    second positional parameter with no default. Anything else (`brain(messages, history=None)`,
    `agent.respond(messages, stream=True)`) is left alone."""
    try:
        params = list(inspect.signature(brain).parameters.values())
    except (TypeError, ValueError):
        return None
    named = next((p for p in params if p.name == "turn"), None)
    if named is not None:
        return "positional" if named.kind == named.POSITIONAL_ONLY else "keyword"
    positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if len(positional) >= 2 and positional[1].default is inspect.Parameter.empty:
        return "positional"
    return None


def _is_async(brain: Brain) -> bool:
    candidates = [brain]
    if not inspect.isroutine(brain):  # an object with an async __call__ counts too
        candidates.append(type(brain).__call__)
    return any(inspect.iscoroutinefunction(f) or inspect.isasyncgenfunction(f) for f in candidates)


async def _as_async_pieces(result, threads: Callable[[], ThreadPoolExecutor]) -> AsyncIterator[str]:
    """Whatever the brain returned, as an async stream of text pieces."""
    if inspect.isawaitable(result) and not hasattr(result, "__aiter__"):
        result = await result
    if result is None:
        return
    if isinstance(result, str):
        yield result
        return
    if hasattr(result, "__aiter__"):
        try:
            async for piece in result:
                yield piece
        finally:
            aclose = getattr(result, "aclose", None)
            if aclose is not None:
                await aclose()
        return
    if hasattr(result, "__iter__"):
        async for piece in _from_thread(iter(result), threads()):
            yield piece
        return
    raise TypeError(f"a brain returns text, or an (async) iterator of text, not {type(result).__name__}")


async def _from_thread(pieces, pool: ThreadPoolExecutor) -> AsyncIterator[str]:
    """A plain iterator's pieces, each one made on a worker thread. When the engine stops asking
    (the user cut in), a generator is closed there too, once the piece it's making is done."""
    step: Optional[asyncio.Future] = None
    try:
        while True:
            step = _in_thread(pool, next, pieces, _END)
            piece = await asyncio.shield(step)
            step = None
            if piece is _END:
                return
            yield piece
    finally:
        close = getattr(pieces, "close", None)
        if close is not None:
            if step is not None and not step.done():
                # Still making a piece: a generator can't be closed mid-step, so close it after.
                step.add_done_callback(lambda _: _close_on(pool, close))
            else:
                _close_on(pool, close)


def _close_on(pool: ThreadPoolExecutor, close: Callable[[], Any]) -> None:
    try:
        pool.submit(_quietly, close)
    except RuntimeError:  # the engine has shut down: close it here instead
        _quietly(close)


def _quietly(close: Callable[[], Any]) -> None:
    try:
        close()
    except Exception:
        pass
