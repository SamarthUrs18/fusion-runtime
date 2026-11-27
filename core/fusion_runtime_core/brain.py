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

The function may be an async generator (best: speech starts with the first sentence), or return
a string, or an iterator of strings, directly or from a coroutine. Streamed text is spoken a
sentence at a time as it arrives.

When the user interrupts, the engine stops asking for text and the generator is closed, so an
agent written as `async for ... yield` stops there too (put cleanup in `finally`). What the agent
does with its own tools is its business: the engine only hears the words.
"""
import asyncio
import inspect
from typing import Any, AsyncIterator, Callable, List, Optional

from fusion_runtime_core.contract import (
    Capabilities,
    InvalidRequest,
    LLMChunk,
    LLMRequest,
    LLMRuntime,
    Message,
    ModelSpec,
)

Brain = Callable[[List[Message]], Any]


class BrainLLM(LLMRuntime):
    """Wraps an agent function so the engine can use it where an LLM runtime goes."""

    def __init__(self, brain: Brain, *, name: Optional[str] = None, max_concurrency: int = 64):
        if not callable(brain):
            raise TypeError("BrainLLM needs a function: async def brain(messages) -> text or async iterator of text")
        label = name or getattr(brain, "__qualname__", None) or type(brain).__name__
        super().__init__(ModelSpec(stage="llm", runtime="brain", model=label))
        self.brain = brain
        self._max_concurrency = max_concurrency

    @property
    def capabilities(self) -> Capabilities:
        # decodes_on_demand=False: an agent usually streams from somewhere else and runs ahead
        # of the caller, so waiting for its next piece isn't the engine's compute time.
        return Capabilities(streaming_output=True, max_concurrency=self._max_concurrency,
                            tools=False, decodes_on_demand=False)

    async def load(self) -> None:
        pass

    async def generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        if request.tools:
            raise InvalidRequest("a BrainLLM brings its own tools: pass none to the engine")
        request.cancel.raise_if_cancelled()
        pieces = _as_async_pieces(self.brain(list(request.messages)))
        try:
            async for piece in pieces:
                request.cancel.raise_if_cancelled()
                if piece:
                    yield LLMChunk(text=str(piece))
        finally:
            aclose = getattr(pieces, "aclose", None)
            if aclose is not None:
                await aclose()  # the user cut in, or the reply is done: stop the agent's generator too
        yield LLMChunk(finish_reason="stop")


async def _as_async_pieces(result) -> AsyncIterator[str]:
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
        for piece in result:
            yield piece
            await asyncio.sleep(0)  # a long synchronous iterator mustn't hold the event loop
        return
    raise TypeError(f"a brain returns text, or an (async) iterator of text, not {type(result).__name__}")
