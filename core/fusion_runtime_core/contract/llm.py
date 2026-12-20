"""LLM runtime contract."""
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, Optional, Sequence, Tuple

from fusion_runtime_core.call import Call
from fusion_runtime_core.contract.common import ModelRuntime, Request


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any]  # JSON Schema object


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, as produced by the model


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str
    name: Optional[str] = None
    tool_call_id: Optional[str] = None  # for role="tool": which call this answers
    tool_calls: Tuple[ToolCall, ...] = ()  # for role="assistant": the calls it asked for
    # For role="assistant": the user talked over this reply, and `content` is only the part they
    # heard. Never sent to a model (it gets the heard words alone, with no marker a small model
    # could copy); it's for agents that keep their own history (BrainLLM) and for logs.
    cut_off: bool = False


@dataclass(kw_only=True)
class LLMRequest(Request):
    messages: Sequence[Message]
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    stop: Tuple[str, ...] = ()
    tools: Tuple[ToolSpec, ...] = ()
    # Which turn of the conversation (session_id) this reply is for, unique within it. A
    # runtime keeps no conversation state, but an agent behind one may (see BrainLLM).
    turn_id: Optional[str] = None
    # The user paused, a reply to `replaces_turn` was started, and they carried on: that turn is
    # withdrawn and this request's last message holds both parts of what they said.
    replaces_turn: Optional[str] = None
    # The conversation itself: who is calling, and end(). For an agent behind the runtime; a model
    # is never sent any of it.
    call: Optional[Call] = None


@dataclass
class LLMChunk:
    text: str = ""
    tool_calls: Tuple[ToolCall, ...] = ()  # complete calls, on the last chunk (finish_reason="tool_calls")
    finish_reason: Optional[str] = None  # set on the last chunk: "stop" | "length" | "tool_calls" | "cancelled"
    usage: Dict[str, int] = field(default_factory=dict)  # e.g. prompt_tokens, completion_tokens (last chunk)


class LLMRuntime(ModelRuntime):
    stage = "llm"

    @abstractmethod
    def generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        """Stream the reply as an async iterator.

        Pull-driven: decode the next token only when the caller asks for the
        next chunk. Decoding ahead while the caller is busy (for example while
        TTS synthesizes a sentence) competes for the same CPU/GPU and measurably
        slows time to first audio. The last chunk has `finish_reason` set.
        On cancellation, raise Cancelled promptly.

        With `request.tools`, a runtime whose capabilities say `tools=True`
        may end the reply by asking for tools: the last chunk then carries
        the complete calls in `tool_calls` and `finish_reason="tool_calls"`.
        Text before that (for example "Let me check.") streams as usual.
        Runtimes without tool support raise InvalidRequest when given tools.
        """
