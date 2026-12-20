"""One conversation, as your code sees it: who is calling, and how to end the call.

A tool asks for it with a parameter typed `Call`, which the model never sees:

    from fusion_runtime_core import Call, tool     # or: from fusion_runtime import Call, tool

    @tool
    async def my_orders(call: Call) -> list:
        \"\"\"Look up the caller's recent orders.\"\"\"
        return await shop.orders(phone=call.caller)

A brain gets it as `turn.call` (see fusion_runtime_core.brain), and anything that runs inside a
brain, such as a LangGraph tool, can ask for `current_call()`.

`call.end()` ends the conversation once the agent has finished what it's saying and it has been
heard. If the person talks over that, they have more to say: the call goes on. For an agent made
of a prompt and a model, `tools=[hang_up]` lets the model do it.

An app says who is calling with `voice.run(mic, call=Call(info={"user_id": 42}))`, and can end the
conversation from its own code with the same object.
"""
import asyncio
import contextlib
import time
from contextvars import ContextVar
from typing import Any, Dict, Iterator, Mapping, Optional


class Call:
    """One conversation. Make one to tell the agent about it; otherwise the engine makes it.

    caller       the number calling, as the phone provider writes it. None when there isn't one
                 (a browser, an app) or it's withheld. A caller's number can be faked: good for
                 finding an order, not for proving who someone is
    called       the number they called
    via          "twilio", "exotel", "plivo", "websocket" (a browser, frun talk) or "app"
    provider_id  the phone provider's own id for the call (Twilio's CallSid)
    info         anything of yours: a user id, a plan. Tools and brains can read and change it, and
                 it lasts as long as the call
    id           the conversation's id, set when it starts: `session_id` in the logs
    """

    def __init__(self, caller: Optional[str] = None, called: Optional[str] = None, *, via: str = "app",
                 provider_id: Optional[str] = None, info: Optional[Mapping[str, Any]] = None) -> None:
        self.caller, self.called = caller or None, called or None
        self.via, self.provider_id = via, provider_id or None
        self.info: Dict[str, Any] = dict(info or {})
        self.id: Optional[str] = None
        self._asked_at: Optional[float] = None  # time.monotonic() end() was called
        self._ended = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._wake: Optional[asyncio.Event] = None

    def end(self) -> None:
        """End the call after what the agent is saying now (at once if it isn't saying anything).

        Safe to call from any thread, and more than once. Talking over the agent's last words takes
        it back, as the person isn't done.
        """
        if self._ended:
            return
        if self._asked_at is None:
            self._asked_at = time.monotonic()
        if self._loop is not None and self._wake is not None:
            with contextlib.suppress(RuntimeError):  # the app has stopped its event loop: nothing to end
                self._loop.call_soon_threadsafe(self._wake.set)

    @property
    def ending(self) -> bool:
        """end() was called, and the agent's last words are still being said."""
        return self._asked_at is not None and not self._ended

    @property
    def ended(self) -> bool:
        """The call is over because end() was called (not because the person left)."""
        return self._ended

    def __repr__(self) -> str:  # no numbers or info: this can end up in a log
        state = "ended" if self._ended else "ending" if self.ending else "open"
        return f"Call(id={self.id!r}, via={self.via!r}, caller={'set' if self.caller else None}, {state})"

    # ---- the engine's side

    def _start(self, session_id: Optional[str]) -> None:
        if self.id is not None:
            raise ValueError("this Call has already been used: each conversation needs its own")
        self.id = session_id or ""
        self._loop, self._wake = asyncio.get_running_loop(), asyncio.Event()
        if self.ending:  # ended before it began
            self._wake.set()

    def _go_on(self) -> None:
        self._asked_at = None
        if self._wake is not None:
            self._wake.clear()


_current: ContextVar[Optional[Call]] = ContextVar("fusion_runtime_call", default=None)


def current_call() -> Optional[Call]:
    """The call this code is running for, inside a tool or a brain (and what they call, threads
    started with the context included, as LangChain's are). None anywhere else."""
    return _current.get()


@contextlib.contextmanager
def _running_for(call: Optional[Call]) -> Iterator[None]:
    token = _current.set(call)
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):  # a generator closed from another task's context
            _current.reset(token)
