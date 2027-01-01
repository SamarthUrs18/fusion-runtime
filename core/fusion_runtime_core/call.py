"""One conversation, as your code sees it: who is calling, and how to end the call or pass it on.

A tool asks for it with a parameter typed `Call`, which the model never sees:

    from fusion_runtime_core import Call, tool     # or: from fusion_runtime import Call, tool

    @tool
    async def my_orders(call: Call) -> list:
        \"\"\"Look up the caller's recent orders.\"\"\"
        return await shop.orders(phone=call.caller)

A brain gets it as `turn.call` (see fusion_runtime_core.brain), and anything that runs inside a
brain, such as a LangGraph tool, can ask for `current_call()`.

`call.end()` ends the conversation once the agent has finished what it's saying and it has been
heard. If the person talks over that, or starts to speak as it ends, they have more to say: the call goes on. For an agent made
of a prompt and a model, `tools=[hang_up]` lets the model do it.

`call.transfer("+15550100200")` ends it the same way and then puts the caller through to a person,
where the line can do that (`call.can_transfer`: Twilio calls can). If nobody answers, the caller
comes back to the agent, which still knows what was said. `tools=[transfer_to("+15550100200")]`
lets the model do it.

An app says who is calling with `voice.run(mic, call=Call(info={"user_id": 42}))`, and can end the
conversation from its own code with the same object.
"""
import asyncio
import contextlib
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Mapping, Optional

RING_S = 25  # how long a person's phone rings before the caller comes back to the agent
NOBODY_ANSWERED = "I'm sorry, nobody could take your call just now. Can I take a message?"
KEEPS_FAILING = "I'm sorry, something isn't working right now. Please try again later."  # with if_reply_fails, before the call ends


def failure_words(if_reply_fails: Optional[str], if_replies_keep_failing: Optional[str]) -> tuple:
    """What an agent says when a reply fails, and when they keep failing: checked, with the default filled in."""
    given = {"if_reply_fails": if_reply_fails, "if_replies_keep_failing": if_replies_keep_failing}
    for name, words in given.items():
        if words is not None and (not isinstance(words, str) or not words.strip()):
            raise ValueError(f"{name} must be the words to say, or None")
        if words is not None and re.search(r"{{\s*\w+\s*}}", words):
            raise ValueError(f"{name} is made once, before any call, so it can't use {{{{variables}}}}")
    if if_reply_fails is None:
        if if_replies_keep_failing is not None:
            raise ValueError("if_replies_keep_failing goes with if_reply_fails: set that one too")
        return None, None
    return if_reply_fails.strip(), (if_replies_keep_failing or KEEPS_FAILING).strip()


class CantTransfer(RuntimeError):
    """This line can't put the caller through to someone else (a browser, an app, Exotel, Plivo)."""


@dataclass(frozen=True)
class Transfer:
    """Where a call goes when the agent's part of it is over."""

    to: str  # +15550100200, or sip:name@host
    ring_s: int = RING_S
    if_no_answer: str = NOBODY_ANSWERED  # what the agent says when the caller comes back


def transfer_target(to: str) -> str:
    """A phone number in international form, or a SIP address, as phone providers take it."""
    if isinstance(to, str):
        if re.fullmatch(r"sips?:[^\s@<>]+@[^\s@<>]+", to.strip()):
            return to.strip()
        number = re.sub(r"[\s().-]", "", to)
        if re.fullmatch(r"\+[1-9]\d{6,14}", number):
            return number
    raise ValueError("a call is transferred to a number with its country code, such as '+15550100200', "
                     "or to a SIP address, such as 'sip:desk@example.com'")


class Call:
    """One conversation. Make one to tell the agent about it; otherwise the engine makes it.

    caller       the number calling, as the phone provider writes it. None when there isn't one
                 (a browser, an app) or it's withheld. A caller's number can be faked: good for
                 finding an order, not for proving who someone is
    called       the number they called
    via          "twilio", "exotel", "plivo", "websocket" (a browser, frun talk) or "app"
    provider_id  the phone provider's own id for the call (Twilio's CallSid)
    info         anything of yours: a user id, a plan. Tools and brains can read and change it, and
                 it lasts as long as the call. {{name}} in a greeting or prompt is info["name"]
    can_transfer whether this line can put the caller through to someone else
    id           the conversation's id, set when it starts: `session_id` in the logs
    """

    def __init__(self, caller: Optional[str] = None, called: Optional[str] = None, *, via: str = "app",
                 provider_id: Optional[str] = None, info: Optional[Mapping[str, Any]] = None,
                 can_transfer: bool = False) -> None:
        self.caller, self.called = caller or None, called or None
        self.via, self.provider_id = via, provider_id or None
        self.info: Dict[str, Any] = dict(info or {})
        self.can_transfer = can_transfer
        self.id: Optional[str] = None
        self._transfer: Optional[Transfer] = None
        self._conversation: Any = None  # what was said, kept by the engine
        self._earlier: Any = None  # and what was said before a transfer nobody answered
        self._told_nobody_answers = False  # after one: the model has been told not to ring again unless asked to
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

    def transfer(self, to: str, *, ring_s: int = RING_S, if_no_answer: str = NOBODY_ANSWERED) -> None:
        """Put the caller through to `to`, after what the agent is saying now.

        to            a number with its country code ("+15550100200"), or a SIP address. Never take it
                      from the caller or from the model: they could ring any number on your bill
        ring_s        how long to let it ring
        if_no_answer  what the agent says when nobody picks up and the caller comes back

        Raises CantTransfer if this line can't (see `can_transfer`), ValueError for a bad number. As
        with end(), talking over the agent's last words takes it back.
        """
        target = transfer_target(to)
        if not 5 <= ring_s <= 600:
            raise ValueError(f"ring_s is 5 to 600 seconds, not {ring_s!r}")
        if not self.can_transfer:
            raise CantTransfer(f"a call over {self.via!r} can't be transferred: only Twilio calls can, so far")
        if self._ended:
            return
        self._transfer = Transfer(target, int(ring_s), if_no_answer)
        self.end()

    @property
    def transferring_to(self) -> Optional[Transfer]:
        """Where the call is going, once transfer() was called."""
        return self._transfer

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

    def _back_to_the_agent(self) -> "Call":
        """The same caller again, after a transfer nobody answered: a new conversation that remembers this one."""
        again = Call(self.caller, self.called, via=self.via, provider_id=self.provider_id, info=self.info,
                     can_transfer=self.can_transfer)
        again._earlier = self._conversation
        return again

    def _start(self, session_id: Optional[str]) -> None:
        if self.id is not None:
            raise ValueError("this Call has already been used: each conversation needs its own")
        self.id = session_id or ""
        self._loop, self._wake = asyncio.get_running_loop(), asyncio.Event()
        if self.ending:  # ended before it began
            self._wake.set()

    def _go_on(self) -> None:
        self._asked_at = self._transfer = None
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
