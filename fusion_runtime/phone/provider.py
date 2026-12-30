"""A phone company fusion doesn't know, in a file next to your agent.

    from vobiz import Vobiz                       # vobiz.py, in the same folder
    agent = Agent(prompt="...", phone=[Vobiz()])

Twilio, Exotel and Plivo are built in. Any other company that streams a call's audio over a
WebSocket, as JSON messages, can be added with a PhoneProvider: it says how that company's requests
and messages look, and fusion does the rest (converting the audio, interruption, limits, logs).

    caller ──phone──► the company ──POST /v1/phone/<name>──► fusion     check, ringing, answer
                      the company ◄══ WebSocket /v1/phone/<name>/stream ══► fusion
                                                started, heard  /  play, mark, clear

Nobody gets an agent without proving who they are. The webhook has to pass `check` (the company's
signature), or carry one of fusion's keys. The stream then has to carry the single-use token that
fusion put in the address it gave to `answer`, or a key, or pass `check` itself. `check` says no
until you write one, so a provider that forgets it takes no calls rather than anyone's.

examples/vobiz_phone is a whole one.
"""
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple, Union

BUILT_IN = ("twilio", "exotel", "plivo")
RATES = {"mulaw": (8000,), "pcm16": (8000, 16000, 24000)}
_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")


@dataclass(frozen=True)
class PhoneRequest:
    """What the company sent: its webhook, or the request that opens the stream."""

    url: str  # as the company called it (FUSION_PUBLIC_URL behind a proxy), which is what it signs
    method: str = "GET"
    headers: Mapping[str, str] = field(default_factory=dict)  # names in any case
    fields: Dict[str, str] = field(default_factory=dict)  # the form's fields; for a GET, the address's
    json: Any = None  # the body, when it is JSON
    body: bytes = b""  # as sent, for a signature over it
    client: Optional[str] = None  # the address it came from
    is_stream: bool = False  # opening the stream, rather than the webhook


@dataclass(frozen=True)
class PhoneCall:
    """One call, as the company describes it."""

    id: str  # the company's id for the call
    stream_id: str = ""  # its id for the audio stream, when that's another one
    caller: Optional[str] = None
    called: Optional[str] = None
    token: Optional[str] = None  # from `started`, when the company sends the token in its first message


class PhoneProvider:
    """Subclass this for a phone company. Its webhook methods may be `async`, to ask the company
    something over the network; the stream's run for every message, so they only read and build one.
    One object serves every call at once: keep nothing about a call on it."""

    name: str = ""  # its addresses: /v1/phone/<name> and /v1/phone/<name>/stream
    audio: str = "mulaw"  # the stream's audio, both ways: "mulaw", or "pcm16" (little-endian)
    rate: int = 8000  # its samples a second
    frame_ms: int = 20  # how much audio goes in each message
    media_type: str = "application/xml"  # what `answer` returns, when that's text

    # -- the webhook, when someone calls. A company without one opens the stream with a fusion key --

    def check(self, request: PhoneRequest) -> bool:
        """Whether this came from the company: its signature, compared with hmac.compare_digest."""
        return False

    def ringing(self, request: PhoneRequest) -> Optional[PhoneCall]:
        """The call this webhook is about, or None when it's about something else (a call that ended)."""
        raise NotImplementedError

    def answer(self, request: PhoneRequest, stream_url: str) -> Union[str, dict, None]:
        """What to reply so the company streams the call to `stream_url`, both ways: XML, or a dict
        for JSON. The address carries the call's single-use token, so give the company all of it."""
        raise NotImplementedError

    def busy(self, request: PhoneRequest) -> Union[str, dict, None]:
        """What to reply when every line is taken: words for the caller, then hang up. None is an error 503."""
        return None

    # -- the stream --------------------------------------------------------------------------------

    def started(self, message: Dict[str, Any]) -> Optional[PhoneCall]:
        """The call, from the stream's first message. None for one that comes before it."""
        raise NotImplementedError

    def heard(self, message: Dict[str, Any]) -> Optional[Tuple[str, Any]]:
        """What a message says: ("audio", base64 audio), ("played", the mark's name), ("ended", None),
        ("key", digit), or None for anything else."""
        raise NotImplementedError

    def play(self, audio: str, call: PhoneCall) -> dict:
        """The message that plays this audio (base64) to the caller."""
        raise NotImplementedError

    def mark(self, name: str, call: PhoneCall) -> dict:
        """The message that asks to be told when everything sent so far has been played."""
        raise NotImplementedError

    def clear(self, call: PhoneCall) -> dict:
        """The message that drops what hasn't been played: the caller has interrupted."""
        raise NotImplementedError


def check_providers(given: Any) -> Tuple[PhoneProvider, ...]:
    """Agent(phone=...), or a ValueError saying what's wrong with it, before any call comes in."""
    if isinstance(given, (PhoneProvider, type)) or not isinstance(given, (list, tuple)):
        raise ValueError("phone takes a list of phone companies: phone=[Vobiz()]")
    names = set()
    for one in given:
        if isinstance(one, type) and issubclass(one, PhoneProvider):
            raise ValueError(f"phone takes {one.__name__}(), with the brackets")
        if not isinstance(one, PhoneProvider):
            raise ValueError(f"phone takes PhoneProvider objects, got {one!r}")
        kind = type(one)
        label = f"{kind.__name__}.name"
        if not isinstance(one.name, str) or not _NAME.fullmatch(one.name):
            raise ValueError(f"{label} is part of a web address: small letters, digits and dashes, got {one.name!r}")
        if one.name in BUILT_IN:
            raise ValueError(f"{label}: {one.name!r} is built in and needs no phone=; pick another name to replace it")
        if one.name in names:
            raise ValueError(f"two phone companies are called {one.name!r}")
        names.add(one.name)
        if one.audio not in RATES or one.rate not in RATES[one.audio]:
            raise ValueError(f"{kind.__name__}: audio is \"mulaw\" at 8000, or \"pcm16\" at 8000, 16000 or 24000; "
                             f"got {one.audio!r} at {one.rate!r}")
        if not isinstance(one.frame_ms, int) or isinstance(one.frame_ms, bool) or not 10 <= one.frame_ms <= 1000:
            raise ValueError(f"{kind.__name__}.frame_ms is 10 to 1000 milliseconds, got {one.frame_ms!r}")
        missing = [m for m in ("started", "heard", "play", "mark", "clear") if _not_written(kind, m)]
        if missing:
            raise ValueError(f"{kind.__name__} needs {', '.join(missing)}: see fusion_runtime.phone.PhoneProvider")
        if _not_written(kind, "ringing") != _not_written(kind, "answer"):
            raise ValueError(f"{kind.__name__} needs both ringing and answer, or neither when there's no webhook")
        _try_messages(one)
    return tuple(given)


def _try_messages(provider: PhoneProvider) -> None:
    """Build each message once: a mistake in one is found when the agent loads, not by a caller."""
    call = PhoneCall(id="call", stream_id="stream")
    for method, args in (("play", ("", call)), ("mark", ("mark", call)), ("clear", (call,))):
        where = f"{type(provider).__name__}.{method}"
        try:
            message = getattr(provider, method)(*args)
        except Exception as e:
            raise ValueError(f"{where} failed: {type(e).__name__}: {e}") from e
        if not isinstance(message, dict):
            raise ValueError(f"{where} returns the message as a dict, got {type(message).__name__}")
        try:
            json.dumps(message)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{where} returned something that can't be sent as JSON: {e}") from None


def _not_written(kind: type, method: str) -> bool:
    return getattr(kind, method) is getattr(PhoneProvider, method)


def has_webhook(provider: PhoneProvider) -> bool:
    return not _not_written(type(provider), "answer")
