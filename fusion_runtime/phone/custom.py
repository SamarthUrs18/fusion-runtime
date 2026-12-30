"""A call on a phone company of the agent's own (fusion_runtime.phone.provider): its stream."""
import asyncio
import json
from typing import Any, Dict

from fusion_runtime.phone.link import MULAW, PCM16, NotThisProvider, PhoneLink
from fusion_runtime.phone.provider import PhoneCall, PhoneProvider
from fusion_runtime.telemetry import describe_error, telemetry

START_TIMEOUT_S = 10.0
MAX_MESSAGES_BEFORE_START = 20
KINDS = {"audio": "media", "played": "played", "ended": "stop", "key": "dtmf"}


async def read_start(websocket, provider: PhoneProvider, timeout_s: float = START_TIMEOUT_S) -> PhoneCall:
    """The stream's first messages, until the provider's `started` recognises the call in one."""
    async def read():
        for _ in range(MAX_MESSAGES_BEFORE_START):
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                raise NotThisProvider("the stream closed before it started")
            try:
                data = json.loads(message.get("text") or "")
            except ValueError:
                raise NotThisProvider("the stream sent something other than JSON messages") from None
            if not isinstance(data, dict):
                raise NotThisProvider("the stream sent something other than JSON objects")
            try:
                call = provider.started(data)
            except Exception as e:
                raise NotThisProvider(f"{type(provider).__name__}.started failed: {type(e).__name__}") from e
            if call is None:
                continue
            if not isinstance(call, PhoneCall):
                raise NotThisProvider(f"{type(provider).__name__}.started returned {type(call).__name__}, not a PhoneCall")
            return call
        raise NotThisProvider(f"no start in the first {MAX_MESSAGES_BEFORE_START} messages")

    try:
        return await asyncio.wait_for(read(), timeout_s)
    except asyncio.TimeoutError:
        raise NotThisProvider(f"no start message within {timeout_s:.0f} s") from None


class ProviderLink(PhoneLink):
    def __init__(self, websocket, provider: PhoneProvider, call: PhoneCall, pipeline_rate: int, reply_rate: int):
        super().__init__(websocket, call.id, call.stream_id, line_rate=provider.rate,
                         encoding=MULAW if provider.audio == "mulaw" else PCM16, pipeline_rate=pipeline_rate,
                         reply_rate=reply_rate, frame_ms=provider.frame_ms, caller=call.caller, called=call.called)
        self.kind = provider.name
        self.provider, self.call = provider, call
        self._misread = False

    def parse(self, data: Dict[str, Any]):
        try:
            said = self.provider.heard(data)
            if said is None:
                return "other", None
            kind, value = said
            return KINDS[kind], value
        except Exception as e:  # one odd message shouldn't end a call; every one of them would flood the log
            if not self._misread:
                self._misread = True
                telemetry.emit("phone.provider_failed", level="error", stage="server", provider=self.kind, step="heard",
                               call_sid=self.call_id, error=describe_error(e, "server"),
                               hint=f"{type(self.provider).__name__}.heard returns None, or one of "
                                    f"{', '.join(KINDS)} and its value. Said once a call; the message is skipped")
            return "other", None

    def media_message(self, payload_b64: str) -> Dict[str, Any]:
        return self.provider.play(payload_b64, self.call)

    def marker_message(self, name: str) -> Dict[str, Any]:
        return self.provider.mark(name, self.call)

    def clear_message(self) -> Dict[str, Any]:
        return self.provider.clear(self.call)
