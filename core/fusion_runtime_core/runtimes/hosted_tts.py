"""Text-to-speech services over HTTP: a sentence goes up, raw audio streams back as it's made.

A service's adapter says where a request goes and what's in it (see elevenlabs/tts.py and
sarvam/tts.py); the connection, cancelling and errors are here.
"""
import asyncio
import contextlib
import json
from typing import Any, AsyncIterator, Dict, NamedTuple, Optional, Tuple

import httpx

from fusion_runtime_core.contract import (
    AdapterError,
    AudioChunk,
    Cancelled,
    Capabilities,
    Health,
    InvalidRequest,
    RuntimeFailure,
    TTSRequest,
    TTSRuntime,
)
from fusion_runtime_core.runtimes.hosted import SERVICES, service_key
from fusion_runtime_core.runtimes.live_stt import refusal
from fusion_runtime_core.runtimes.openai_http.llm import _error_detail
from fusion_runtime_core.runtimes.openai_http.tts import _PCMReader

DEFAULT_RATE = 24000


class Post(NamedTuple):
    path: str
    body: Dict[str, Any]
    params: Dict[str, Any] = {}


class HostedTTS(TTSRuntime):
    service = ""  # its name in hosted.SERVICES
    url = ""
    rates: Tuple[int, ...] = ()  # of raw audio it can stream

    def __init__(self, spec) -> None:
        super().__init__(spec)
        self.client: Optional[httpx.AsyncClient] = None
        self.transport: Optional[httpx.AsyncBaseTransport] = None  # tests plug in a fake server here
        self._health = Health("down", "not loaded")

    # -- the service's: overridden

    def headers(self, key: str) -> Dict[str, str]:
        raise NotImplementedError

    def post(self, request: TTSRequest) -> Post:
        """What to send for one sentence."""
        raise NotImplementedError

    async def check(self) -> None:
        """Whether the key and the voice are good, without paying for speech."""

    # -- shared

    @property
    def display(self) -> str:
        return SERVICES[self.service].display

    @property
    def sample_rate(self) -> int:
        return int(self.spec.options.get("sample_rate") or DEFAULT_RATE)

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(streaming_output=True, sample_rate=self.sample_rate,
                            max_concurrency=self.spec.options.get("max_concurrency", 16))

    def health(self) -> Health:
        return self._health

    def setting(self, name: str, request_value: Any = None) -> Any:
        """A request's own value, or the one set for every request."""
        return request_value if request_value not in (None, "") else self.spec.options.get(name)

    async def load(self) -> None:
        key = service_key(self.service, self.spec)
        if self.sample_rate not in self.rates:
            raise InvalidRequest(f"{self.display} streams raw audio at {', '.join(map(str, self.rates))} Hz, "
                                 f"not {self.sample_rate}")
        timeout = float(self.spec.options.get("timeout_s") or 30.0)
        self.client = httpx.AsyncClient(
            base_url=(self.spec.options.get("url") or self.url).rstrip("/"), headers=self.headers(key),
            transport=self.transport, timeout=httpx.Timeout(timeout, connect=min(timeout, 5.0)),
            # kept open between sentences and turns, so each doesn't start with a new handshake
            limits=httpx.Limits(keepalive_expiry=60.0))
        try:
            if self.spec.options.get("verify", True):
                await self.check()
        except httpx.HTTPError as e:
            await self.close()
            raise self._unreachable(e) from e
        except BaseException:
            await self.close()
            raise
        self._health = Health("ok")

    async def close(self) -> None:
        client, self.client = self.client, None
        self._health = Health("down", "closed")
        if client is not None:
            await client.aclose()

    async def synthesize(self, request: TTSRequest) -> AsyncIterator[AudioChunk]:
        if not request.text.strip():
            raise InvalidRequest("text must not be empty")
        request.cancel.raise_if_cancelled()
        if self.client is None:
            raise RuntimeFailure("not loaded")
        post = self.post(request)
        reader = None
        loop = asyncio.get_running_loop()
        try:
            async with self.client.stream("POST", post.path, json=post.body, params=post.params) as response:
                def close_on_cancel() -> None:
                    # Wakes a read waiting on a slow server; the loop below then raises Cancelled
                    with contextlib.suppress(RuntimeError):  # the loop has closed
                        loop.call_soon_threadsafe(lambda: asyncio.ensure_future(response.aclose()))

                request.cancel.add_callback(close_on_cancel)
                if not response.is_success:
                    await response.aread()
                    raise self._refusal(response)
                async for data in response.aiter_bytes():
                    if request.cancel.cancelled:
                        break
                    if reader is None:
                        reader = _PCMReader("wav" if data[:4] == b"RIFF" else "pcm", self.sample_rate)
                    for pcm in reader.feed(data):
                        yield AudioChunk(pcm=pcm, sample_rate=reader.sample_rate)
        except (httpx.HTTPError, httpx.StreamError) as e:
            if request.cancel.cancelled:
                raise Cancelled(request.cancel.reason or "cancelled") from None
            raise self._unreachable(e) from e
        if request.cancel.cancelled:
            raise Cancelled(request.cancel.reason or "cancelled")
        if reader is None or not reader.started:
            raise RuntimeFailure(f"{self.display} sent no audio for {len(request.text)} characters of text")

    def _refusal(self, response: httpx.Response) -> AdapterError:
        return refusal(self.display, response.status_code, _error_detail(response),
                       self.spec.options.get("api_key_env") or SERVICES[self.service].key_env)

    def _unreachable(self, e: Exception) -> RuntimeFailure:
        what = "timed out" if isinstance(e, httpx.TimeoutException) else f"{type(e).__name__}: {e}"[:200]
        return RuntimeFailure(f"can't reach {self.display} ({what})")


def error_status(response: httpx.Response) -> str:
    """ElevenLabs' own word for what went wrong, such as "missing_permissions"."""
    try:
        return str(response.json()["detail"]["status"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return ""
