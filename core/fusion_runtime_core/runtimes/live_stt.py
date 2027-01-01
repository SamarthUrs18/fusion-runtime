"""Speech-to-text services that listen over a WebSocket, as the person talks.

What they share: the connection, keeping it open through silence, sending audio in pieces they
accept, and telling a broken connection from a quiet one. A service's adapter says how its messages
look (see deepgram/stt.py and sarvam/stt.py).
"""
import asyncio
import contextlib
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from fusion_runtime_core.contract import (
    AdapterError,
    AuthFailed,
    Cancelled,
    Capabilities,
    Health,
    InvalidRequest,
    NoAnswer,
    Overloaded,
    RateLimited,
    RuntimeFailure,
    STTRequest,
    STTResult,
    STTRuntime,
    STTStream,
    Transcript,
)
from fusion_runtime_core.runtimes.hosted import SERVICES, service_key

SAMPLE_RATE = 16000
PIECE_BYTES = SAMPLE_RATE // 10 * 2  # 100 ms, what these services ask for
CONNECT_TIMEOUT_S = 5.0
Sent = Union[bytes, str]


class LiveStream(STTStream):
    """One connection. A service's adapter overrides the messages."""

    display = "the service"
    answer_timeout_s = 2.0  # the longest finish() waits for the final words: less after a short sound,
    # which a service may have nothing to say about, and then says nothing
    keep_alive_s: float = 4.0  # say something at least this often, or the service hangs up

    def __init__(self, socket) -> None:
        super().__init__()
        self._socket = socket
        self._finals: List[str] = []  # this turn's settled pieces
        self._guess = ""  # and what it thinks was said after them
        self._last_sent = time.monotonic()
        self._waiting = False  # finish() is
        self._unfinished = 0  # bytes sent since the last finish()
        self._answered = asyncio.Event()
        self._closed = False
        self._tasks: List[asyncio.Task] = []

    # -- the service's format: overridden

    def audio_messages(self, pcm: bytes) -> Sequence[Sent]:
        return [pcm]

    def finish_message(self) -> Sent:
        raise NotImplementedError

    def keep_alive_message(self) -> Sent:
        raise NotImplementedError

    def goodbye_message(self) -> Sent:
        raise NotImplementedError

    def heard(self, message: Dict[str, Any]) -> None:
        """One message from the service: call guess(), settled(), all_settled() or broken()."""
        raise NotImplementedError

    async def ready(self) -> None:
        """Wait for whatever the service says once it has accepted the connection."""

    # -- what the messages mean

    def guess(self, text: str) -> None:
        """What was said since the last settled words, as far as it can tell."""
        self._guess = text.strip()
        self.on_change()

    def settled(self, text: str) -> None:
        """Final words, in place of the guess."""
        self._guess = ""
        if text.strip():
            self._finals.append(text.strip())
        self.on_change()

    def all_settled(self) -> None:
        """The answer to finish(): there is nothing more to come for the audio before it."""
        if self._waiting:
            self._answered.set()

    def broken(self, error: AdapterError) -> None:
        if self.error is None and not self._closed:
            self.error = error
            self._answered.set()
            self.on_change()

    # -- shared

    def start(self) -> None:
        self._tasks = [asyncio.create_task(self._read()), asyncio.create_task(self._keep_alive())]

    @property
    def text(self) -> str:
        return " ".join([*self._finals, *([self._guess] if self._guess else [])])

    def start_turn(self) -> None:
        self._finals, self._guess = [], ""

    async def send(self, pcm: bytes) -> None:
        self._unfinished += len(pcm)
        for start in range(0, len(pcm), PIECE_BYTES):
            for message in self.audio_messages(pcm[start:start + PIECE_BYTES]):
                await self._say(message)

    async def finish(self) -> None:
        self._answered.clear()
        self._waiting = True
        timeout = min(self.answer_timeout_s, 1.0 + self._unfinished / 2 / SAMPLE_RATE)
        self._unfinished = 0
        try:
            await self._say(self.finish_message())
            await asyncio.wait_for(self._answered.wait(), timeout)
        except asyncio.TimeoutError:
            raise NoAnswer(f"{self.display} didn't say what it heard within {timeout:.1f} s") from None
        finally:
            self._waiting = False
        if self.error is not None:
            raise self.error

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._socket.send(self.goodbye_message()), 1.0)
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._socket.close(), 1.0)

    async def _say(self, message: Sent) -> None:
        if self.error is not None:
            raise self.error
        self._last_sent = time.monotonic()
        try:
            await self._socket.send(message)
        except Exception as e:
            self.broken(self._lost(e))
            raise (self.error or self._lost(e)) from e

    async def _read(self) -> None:
        try:
            async for raw in self._socket:
                try:
                    message = json.loads(raw)
                except (ValueError, TypeError):
                    continue
                if isinstance(message, dict):
                    self.heard(message)
            self.broken(self._lost(None))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.broken(self._lost(e))

    async def _keep_alive(self) -> None:
        while self.error is None:
            await asyncio.sleep(max(0.05, self._last_sent + self.keep_alive_s - time.monotonic()))
            if time.monotonic() - self._last_sent >= self.keep_alive_s:
                with contextlib.suppress(AdapterError):
                    await self._say(self.keep_alive_message())

    def _lost(self, e: Optional[Exception]) -> AdapterError:
        why = f": {e}"[:200] if e is not None and str(e) else ""
        return RuntimeFailure(f"the connection to {self.display} was lost{why}")


class LiveSTT(STTRuntime):
    """A service every conversation has its own connection to."""

    service = ""  # its name in hosted.SERVICES

    def __init__(self, spec) -> None:
        super().__init__(spec)
        self._health = Health("down", "not loaded")

    # -- the service's: overridden

    def address(self, language: Optional[str]) -> str:
        raise NotImplementedError

    def headers(self, key: str) -> Dict[str, str]:
        raise NotImplementedError

    def make_stream(self, socket) -> LiveStream:
        raise NotImplementedError

    # -- shared

    @property
    def display(self) -> str:
        return SERVICES[self.service].display

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(streaming_input=True, streaming_output=False, sample_rate=SAMPLE_RATE,
                            max_concurrency=self.spec.options.get("max_concurrency", 64))

    def health(self) -> Health:
        return self._health

    async def load(self) -> None:
        """Check the key, the model and the settings by connecting once. No audio is sent, so it costs nothing."""
        service_key(self.service, self.spec)
        self.address(self.spec.options.get("language"))
        if self.spec.options.get("verify", True):
            await (await self.open_stream(self.spec.options.get("language"))).close()
        self._health = Health("ok")

    async def close(self) -> None:
        self._health = Health("down", "closed")

    async def open_stream(self, language: Optional[str] = None, session_id: Optional[str] = None) -> STTStream:
        try:
            from websockets.asyncio.client import connect
        except ImportError as e:
            raise RuntimeFailure(f"{self.display} needs the websockets package: pip install 'websockets>=13'") from e
        key = service_key(self.service, self.spec)
        timeout = float(self.spec.options.get("timeout_s") or CONNECT_TIMEOUT_S)
        language = language or self.spec.options.get("language")
        try:
            socket = await connect(self.address(language), additional_headers=self.headers(key), open_timeout=timeout,
                                   close_timeout=1.0, max_size=2**22)
        except Exception as e:
            raise self._refused(e) from e
        stream = self.make_stream(socket)
        stream.display = self.display
        try:
            await asyncio.wait_for(stream.ready(), timeout)
        except BaseException as e:
            with contextlib.suppress(Exception):
                await socket.close()
            if isinstance(e, asyncio.TimeoutError):
                raise RuntimeFailure(f"{self.display} accepted the connection and then said nothing") from None
            if isinstance(e, Exception) and not isinstance(e, AdapterError):
                raise self._refused(e) from e
            raise
        stream.start()
        return stream

    def _refused(self, e: Exception) -> AdapterError:
        response = getattr(e, "response", None)
        status = getattr(response, "status_code", None)
        if status is None:
            what = "timed out" if isinstance(e, (asyncio.TimeoutError, TimeoutError)) else f"{type(e).__name__}: {e}"[:200]
            return RuntimeFailure(f"can't connect to {self.display} ({what})")
        return refusal(self.display, status, _said(getattr(response, "body", b"") or b""),
                       self.spec.options.get("api_key_env") or SERVICES[self.service].key_env)

    async def transcribe(self, requests: Sequence[STTRequest]) -> List[STTResult]:
        """Whole clips, each over a connection of its own. The engine uses open_stream for live calls."""
        return list(await asyncio.gather(*(self._clip(request) for request in requests)))

    async def _clip(self, request: STTRequest) -> STTResult:
        if request.cancel.cancelled:
            return Cancelled(request.cancel.reason or "cancelled")
        if not request.audio or len(request.audio) % 2 or request.sample_rate != SAMPLE_RATE:
            return InvalidRequest("audio must be non-empty 16-bit PCM at 16 kHz")
        work = asyncio.ensure_future(self._transcribe_clip(request))
        loop = asyncio.get_running_loop()

        def stop() -> None:
            with contextlib.suppress(RuntimeError):  # the loop has closed
                loop.call_soon_threadsafe(work.cancel)

        request.cancel.add_callback(stop)
        try:
            return await work
        except asyncio.CancelledError:
            if request.cancel.cancelled:
                return Cancelled(request.cancel.reason or "cancelled")
            raise
        except AdapterError as e:
            return e

    async def _transcribe_clip(self, request: STTRequest) -> Transcript:
        stream = await self.open_stream(request.language, request.session_id)
        try:
            await stream.send(request.audio)
            with contextlib.suppress(NoAnswer):  # nothing in it that it can write down
                await stream.finish()
            return Transcript(text=stream.text, language=stream.language or request.language,
                              duration_s=len(request.audio) / 2 / request.sample_rate)
        finally:
            await stream.close()


def refusal(display: str, status: int, detail: str, key_env: str) -> AdapterError:
    """A service's HTTP refusal as one of fusion's errors."""
    lowered = detail.lower()
    if status == 402 or "quota" in lowered or "credit" in lowered:
        return RuntimeFailure(f"{display} refused this for the account's credits or plan ({status}): {detail}")
    if status in (401, 403):
        return AuthFailed(f"{display} rejected the API key in {key_env} ({status}): {detail}")
    if status == 429:
        return RateLimited(f"{display} is limiting requests: {detail}")
    if status in (400, 404, 413, 422):
        return InvalidRequest(f"{display} refused the request ({status}): {detail}")
    if status in (500, 502, 503, 504):
        return Overloaded(f"{display} is unavailable ({status}): {detail}")
    return RuntimeFailure(f"{display} failed ({status}): {detail}")


def _said(body: bytes) -> str:
    text = bytes(body).decode("utf-8", "replace")
    with contextlib.suppress(ValueError):
        found = json.loads(text)
        if isinstance(found, dict):
            text = found.get("err_msg") or found.get("message") or found.get("reason") or text
            if isinstance(found.get("error"), dict):
                text = found["error"].get("message") or text
    return str(text)[:300]


def query(settings: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Settings as query parameters: true/false in lower case, a list as one parameter each, None left out."""
    out: List[Tuple[str, str]] = []
    for name, value in settings.items():
        for one in value if isinstance(value, (list, tuple)) else [value]:
            if one is not None:
                out.append((name, str(one).lower() if isinstance(one, bool) else str(one)))
    return out
