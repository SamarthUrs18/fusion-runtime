"""Chat models behind any OpenAI-compatible endpoint: vLLM, llama-server, Ollama, hosted APIs.

Speaks the protocol (POST /chat/completions with server-sent events) over
httpx, with no vendor SDK. The model reference is the base URL, for example
http://localhost:8000/v1 or https://api.groq.com/openai/v1.

API keys never live in config: `api_key_env` names the environment variable
that holds the key. Without it no Authorization header is sent, which is what
local servers expect.

Options:
    model_name    the model's name on the server (required)
    api_key_env   environment variable holding the API key
    timeout_s     connect/read timeout (default 30)
    verify        check the endpoint and key while loading (default true)
    max_concurrency  requests in flight at once (default 16)
    extra_body    extra fields merged into every request body, for server-specific
                  sampling settings (vLLM's top_k or repetition_penalty, for example).
                  None leaves one of fusion's own out: extra_body={"temperature": None}
    warmup        send one tiny request while loading, so the first caller doesn't pay for the
                  server's first-request work (SGLang compiles on it: 70 s on a 4090). On by default
                  for vLLM, SGLang and llama-server; off for a URL, where it may cost money
    warmup_timeout_s  how long the warm-up may take (default 300)

Some models refuse a setting every request carries: OpenAI's reasoning models take
max_completion_tokens instead of max_tokens, and no temperature. The refusal says which, so the
request is made again without it, and so is every later one.

Tool calling uses the OpenAI format: tools go out as `tools`, and the calls
stream back in pieces (`delta.tool_calls`), which are joined here and handed
over whole on the last chunk. vLLM needs `--enable-auto-tool-choice` and a
`--tool-call-parser` for the model; llama-server needs `--jinja`.

A small model sometimes garbles a call: it says "let me check", then writes something the server
can't read as a call and leaves out, so nothing is looked up and the caller waits in silence. On a
server of your own that counts tokens (vLLM), that shows: more was written than was sent. The
model is then asked again for the call alone (`llm.tool_call_recovered` in the log).
"""
import asyncio
import contextlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional, Set, Tuple

import httpx

from fusion_runtime_core.contract import (
    AdapterError,
    AuthFailed,
    Cancelled,
    Capabilities,
    Health,
    InvalidRequest,
    LLMChunk,
    LLMRequest,
    LLMRuntime,
    ModelNotFound,
    Overloaded,
    RateLimited,
    RuntimeFailure,
    ToolCall,
)

# Settings this runtime reads, besides the LLM config's own fields
OPTIONS = ("model_name", "api_key_env", "timeout_s", "verify", "max_concurrency", "extra_body",
           "warmup", "warmup_timeout_s")
# Sampling for the warm-up request: fusion-runtime's LLMConfig defaults (a test keeps them in step)
WARMUP_TEMPERATURE, WARMUP_TOP_P = 0.7, 0.9
WARMUP_TIMEOUT_S = 300.0
# A reply with this many more tokens than its words has had a tool call left out of it. One more is normal:
# the token that ends it. Qwen 2.5 7B's shortest garbled call was 5 (1 Jan)
LEFT_OUT_TOKENS = 4
# Settings a model may refuse, and the words a refusal uses (OpenAI: "Unsupported parameter: 'max_tokens' is
# not supported with this model", "Unsupported value: 'temperature' does not support 0.7 with this model")
OPTIONAL_SETTINGS = ("max_tokens", "temperature", "top_p")
REFUSAL = re.compile(r"unsupported|not supported|does not support|doesn't support|deprecated|unrecognized|not permitted")


@dataclass
class EndpointReport:
    """What a quick look at an endpoint found. Never contains the key."""

    url: str
    reachable: bool = False
    auth_ok: Optional[bool] = None  # None = couldn't tell
    models: List[str] = field(default_factory=list)  # empty when the server doesn't list models
    error: Optional[AdapterError] = None

    def lists(self, model_name: str) -> Optional[bool]:
        return None if not self.models else model_name in self.models


def api_key(api_key_env: Optional[str]) -> Optional[str]:
    return os.getenv(api_key_env) if api_key_env else None


async def probe_endpoint(url: str, api_key_env: Optional[str] = None, timeout_s: float = 5.0,
                         transport: Optional[httpx.AsyncBaseTransport] = None) -> EndpointReport:
    """GET {url}/models: is the server up, does the key work, which models does it serve."""
    report = EndpointReport(url=url)
    if api_key_env and not api_key(api_key_env):
        report.error = AuthFailed(f"the environment variable {api_key_env} isn't set")
        report.auth_ok = False
    async with _client(url, api_key_env, timeout_s, transport) as client:
        try:
            response = await client.get("/models")
        except httpx.HTTPError as e:
            report.error = report.error or _connection_error(url, e)
            return report
        report.reachable = True
        if response.status_code in (401, 403):
            report.auth_ok = False
            report.error = _status_error(response, url)
            return report
        if response.is_success:
            report.auth_ok = report.auth_ok if report.auth_ok is False else True
            try:
                report.models = [m["id"] for m in response.json().get("data", []) if "id" in m]
            except (ValueError, TypeError, AttributeError):
                pass
        return report


class OpenAIHTTPLLM(LLMRuntime):
    def __init__(self, spec):
        super().__init__(spec)
        self.client: Optional[httpx.AsyncClient] = None
        self.transport: Optional[httpx.AsyncBaseTransport] = None  # tests plug in a fake server here
        self._health = Health("down", "not loaded")
        self._refused: Set[str] = set()  # settings this model turned out not to take
        self._counts_tokens = False  # the server tells how many tokens a text is: a garbled tool call can be noticed

    @property
    def model_name(self) -> Optional[str]:
        return self.spec.options.get("model_name")

    @property
    def api_key_env(self) -> Optional[str]:
        return self.spec.options.get("api_key_env")

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(max_concurrency=self.spec.options.get("max_concurrency", 16), decodes_on_demand=False,
                            tools=True)

    def health(self) -> Health:
        return self._health

    async def load(self) -> None:
        from fusion_runtime_core.telemetry import telemetry

        if not self.model_name:
            raise InvalidRequest(f"set the model name to use on {self.spec.model} (model_name)")
        if self.api_key_env and not api_key(self.api_key_env):
            raise AuthFailed(f"the API key for {self.spec.model} is missing: set the environment variable "
                             f"{self.api_key_env}")
        timeout = self.spec.options.get("timeout_s", 30.0)
        if self.spec.options.get("verify", True):
            report = await probe_endpoint(self.spec.model, self.api_key_env, min(timeout, 10.0), self.transport)
            if report.error is not None:
                raise report.error
            if report.lists(self.model_name) is False:
                # Some servers accept any name (llama-server) or list aliases; don't refuse, but say so
                telemetry.emit("llm.endpoint_model_unlisted", level="warning", stage="llm", url=self.spec.model,
                               model=self.model_name, listed=report.models[:10],
                               hint="check model_name if requests fail with model_not_found")
        self.client = _client(self.spec.model, self.api_key_env, timeout, self.transport)
        self._health = Health("ok")
        if self.spec.options.get("warmup", False):
            await self._warm_up(float(self.spec.options.get("warmup_timeout_s", WARMUP_TIMEOUT_S)))
            self._counts_tokens = await self._tokens_in("Hi") is not None

    async def _tokens_in(self, text: str) -> Optional[int]:
        """How many tokens the server makes of a text, or None if it doesn't say (only vLLM's way of asking is known)."""
        url = httpx.URL(self.spec.model).copy_with(path="/tokenize", query=None)
        try:
            response = await self.client.post(url, json={"model": self.model_name, "prompt": text,
                                                         "add_special_tokens": False}, timeout=2.0)
            count = response.json().get("count") if response.is_success else None
        except (httpx.HTTPError, ValueError, AttributeError):
            return None
        return count if isinstance(count, int) else None

    async def _warm_up(self, timeout_s: float) -> None:
        """One tiny request before callers arrive. A slow one is reported; a failed one doesn't stop loading.

        A server that can't answer this either will fail the first call too, with its own error, so
        refusing to start here would only hide which call that was.
        """
        import time

        from fusion_runtime_core.telemetry import telemetry

        # Sampled the way calls are, not greedily: SGLang builds its sampling kernel on the first
        # sampled request, minutes on a fresh machine, and a temperature-0 warm-up skipped it, so the
        # first caller's request timed out instead (pod test, 13 Oct)
        fields = {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1,
                  "temperature": WARMUP_TEMPERATURE, "top_p": WARMUP_TOP_P}
        started = time.perf_counter()
        try:
            while True:
                body = self._body(fields)
                response = await self.client.post("/chat/completions", json=body, timeout=timeout_s)
                if not self._learn_from(response, body):
                    break
            if not response.is_success:
                raise _status_error(response, self.spec.model)
        except AdapterError as e:
            telemetry.emit("llm.warmup_failed", level="warning", stage="llm", url=self.spec.model,
                           error=str(e), hint="the first call may be slow or fail; check the server's log")
            return
        except httpx.HTTPError as e:
            telemetry.emit("llm.warmup_failed", level="warning", stage="llm", url=self.spec.model,
                           error=f"{type(e).__name__}: {e}" if str(e) else type(e).__name__,
                           hint=f"no answer within {timeout_s:.0f} s; raise warmup_timeout_s, or check the server")
            return
        telemetry.emit("llm.warmed", stage="llm", duration_ms=(time.perf_counter() - started) * 1000,
                       model=self.model_name)

    async def close(self) -> None:
        client, self.client = self.client, None
        self._health = Health("down", "closed")
        if client is not None:
            await client.aclose()

    def _body(self, fields: Dict[str, Any]) -> Dict[str, Any]:
        """A request body: extra_body, fusion's fields over it, and without what this model refuses."""
        extra = self.spec.options.get("extra_body") or {}
        body = {**extra, "model": self.model_name, **fields}
        if extra.get("max_completion_tokens") is not None:
            body.pop("max_tokens", None)
        elif "max_tokens" in self._refused:
            body["max_completion_tokens"] = body.pop("max_tokens")
        for name in OPTIONAL_SETTINGS:
            if name in self._refused or (name in extra and extra[name] is None):
                body.pop(name, None)
        return {name: value for name, value in body.items() if value is not None}

    def _learn_from(self, response: httpx.Response, sent: Dict[str, Any]) -> bool:
        """Whether the server refused one of fusion's own settings, so that asking again without it can work.
        The response's body has been read."""
        if response.status_code not in (400, 422):
            return False
        detail = _error_detail(response)
        if not REFUSAL.search(detail.lower()):
            return False
        name = next((n for n in OPTIONAL_SETTINGS if n in sent and re.search(rf"\b{n}\b", detail)), None)
        if name is None:
            return False
        if name in self._refused:  # another call found out while this one was being asked
            return True
        self._refused.add(name)
        from fusion_runtime_core.telemetry import telemetry

        telemetry.emit("llm.setting_refused", stage="llm", model=self.model_name, setting=name, detail=detail[:200],
                       impact="sent as max_completion_tokens from now on" if name == "max_tokens"
                       else "left out from now on",
                       hint="a reasoning model thinks before it answers, and that counts towards max_tokens: for a "
                            "voice agent, ask for as little of it as the model allows "
                            '(extra_body={"reasoning_effort": "low"}, or "none" where it has that)' if name == "max_tokens" else None)
        return True

    async def generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        if not request.messages:
            raise InvalidRequest("messages must not be empty")
        request.cancel.raise_if_cancelled()
        if self.client is None:
            raise RuntimeFailure("runtime not loaded")

        fields: Dict = {
            "messages": [_message(m) for m in request.messages],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "stream": True,
        }
        if request.stop:
            fields["stop"] = list(request.stop)
        if request.tools:
            fields["tools"] = [{"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters}} for t in request.tools]
            fields["tool_choice"] = "auto"

        notices_garbled = bool(request.tools) and self._counts_tokens
        if notices_garbled:
            fields["stream_options"] = {"include_usage": True}
        said = ""
        while True:  # again only when the model refused a setting: at most once for each of them
            refused = False
            async with contextlib.aclosing(self._stream(request, fields)) as chunks:
                async for chunk in chunks:
                    if chunk is None:
                        refused = True
                        break
                    if notices_garbled:
                        said += chunk.text
                        if chunk.finish_reason and not chunk.tool_calls:
                            calls = await self._call_left_out(request, fields, said, chunk)
                            if calls:
                                chunk = LLMChunk(text=chunk.text, tool_calls=calls, finish_reason="tool_calls",
                                                 usage=chunk.usage)
                    yield chunk
            if not refused:
                return

    async def _call_left_out(self, request: LLMRequest, fields: Dict[str, Any], said: str,
                             last: LLMChunk) -> Tuple[ToolCall, ...]:
        """The tool call this reply should have ended with, asked for again when it was garbled; () when it wasn't."""
        from fusion_runtime_core.telemetry import telemetry

        usage = last.usage or {}
        wrote = usage.get("written_tokens") or 0
        if wrote - usage.get("completion_tokens", 0) < LEFT_OUT_TOKENS:
            return ()
        # Pieces can hold several tokens when the server is busy, so that alone doesn't prove it
        spoken = await self._tokens_in(said)
        if spoken is None or wrote - spoken < LEFT_OUT_TOKENS:
            return ()
        again = {**fields, "tool_choice": "required"}
        if said.strip():
            again["messages"] = [*fields["messages"], {"role": "assistant", "content": said.strip()}]
        calls: Tuple[ToolCall, ...] = ()
        try:
            async with contextlib.aclosing(self._stream(request, again)) as chunks:
                async for chunk in chunks:
                    calls = calls or (chunk.tool_calls if chunk is not None else ())
        except Cancelled:
            raise
        except AdapterError as e:
            telemetry.emit("llm.tool_call_lost", level="warning", stage="llm", model=self.model_name, error=str(e),
                           left_out_tokens=wrote - spoken, hint="the model garbled a tool call, and asking again failed")
            return ()
        telemetry.emit("llm.tool_call_recovered" if calls else "llm.tool_call_lost", level="warning", stage="llm",
                       model=self.model_name, tools=[call.name for call in calls] or None, left_out_tokens=wrote - spoken,
                       hint="the model garbled a tool call, so it was asked for it again; often? tell it in the prompt "
                            "to call tools before saying anything")
        return calls

    async def _stream(self, request: LLMRequest, fields: Dict[str, Any]) -> AsyncIterator[Optional[LLMChunk]]:
        """One request's chunks, or a single None when it has to be made again without a refused setting."""
        body = self._body(fields)
        loop = asyncio.get_running_loop()
        try:
            async with self.client.stream("POST", "/chat/completions", json=body) as response:
                def close_on_cancel() -> None:
                    # Wakes a read that's waiting on a slow server; the loop below then raises Cancelled
                    try:
                        loop.call_soon_threadsafe(lambda: asyncio.ensure_future(response.aclose()))
                    except RuntimeError:
                        pass

                request.cancel.add_callback(close_on_cancel)
                if not response.is_success:
                    await response.aread()
                    if self._learn_from(response, body):
                        yield None
                        return
                    raise _status_error(response, self.spec.model)
                produced = 0
                calls = _ToolCallParts()
                last: Optional[LLMChunk] = None  # held until the token count that follows it, when that was asked for
                async for line in response.aiter_lines():
                    if request.cancel.cancelled:
                        break
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except ValueError:
                        raise RuntimeFailure(f"{self.spec.model} sent a malformed stream event") from None
                    if event.get("error"):
                        raise RuntimeFailure(f"{self.spec.model} reported an error: {event['error']}")
                    if last is not None and (event.get("usage") or {}).get("completion_tokens"):
                        last.usage["written_tokens"] = event["usage"]["completion_tokens"]
                    choices = event.get("choices") or []
                    if not choices or last is not None:
                        continue
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or ""
                    if delta.get("tool_calls"):
                        calls.add(delta["tool_calls"], self.spec.model)
                    if text:
                        produced += 1
                    if choice.get("finish_reason"):
                        last = _last_chunk(text, choice["finish_reason"], calls, produced)
                        if "stream_options" in fields and not last.tool_calls:
                            continue
                        yield last
                        return
                    if text:
                        yield LLMChunk(text=text)
                if request.cancel.cancelled:
                    raise Cancelled(request.cancel.reason or "cancelled")
                yield last if last is not None else _last_chunk("", "stop", calls, produced)
        except AdapterError:
            raise
        except (httpx.HTTPError, httpx.StreamError) as e:
            if request.cancel.cancelled:
                raise Cancelled(request.cancel.reason or "cancelled") from None
            raise _connection_error(self.spec.model, e) from e


def _client(url: str, api_key_env: Optional[str], timeout_s: float,
            transport: Optional[httpx.AsyncBaseTransport]) -> httpx.AsyncClient:
    headers = {}
    key = api_key(api_key_env)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return httpx.AsyncClient(base_url=url.rstrip("/"), headers=headers, transport=transport,
                             timeout=httpx.Timeout(timeout_s, connect=min(timeout_s, 5.0)))


def _message(message) -> Dict[str, Any]:
    out: Dict[str, Any] = {"role": message.role, "content": message.content}
    if message.name:
        out["name"] = message.name
    if message.tool_call_id:
        out["tool_call_id"] = message.tool_call_id
    if message.tool_calls:
        out["content"] = message.content or None  # the OpenAI format: no text, only calls
        out["tool_calls"] = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                             for c in message.tool_calls]
    return out


class _ToolCallParts:
    """Tool calls arrive in pieces: the id and name first, then the arguments a few characters at a time.

    Pieces are matched by `index`. Servers that send each call whole (Ollama) fit the same shape.
    """

    def __init__(self) -> None:
        self.parts: Dict[int, Dict[str, str]] = {}

    def add(self, deltas, url: str) -> None:
        if not isinstance(deltas, list):
            raise RuntimeFailure(f"{url} sent tool calls in an unexpected shape")
        for position, delta in enumerate(deltas):
            if not isinstance(delta, dict):
                raise RuntimeFailure(f"{url} sent tool calls in an unexpected shape")
            index = delta.get("index", position)
            part = self.parts.setdefault(index, {"id": "", "name": "", "arguments": ""})
            function = delta.get("function") or {}
            if delta.get("id"):
                part["id"] = delta["id"]
            if function.get("name"):
                part["name"] += function["name"]
            arguments = function.get("arguments")
            if isinstance(arguments, (dict, list)):  # some servers send parsed JSON instead of text
                arguments = json.dumps(arguments)
            if arguments:
                part["arguments"] += arguments

    def complete(self) -> Tuple[ToolCall, ...]:
        return tuple(ToolCall(id=part["id"] or f"call_{index}", name=part["name"], arguments=part["arguments"] or "{}")
                     for index, part in sorted(self.parts.items()) if part["name"])


def _last_chunk(text: str, finish_reason: str, calls: _ToolCallParts, produced: int) -> LLMChunk:
    tool_calls = calls.complete()
    # Some servers finish a tool call with "stop" (older vLLM and llama-server builds); the calls are what count
    return LLMChunk(text=text, tool_calls=tool_calls, finish_reason="tool_calls" if tool_calls else finish_reason,
                    usage={"completion_tokens": produced})


def _error_detail(response: httpx.Response) -> str:
    """What the server says went wrong: OpenAI's {"error": {"message"}}, ElevenLabs' {"detail": {"message"}}, or text."""
    try:
        body = response.json()
        detail = body.get("error") or body.get("detail") or response.text
        if isinstance(detail, dict):
            detail = detail.get("message") or detail
    except (ValueError, AttributeError):
        detail = response.text
    return str(detail)[:300]


def _status_error(response: httpx.Response, url: str) -> AdapterError:
    detail = _error_detail(response)
    status = response.status_code
    if status in (401, 403):
        return AuthFailed(f"{url} rejected the API key ({status}): {detail}")
    if status == 404:
        return ModelNotFound(f"{url} returned 404 (wrong URL or model name?): {detail}")
    if status == 429:
        retry_after = response.headers.get("retry-after")
        try:
            seconds = float(retry_after) if retry_after else None
        except ValueError:
            seconds = None
        return RateLimited(f"{url} is rate limiting requests: {detail}", retry_after_s=seconds)
    if status in (400, 413, 422):
        return InvalidRequest(f"{url} refused the request ({status}): {detail}")
    if status in (502, 503, 504):
        return Overloaded(f"{url} is unavailable or overloaded ({status}): {detail}")
    return RuntimeFailure(f"{url} failed ({status}): {detail}")


def _connection_error(url: str, error: Exception) -> RuntimeFailure:
    if isinstance(error, httpx.TimeoutException):
        return RuntimeFailure(f"{url} timed out ({type(error).__name__}); is the server running and responsive?")
    return RuntimeFailure(f"can't reach {url} ({type(error).__name__}: {error}); is the server running?")
