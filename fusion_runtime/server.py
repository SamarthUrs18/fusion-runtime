"""
FastAPI Server - HTTP/WebSocket API for fusion-runtime
"""
import asyncio
import base64
import contextlib
import inspect
import json
import os
import platform
import time
import uuid
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
from urllib.parse import parse_qsl, urlsplit, urlunsplit

from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field, field_validator

from fusion_runtime import __version__, web
from fusion_runtime.agent import DEFAULT_PROMPT, Agent, greeting_for, load_agent, words_of
from fusion_runtime.config import PUBLIC_URL_ENV, load_profile
from fusion_runtime.engine import BargeInState, PipelineOrchestrator
from fusion_runtime.engine.audio_format import BadAudioFormat
from fusion_runtime.env import load_env_file
from fusion_runtime.phone import custom, exotel, plivo, twilio
from fusion_runtime.phone.link import NotThisProvider
from fusion_runtime.phone.provider import PhoneCall, PhoneProvider, PhoneRequest, has_webhook
from fusion_runtime.security import (
    ALLOWED_ORIGINS_ENV,
    Authenticator,
    ConfigurationError,
    KeySet,
    OriginRule,
    Principal,
    ProxyTrust,
    TokenStore,
    Unauthorized,
    bearer,
    came_through_a_proxy,
    scrub_access_logs,
)
from fusion_runtime.security.limits import (
    AudioBudget,
    ConnectionRate,
    Limits,
    OverLimit,
    SessionSlots,
)
from fusion_runtime.security.tokens import MAX_REQUESTED_TTL_S
from fusion_runtime.telemetry import (
    LoopMonitor,
    SessionTrace,
    describe_error,
    session_scope,
    telemetry,
)
from fusion_runtime.transport import BrowserLink, Link
from fusion_runtime_core.call import Call
from fusion_runtime_core.variables import check_names


def _described_with_overrides(agent, config) -> dict:
    """The agent's summary for the log, naming the LLM really in use.

    FUSION_LLM_URL / FUSION_LLM_MODEL replace the agent file's LLM; the log used to name the
    file's model anyway, which reads as if the override hadn't taken.
    """
    from fusion_runtime.config import LLM_MODEL_ENV, LLM_URL_ENV

    described = agent.describe()
    overrides = [name for name in (LLM_URL_ENV, LLM_MODEL_ENV) if os.getenv(name)]
    if overrides:
        described["llm"] = f"{config.llm.model} at {config.llm.api_base}" if config.llm.api_base else config.llm.model
        described["llm_from"] = ", ".join(overrides)
    return described

def _fastapi_options() -> dict:
    """FastAPI's own OpenTelemetry instrumentation, off.

    Newer FastAPI (0.16x) instruments every request with OpenTelemetry. With
    opentelemetry-api 1.46, which moved the logs API, its check misreads the
    unconfigured default as configured and every request failed with a 500
    (`get_logger() takes 1 positional argument`): a fresh `pip install` got a server
    that answered nothing. fusion reports through its own telemetry (events,
    /metrics), so FastAPI's is switched off. Older FastAPI has no such option.
    """
    if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
        return {"telemetry": {"tracing": False, "metrics": False, "logs": False}}
    return {}


app = FastAPI(title="fusion-runtime", version=__version__, **_fastapi_options())

# Global orchestrator (single worker)
orchestrator: Optional[PipelineOrchestrator] = None
auth: Authenticator = Authenticator(KeySet(), TokenStore())  # replaced at startup
limits: Limits = Limits()
rate: ConnectionRate = ConnectionRate(limits.connections_per_minute)  # new sockets, per address
auth_failures: ConnectionRate = ConnectionRate(limits.connections_per_minute)  # guessing, per address
mints: ConnectionRate = ConnectionRate(limits.tokens_per_minute)  # tokens minted, per key
slots: SessionSlots = SessionSlots(limits)
proxies: ProxyTrust = ProxyTrust()
origins: OriginRule = OriginRule()
_live_sessions: dict = {}  # session id -> (key fingerprint, link), so a revoked key can be cut off
agent: Optional["Agent"] = None  # set when the server was started with an agent file
_started_at = time.monotonic()
_active_sessions: set = set()
_loop_monitor: Optional[LoopMonitor] = None
_engine_monitor = None  # llm_server.EngineMonitor, when the LLM is on vLLM, SGLang or llama-server


@app.on_event("startup")
async def startup():
    global orchestrator, agent, _loop_monitor, _started_at, _engine_monitor
    _started_at = time.monotonic()
    agent_path = os.getenv("FUSION_AGENT")
    directories = [Path.cwd()] + ([Path(agent_path).expanduser().parent] if agent_path else [])
    loaded_env = load_env_file(directories)  # names only are logged; values are secrets
    telemetry.configure_from_env()
    _configure_auth()
    _listen_for_reload()
    # An agent file describes everything; without one, a profile of defaults.
    # production requires explicit FUSION_CONFIG=production
    config_name = os.getenv("FUSION_CONFIG", "development")
    if loaded_env:
        telemetry.emit("env.loaded", stage="server", variables=sorted(loaded_env),
                       hint="from a .env file; values are never logged")
    agent_path = os.getenv("FUSION_AGENT")
    if agent_path:
        agent = load_agent(agent_path)
        config = agent.config()  # plus FUSION_LLM_URL / _MODEL / _TURN_* overrides
        telemetry.emit("agent.loaded", stage="server", **_described_with_overrides(agent, config))
        if agent.clock_note():
            telemetry.emit("agent.timezone_not_set", level="warning", stage="server", hint=agent.clock_note())
    else:
        agent = None
        config = load_profile(config_name)
    telemetry.emit(
        "server.start", stage="server", version=__version__, pid=os.getpid(),
        profile=agent.profile if agent is not None else config_name,  # an agent file names its own
        python=platform.python_version(), platform=f"{platform.system()} {platform.machine()}",
        log_format=os.getenv("FUSION_LOG_FORMAT", "pretty"), log_content=telemetry.log_content,
    )
    given = {}  # what the agent brings as objects, not settings
    if agent is not None and agent.brain is not None:
        given["llm"] = agent.brain_runtime()  # Agent(brain=...): it answers, not a model
    if agent is not None and agent.wait_rules() is not None:
        given["wait_rules"] = agent.wait_rules()  # Turns(wait_rules=[...])
    if agent is not None and agent.transcribe_pace() is not None:
        given["transcribe_pace"] = agent.transcribe_pace()  # Turns(transcribe_pace=...)
    orchestrator = PipelineOrchestrator(config, **given)
    await orchestrator.initialize()
    if agent is not None and agent.tools:
        orchestrator.check_tools(agent.tools)  # an LLM that can't call them fails now, not mid-call
    # Filled in with the defaults: the sentences without variables are ready for every call, and so is
    # the whole greeting for a caller we know nothing about
    await _prerender_greeting(orchestrator, words_of(agent).fill(greeting_for(agent) or ""))
    if agent is not None and agent.if_reply_fails:
        await _prerender_apologies(orchestrator, agent.if_reply_fails, agent.if_replies_keep_failing)
    # Watched from here on: loading models holds the loop for a second or two, before any call can
    # connect, and reporting that on every start (pod test, 13 Oct) read like a fault
    _loop_monitor = LoopMonitor()
    _loop_monitor.start()
    _engine_monitor = _watch_llm_server(orchestrator)
    telemetry.emit("server.ready", stage="server", duration_ms=(time.monotonic() - _started_at) * 1000)


@app.on_event("shutdown")
async def shutdown():
    global orchestrator
    telemetry.emit("server.stop", stage="server", uptime_s=round(time.monotonic() - _started_at, 1),
                   active_sessions=len(_active_sessions))
    if _loop_monitor is not None:
        await _loop_monitor.stop()
    if _engine_monitor is not None:
        await _engine_monitor.stop()
    if orchestrator:
        await orchestrator.shutdown()


async def _prerender_greeting(pipeline, greeting: Optional[str]) -> None:
    """Every call opens with the greeting, so it's synthesized once here, not on each call: the
    caller hears it at once. Silence at the start of a phone call is the pause people notice most."""
    if not greeting or not greeting.strip() or not hasattr(pipeline, "prerender"):
        return
    started = time.monotonic()
    try:
        audio_s = await pipeline.prerender(greeting.strip())
    except Exception as e:  # it's only faster: each call can still say it the usual way
        telemetry.emit("greeting.prerender_failed", level="warning", stage="tts", error=describe_error(e, "tts"),
                       hint="the greeting is synthesized on each call instead")
        return
    telemetry.emit("greeting.prerendered", stage="tts", duration_ms=(time.monotonic() - started) * 1000,
                   audio_s=round(audio_s, 2))


async def _prerender_apologies(pipeline, *sentences: str) -> None:
    """What's said when a reply fails, made while everything works: it may be the speech service that's down."""
    try:
        for words in sentences:
            await pipeline.prerender(words)
    except Exception as e:
        telemetry.emit("apology.prerender_failed", level="warning", stage="tts", error=describe_error(e, "tts"),
                       hint="it's synthesized when it's needed instead")


def _watch_llm_server(pipeline):
    """When the LLM is on a model server, ask it how it's doing every few seconds."""
    from fusion_runtime.llm_server import EngineMonitor

    resolved = getattr(pipeline, "__dict__", {}).get("resolved_models", {}).get("llm")
    served_by = resolved.metadata.get("served_by") if resolved is not None and resolved.metadata else None
    if not served_by:
        return None
    monitor = EngineMonitor(served_by, resolved.spec.model)
    pipeline.llm_server_state = monitor.turn_fields  # each turn's llm.request records the server's queue
    monitor.start()
    return monitor


# ============ Models ============

class VoiceChatRequest(BaseModel):
    audio_base64: str
    system_prompt: Optional[str] = None
    stt_provider: Optional[str] = None
    llm_provider: Optional[str] = None
    tts_provider: Optional[str] = None
    voice: Optional[str] = None


class Turn(BaseModel):
    """One exchange: what the caller said, what the agent answered, and how long each part took."""

    user: str
    agent: str
    outcome: str  # completed | interrupted | echo_discarded | no_words | too_short
    metrics: dict  # the same numbers as the per-turn telemetry summary (TTFA, stt, llm, tts, ...)


class VoiceChatResponse(BaseModel):
    audio_base64: str
    transcript: str  # everything the caller said, turns joined
    response_text: str  # everything the agent answered
    latency_ms: float
    turns: list[Turn] = []


class HealthResponse(BaseModel):
    status: str
    version: str
    models_loaded: bool
    config: dict
    # Load and details: with a key, or from this machine when no keys are set (see health())
    uptime_s: Optional[float] = None
    active_sessions: Optional[int] = None
    llm_server: Optional[dict] = None  # the model server's own state, when the LLM is on one
    degraded: Optional[dict] = None  # parts running below strength, and why ({} would mean none)
    note: Optional[str] = None


def _error_response(e: Exception, request_id: str) -> JSONResponse:
    info = describe_error(e)
    return JSONResponse(status_code=500, content={"error": {**info.for_client(), "request_id": request_id}})


def _configure_auth(environ=None) -> None:
    """Read the keys and the limits once, at startup. Bad keys stop the server
    here rather than leaving it running with authentication that doesn't work."""
    global auth, limits, rate, auth_failures, mints, slots, proxies, origins

    from fusion_runtime.config import TOKEN_TTL_ENV
    from fusion_runtime.security.tokens import DEFAULT_TTL_S

    environ = os.environ if environ is None else environ
    keys = KeySet.from_environment(environ)
    ttl = int(environ.get(TOKEN_TTL_ENV) or DEFAULT_TTL_S)
    auth = Authenticator(keys, TokenStore(ttl_s=ttl))
    limits = Limits.from_environment(environ)
    rate = ConnectionRate(limits.connections_per_minute)
    auth_failures = ConnectionRate(limits.connections_per_minute)
    mints = ConnectionRate(limits.tokens_per_minute)
    slots = SessionSlots(limits, keys=len(keys))
    proxies = ProxyTrust.from_environment(environ)
    origins = OriginRule.from_environment(environ)
    scrub_access_logs()  # a browser can only carry a token in the query string
    telemetry.emit("auth.configured", stage="server", enabled=auth.enabled, keys=len(keys),
                   session_token_ttl_s=ttl,
                   hint=None if auth.enabled else "no keys set, so only localhost is answered")
    telemetry.emit("limits.configured", stage="server", max_sessions=limits.max_sessions,
                   per_key=limits.per_key(len(keys)), idle_timeout_s=limits.idle_timeout_s,
                   max_session_s=limits.max_session_s, max_turn_audio_s=limits.max_turn_audio_s,
                   max_silence_s=limits.max_silence_s, dead_audio_s=limits.dead_audio_s,
                   phone_floor_rms=limits.phone_floor_rms, dead_line_s=limits.dead_line_s,
                   connections_per_minute=limits.connections_per_minute,
                   tokens_per_minute=limits.tokens_per_minute, trusted_proxy=proxies.enabled,
                   allowed_origins=origins.allowed or "same origin only")


async def reload_keys() -> dict:
    """Re-read the keys without restarting.

    Restarting reloads the models, which on a GPU is a minute of downtime — far
    too much to pay for revoking one leaked key, and the kind of cost that makes
    people put revocation off. Environment variables can't change under a running
    process, so this is for FUSION_ACCEPTED_KEYS_FILE, which can.

    Removing a key takes effect completely: requests with it fail, tokens it
    minted are dropped, and conversations it started are closed. A key is removed
    because it leaked, and letting the current caller finish is letting the
    attacker finish.
    """
    global auth, slots

    was = {entry["fingerprint"] for entry in auth.keys.describe()}
    try:
        keys = KeySet.from_environment()
    except ConfigurationError as e:
        telemetry.emit("keys.reload_failed", level="error", stage="server", error=str(e),
                       hint="the keys in use are unchanged")
        return {"error": str(e)}
    now = {entry["fingerprint"] for entry in keys.describe()}
    removed, added = was - now, now - was
    auth = Authenticator(keys, auth.tokens)  # the same token store: valid tokens keep working
    slots.keys = len(keys)
    tokens_dropped = sum(auth.tokens.drop_for_key(gone) for gone in removed)
    doomed = [(sid, link) for sid, (fp, link) in _live_sessions.items() if fp in removed]
    for session_id, link in doomed:
        await link.fail({"type": "error", "code": "key_revoked",
                         "message": "the key this conversation started with was removed", "retryable": False}, 1008)
        _live_sessions.pop(session_id, None)
    telemetry.emit("keys.reloaded", stage="server", keys=len(keys), added=len(added),
                   removed=len(removed), tokens_dropped=tokens_dropped, sessions_closed=len(doomed))
    return {"keys": len(keys), "added": len(added), "removed": len(removed),
            "sessions_closed": len(doomed)}


def _listen_for_reload() -> None:
    """`kill -HUP <pid>` re-reads the keys file. Not available on Windows, where
    a restart is the only option."""
    import signal

    try:
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGHUP, lambda: asyncio.create_task(reload_keys()))
    except (AttributeError, NotImplementedError, RuntimeError, ValueError):
        pass


def _client_host(scope) -> Optional[str]:
    """The address the socket actually came from. Authentication uses only this:
    a forwarded header can claim to be 127.0.0.1, and the localhost rule must
    never be fooled by something a client can write."""
    client = getattr(scope, "client", None)
    return client.host if client else None


def _rate_address(scope) -> Optional[str]:
    """Who to count against. Behind a proxy every caller shares one socket
    address, so a per-address limit would throttle a whole site — but the
    forwarded header is only believed when we were told the proxy is ours."""
    if proxies.believes(_client_host(scope)):
        forwarded = scope.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return _client_host(scope)


def require_key(request: Request) -> Principal:
    """For everything a server-side caller reaches. A session token is not
    accepted here: a token is for a browser holding a WebSocket, and it must not
    be able to mint another or read metrics."""
    return _authenticate(request, allow_token=False)


def _authenticate(request: Request, *, allow_token: bool) -> Principal:
    try:
        principal = auth.authenticate(
            client_host=_client_host(request), proxied=came_through_a_proxy(request.headers),
            authorization=request.headers.get("authorization"),
            token=request.query_params.get("token") if allow_token else None,
            allow_token=allow_token,
        )
    except Unauthorized as e:
        telemetry.emit("auth.failed", level="warning", stage="server", path=request.url.path,
                       client=_client_host(request), reason=str(e))
        # Guessing keys should cost something. Only failures are counted, so a
        # busy backend minting a token per visitor is never throttled.
        auth_failures.check(_rate_address(request))
        raise
    if principal.via != "loopback":
        telemetry.emit("auth.ok", level="debug", stage="server", path=request.url.path,
                       key=principal.label, via=principal.via)
    return principal


@app.exception_handler(Unauthorized)
async def _unauthorized(request: Request, exc: Unauthorized) -> JSONResponse:
    return JSONResponse(status_code=401, content={"error": {
        "code": exc.code, "message": str(exc), "fix": exc.fix, "retryable": False}})


@app.exception_handler(OverLimit)
async def _over_limit(request: Request, exc: OverLimit) -> JSONResponse:
    telemetry.emit("request.rejected", level="warning", stage="server", reason=exc.reason,
                   path=request.url.path, client=_client_host(request))
    return JSONResponse(status_code=429, content={"error": {
        "code": exc.reason, "message": str(exc), "retryable": True}})


@app.exception_handler(ConfigurationError)
async def _misconfigured(request: Request, exc: ConfigurationError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"error": {
        "code": "configuration_error", "message": str(exc), "retryable": False}})


MAX_VARIABLES, MAX_VARIABLE_CHARS = 50, 1000  # they're kept in memory until the token is used


class SessionRequest(BaseModel):
    """Optional. Without it, a token lives as long as the server's setting (60 s by default)."""

    expires_in: Optional[int] = Field(None, ge=1, le=MAX_REQUESTED_TTL_S,
                                      description="seconds the link may wait to be opened; still single use")
    variables: Dict[str, Union[str, int, float]] = Field(
        default_factory=dict, max_length=MAX_VARIABLES,
        description="this caller's own {{variables}}, in the agent's greeting and prompt; tools see them in call.info")

    @field_validator("variables")
    @classmethod
    def _usable(cls, variables):
        check_names(variables)
        for name, value in variables.items():
            if len(str(value)) > MAX_VARIABLE_CHARS:
                raise ValueError(f"{name} is longer than {MAX_VARIABLE_CHARS} characters")
        return variables


class SessionResponse(BaseModel):
    """What a backend hands to its own page. The key never goes near a browser."""

    token: str
    expires_in: int
    ws_url: str


@app.post("/v1/sessions", response_model=SessionResponse)
async def create_session(request: Request, body: Optional[SessionRequest] = None,
                         principal: Principal = Depends(require_key)):
    """Mint a short-lived, single-use token for one browser session."""
    from fusion_runtime.config import TRUSTED_PROXY_ENV

    # A generous ceiling per key, so a leaked key can't mint without end, while a
    # busy site minting one token per visitor never notices it.
    mints.check(principal.fingerprint)

    if not auth.secure_enough_to_mint(
        scheme=request.url.scheme, client_host=_client_host(request),
        forwarded_proto=request.headers.get("x-forwarded-proto"),
        trust_proxy=proxies.believes(_client_host(request)), proxied=came_through_a_proxy(request.headers),
    ):
        behind_a_proxy = request.headers.get("x-forwarded-proto")
        raise Unauthorized(
            "tokens are only issued over an encrypted connection",
            # The common case in a deployment: a proxy terminated TLS and speaks
            # plain http to us, so the connection we see looks insecure when it
            # isn't. We believe its header only when told the proxy is ours.
            fix=(f"Your proxy says the caller used {behind_a_proxy}. If that proxy is yours, name it: "
                 f"{TRUSTED_PROXY_ENV}=10.0.0.0/8 (or =1 for any peer, when nothing else can reach "
                 f"this port). Its headers are ignored until then."
                 if behind_a_proxy else
                 "Serve this behind TLS and use https:// (and wss:// for the WebSocket). A token in a URL "
                 "over plain http can be read by every hop in between."),
        )
    body = body if body is not None else SessionRequest()
    minted = auth.tokens.mint(principal, ttl_s=body.expires_in, info=body.variables)
    telemetry.emit("token.minted", stage="server", key=principal.label, expires_in_s=minted.expires_in,
                   **({"variables": sorted(body.variables)} if body.variables else {}))  # names, never values
    base = str(request.base_url).rstrip("/").replace("https://", "wss://").replace("http://", "ws://")
    return SessionResponse(token=minted.token, expires_in=minted.expires_in,
                           ws_url=f"{base}/v1/voice/ws?token={minted.token}")


# ============ Browser Client ============

@app.get("/", include_in_schema=False)
async def console():
    """The console: open the server in a browser and talk to the agent."""
    return HTMLResponse(web.console_html())


@app.get(web.CLIENT_ROUTE, include_in_schema=False)
async def client_script():
    """The client the console runs on, for any page that wants to embed it.

    Served to every origin on purpose: a customer's site loads this from the
    server it talks to. It contains no secrets — a page authenticates with a
    short-lived token, never an API key.
    """
    return Response(
        web.client_js(),
        media_type="application/javascript",
        headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "no-cache"},
    )


# ============ REST Endpoints ============

@app.get("/health", response_model=HealthResponse)
async def health(request: Request):
    """Up or not, for anyone: load balancers, container health checks and the console page ask
    without a key. How busy the server is (calls, the LLM's queue) and what's running below
    strength is for its operator: with a key, or from this machine when no keys are set."""
    degraded = _degraded()
    body = HealthResponse(
        status="starting" if orchestrator is None else ("degraded" if degraded else "healthy"),
        version=__version__,
        models_loaded=orchestrator is not None and getattr(orchestrator, "ready", False),
        config={
            "stt": orchestrator.config.stt.provider.value if orchestrator else None,
            "llm": _llm_label(orchestrator) if orchestrator else None,
            "tts": orchestrator.config.tts.provider.value if orchestrator else None,
        },
    )
    if not _is_operator(request):
        body.note = "send a key (Authorization: Bearer <key>) for sessions, load and details"
        return body
    body.degraded = degraded or None
    body.uptime_s = round(time.monotonic() - _started_at, 1)
    body.active_sessions = len(_active_sessions)
    body.llm_server = _engine_monitor.snapshot() if _engine_monitor is not None else None
    return body


def _llm_label(pipeline) -> str:
    """The server the LLM is on (vllm, sglang, llama_server), else its provider. The provider alone
    said llama_cpp for a model on vLLM: that's the config's default, not what runs (pod test, 13 Oct)."""
    resolved = getattr(pipeline, "__dict__", {}).get("resolved_models", {}).get("llm")
    served_by = resolved.metadata.get("served_by") if resolved is not None and resolved.metadata else None
    if served_by:
        from fusion_runtime.llm_server import SERVED_BY

        return SERVED_BY.get(served_by, served_by)  # "sglang", as in llm_server.engine, not "SGLang"
    if pipeline.config.llm.runtime == "brain":
        return "brain"  # the agent's own (Agent(brain=...)): no model of fusion's
    return pipeline.config.llm.provider.value


def _is_operator(request: Request) -> bool:
    """A key, or this machine on a server without keys. Quietly: a health check without a key
    is normal, so it isn't logged or counted as a failed attempt."""
    try:
        auth.authenticate(client_host=_client_host(request), proxied=came_through_a_proxy(request.headers),
                          authorization=request.headers.get("authorization"), token=None, allow_token=False)
    except Unauthorized:
        return False
    return True


def _degraded() -> dict:
    """What's running below strength right now: models that loaded in a weaker mode, a model server down."""
    found = orchestrator.degraded() if orchestrator is not None and hasattr(orchestrator, "degraded") else {}
    if _engine_monitor is not None and _engine_monitor.snapshot().get("state") == "down":
        found["llm_server"] = "not answering: replies fail until it's back"
    return found


@app.post("/v1/voice/chat", response_model=VoiceChatResponse)
async def voice_chat(request: VoiceChatRequest, principal: Principal = Depends(require_key)):
    """Single-turn voice chat (complete audio in/out)."""
    if not orchestrator:
        raise HTTPException(503, "Orchestrator not initialized")

    start = time.perf_counter()
    request_id = f"req-{uuid.uuid4().hex[:12]}"

    # Decode audio
    audio = base64.b64decode(request.audio_base64)

    # Override providers if specified (requires allow_cloud_fallback)
    if request.stt_provider or request.llm_provider or request.tts_provider:
        if not orchestrator.config.allow_cloud_fallback:
            raise HTTPException(400, "Cloud provider override requires allow_cloud_fallback=true")

    # Run the pipeline, keeping each turn's text and numbers (see _collect_turns)
    turns: list = []
    trace = SessionTrace(session_id=request_id)  # run_pipeline sends its turn traces to on_event
    collect = _collect_turns(turns)

    async def audio_chunks():
        yield audio

    output = bytearray()
    with session_scope(request_id):
        try:
            pipeline = orchestrator.run_pipeline(
                audio_chunks(),
                request.system_prompt
                or (agent.words.fill(agent.instructions) if agent is not None else DEFAULT_PROMPT),
                on_event=collect,
                trace=trace,
                tools=agent.tools if agent is not None else (),
            )
            try:
                async for chunk in pipeline:
                    output.extend(chunk)
            finally:
                await pipeline.aclose()
        except Exception as e:
            return _error_response(e, request_id)

    latency = (time.perf_counter() - start) * 1000
    return VoiceChatResponse(
        audio_base64=base64.b64encode(bytes(output)).decode(),
        transcript=" ".join(turn.user for turn in turns if turn.user),
        response_text=" ".join(turn.agent for turn in turns if turn.agent),
        latency_ms=latency,
        turns=turns,
    )


def _collect_turns(turns: list):
    """Gather each turn's text and metrics from the pipeline's events.

    The pipeline reports a turn's words as they are recognized and its numbers
    when the turn ends, so they're stitched together here.
    """
    said: dict = {"user": "", "agent": ""}

    def on_event(event: dict) -> None:
        kind = event.get("type")
        if kind == "transcript" and event.get("is_final"):
            said["user"] = event.get("text", "")
        elif kind == "response" and event.get("is_final"):
            said["agent"] = event.get("text", "")
        elif kind == "echo_discarded":
            said["user"] = said["agent"] = ""
        elif kind == "turn.trace":
            summary = event.get("summary", {})
            outcome = summary.get("outcome", "completed")
            if outcome != "echo_discarded":
                turns.append(Turn(user=said["user"], agent=said["agent"], outcome=outcome, metrics=summary))
            said["user"] = said["agent"] = ""

    return on_event


# ============ WebSocket Endpoint ============

@app.websocket("/v1/voice/ws")
async def voice_websocket(websocket: WebSocket):
    """WebSocket for real-time bidirectional voice chat."""
    async def refuse(code: str, message: str, fix: Optional[str], close_code: int, retryable: bool) -> None:
        # Accepted, told why, then closed: a failed handshake alone leaves a
        # browser unable to tell "wrong token" from "server down".
        with contextlib.suppress(Exception):
            await websocket.accept()
            await websocket.send_json({"type": "error", "code": code, "message": message,
                                       "fix": fix, "retryable": retryable})
            await websocket.close(code=close_code)

    try:
        rate.check(_rate_address(websocket))  # before authentication: guessing shouldn't be free
        page = websocket.headers.get("origin")
        if not origins.permits(page, websocket.headers.get("host")):
            raise Unauthorized(
                f"pages on {page} may not use this server",
                fix=f"Add it to {ALLOWED_ORIGINS_ENV} (comma separated) where the server runs. "
                    "Browsers don't stop one site opening a socket to another, so the server does.",
            )
        # A browser can't set a header here, so it presents a session token in the
        # query string instead; everything else sends the key the usual way.
        principal = auth.authenticate(
            client_host=_client_host(websocket), proxied=came_through_a_proxy(websocket.headers),
            authorization=websocket.headers.get("authorization"),
            token=websocket.query_params.get("token"),
        )
    except Unauthorized as e:
        telemetry.emit("auth.failed", level="warning", stage="server", path="/v1/voice/ws",
                       client=_client_host(websocket), reason=str(e))
        with contextlib.suppress(OverLimit):
            auth_failures.check(_rate_address(websocket))
        await refuse(e.code, str(e), e.fix, 1008, retryable=False)  # policy violation
        return
    except OverLimit as e:
        telemetry.emit("session.rejected", level="warning", stage="server", reason=e.reason,
                       client=_client_host(websocket))
        await refuse(e.reason, str(e), None, e.close_code, retryable=True)
        return

    try:
        slots.take(principal.label)
    except OverLimit as e:
        telemetry.emit("session.rejected", level="warning", stage="server", reason=e.reason,
                       key=principal.label, in_use=slots.in_use)
        await refuse(e.reason, str(e), None, e.close_code, retryable=True)
        return
    await websocket.accept()
    await _voice_session(BrowserLink(websocket, orchestrator.config.sample_rate), principal)


# ============ Phone calls (fusion_runtime.phone) ============

def _request_url(request) -> str:
    """The address the caller used, as a phone provider signs it: the public one when we're behind a
    proxy (FUSION_PUBLIC_URL), which sees a different host and scheme than the caller did."""
    public = (os.getenv(PUBLIC_URL_ENV) or "").strip().rstrip("/")
    if not public:
        return str(request.url)
    query = f"?{request.url.query}" if request.url.query else ""
    return f"{public}{request.url.path}{query}"


async def _from_twilio(request: Request):
    """Twilio's form, once its signature is checked; or the response that refuses the request."""
    secret = os.getenv(twilio.AUTH_TOKEN_ENV, "").strip()
    if not secret:
        telemetry.emit("phone.not_configured", level="error", stage="server", provider="twilio",
                       hint=f"set {twilio.AUTH_TOKEN_ENV} to the Twilio account's auth token")
        return JSONResponse(status_code=503, content={"error": {
            "code": "phone_not_configured", "message": "phone calls aren't set up on this server",
            "fix": f"Set {twilio.AUTH_TOKEN_ENV} to your Twilio account's auth token where the server runs."}})
    try:
        rate.check(_rate_address(request))
    except OverLimit:
        return Response(twilio.refuse_twiml("Sorry, we can't take your call right now."), media_type="text/xml")
    form = {k: str(v) for k, v in (await request.form()).items()}
    url = _request_url(request)
    if not twilio.valid_signature(secret, url, form, request.headers.get("x-twilio-signature")):
        telemetry.emit("auth.failed", level="warning", stage="server", path=request.url.path,
                       client=_client_host(request), reason="the Twilio signature didn't match",
                       checked_url=url, signed=bool(request.headers.get("x-twilio-signature")),
                       params=",".join(sorted(form)),  # names only: the values hold the caller's number
                       hint=f"check {twilio.AUTH_TOKEN_ENV}, and that {PUBLIC_URL_ENV} is the address Twilio calls")
        with contextlib.suppress(OverLimit):
            auth_failures.check(_rate_address(request))
        return JSONResponse(status_code=403, content={"error": {"code": "auth_failed",
                                                                "message": "not a request from Twilio"}})
    return form


def _about_this_call(request: Request, provider: str, call_sid: Optional[str]) -> dict:
    """The caller's own variables, for a call your code placed: it asked for a token with them (POST
    /v1/sessions) and put `?token=...` on the address the provider calls. A used or expired one costs
    the call its variables, not the call: someone has picked up, and the defaults are there for that."""
    token = request.query_params.get("token")
    if not token:
        return {}
    known = auth.tokens.redeem(token)
    if known is None:
        telemetry.emit("call.variables_lost", level="warning", stage="server", provider=provider, call_sid=call_sid,
                       hint="the token on the call's address was used already, or expired before the call was "
                            "answered: ask for it with a longer expires_in. The agent uses its defaults")
        return {}
    return dict(known.info)


def _connect_twilio(form: dict, url: str, info: Optional[dict] = None, **parameters: str) -> Response:
    """TwiML that connects this call to an agent, or says all lines are busy."""
    if slots.in_use >= limits.max_sessions:  # say so on the line, rather than connect and drop the call
        telemetry.emit("session.rejected", level="warning", stage="server", reason="server_full",
                       transport="twilio", call_sid=form.get("CallSid"))
        return Response(twilio.refuse_twiml("Sorry, all our lines are busy. Please call again in a moment."),
                        media_type="text/xml")
    token = auth.tokens.mint(twilio.PRINCIPAL, info=info).token
    return Response(twilio.connect_twiml(twilio.stream_url(url), {
        "token": token, "call_sid": form.get("CallSid", ""), **parameters,
        # back to us on the stream, for the agent's tools; signed by Twilio above
        **{name: form[field][:256] for name, field in (("caller", "From"), ("called", "To")) if form.get(field)},
    }, action=twilio.server_url(url, twilio.NEXT_PATH)), media_type="text/xml")


@app.post(twilio.WEBHOOK_PATH, include_in_schema=False)
async def twilio_incoming_call(request: Request):
    """A call to a Twilio number whose voice URL points here: check it's Twilio, connect it to the stream."""
    form = await _from_twilio(request)
    if isinstance(form, Response):
        return form
    telemetry.emit("phone.incoming", stage="server", provider="twilio", call_sid=form.get("CallSid"),
                   **telemetry.content(form.get("From"), "caller"))
    return _connect_twilio(form, _request_url(request), _about_this_call(request, "twilio", form.get("CallSid")))


# Calls being passed to a person, by the provider's call id: the Call the agent transferred. In this
# process only, so with several servers behind one number, a call's requests must reach the same one.
_transferred: "OrderedDict[str, Call]" = OrderedDict()
MAX_TRANSFERRED, TRANSFERRED_S = 1000, 4 * 3600  # Twilio's longest call


def _pass_on(call: Call) -> None:
    _transferred[call.provider_id or ""] = call
    while len(_transferred) > MAX_TRANSFERRED or (
            time.monotonic() - next(iter(_transferred.values()))._asked_at > TRANSFERRED_S):
        _transferred.popitem(last=False)
    telemetry.emit("call.transferred", stage="server", provider=call.via, call_sid=call.provider_id,
                   ring_s=call.transferring_to.ring_s, **telemetry.content(call.transferring_to.to, "to"))


@app.post(twilio.NEXT_PATH, include_in_schema=False)
async def twilio_what_next(request: Request):
    """The agent's part of a call is over: hang up, or ring the person it was transferred to."""
    form = await _from_twilio(request)
    if isinstance(form, Response):
        return form
    call = _transferred.get(form.get("CallSid", ""))
    if call is None or form.get("CallStatus") == "completed":  # the caller has gone
        _transferred.pop(form.get("CallSid", ""), None)
        return Response(twilio.HANGUP_TWIML, media_type="text/xml")
    return Response(twilio.dial_twiml(call.transferring_to, twilio.server_url(_request_url(request), twilio.DIALED_PATH)),
                    media_type="text/xml")


@app.post(twilio.DIALED_PATH, include_in_schema=False)
async def twilio_transfer_over(request: Request):
    """A transfer has ended. If a person took the call, so has the call; if not, back to the agent."""
    form = await _from_twilio(request)
    if isinstance(form, Response):
        return form
    call_sid, status = form.get("CallSid", ""), form.get("DialCallStatus", "")
    call = _transferred.get(call_sid)
    answered = status in ("completed", "answered")
    telemetry.emit("call.transfer_over", level="info" if answered else "warning", stage="server", provider="twilio",
                   call_sid=call_sid, status=status, answered=answered)
    if answered or call is None or form.get("CallStatus") == "completed":
        _transferred.pop(call_sid, None)
        return Response(twilio.HANGUP_TWIML, media_type="text/xml")
    return _connect_twilio(form, _request_url(request), back="1")


@app.websocket(twilio.STREAM_PATH)
async def twilio_stream(websocket: WebSocket):
    """The call's audio, from Twilio. Authenticated by the single-use token the webhook put in it."""
    try:
        rate.check(_rate_address(websocket))
    except OverLimit:
        with contextlib.suppress(Exception):
            await websocket.close(code=1013)
        return
    await websocket.accept()
    try:
        start = await twilio.read_start(websocket)
    except twilio.NotTwilio as e:
        telemetry.emit("auth.failed", level="warning", stage="server", path=twilio.STREAM_PATH,
                       client=_client_host(websocket), reason=str(e))
        with contextlib.suppress(Exception):
            await websocket.close(code=1008)
        return
    principal = auth.tokens.redeem(start.parameters.get("token"))
    # Only a token our reply to Twilio's webhook carried. A website visitor's session token is as valid,
    # but its holder would be saying here which number they call from, and tools believe call.caller
    if principal is None or principal.fingerprint != twilio.PRINCIPAL.fingerprint:
        telemetry.emit("auth.failed", level="warning", stage="server", path=twilio.STREAM_PATH,
                       client=_client_host(websocket), reason="no valid session token in the stream's start",
                       call_sid=start.call_sid)
        with contextlib.suppress(OverLimit):
            auth_failures.check(_rate_address(websocket))
        with contextlib.suppress(Exception):
            await websocket.close(code=1008)
        return
    await _phone_call(twilio.TwilioLink(websocket, start, pipeline_rate=orchestrator.config.sample_rate,
                                        reply_rate=orchestrator.config.tts.sample_rate), principal)


async def _phone_call(link, principal: Principal) -> None:
    """A provider's stream, accepted and authenticated: take a slot and talk."""
    try:
        slots.take(principal.label)
    except OverLimit as e:
        telemetry.emit("session.rejected", level="warning", stage="server", reason=e.reason,
                       transport=link.kind, call_sid=link.call_id)
        with contextlib.suppress(Exception):
            await link.websocket.close(code=e.close_code)
        return
    await _voice_session(link, principal)


def _refuse_phone_stream(websocket, path: str, reason: str, **fields):
    telemetry.emit("auth.failed", level="warning", stage="server", path=path,
                   client=_client_host(websocket), reason=reason, **fields)
    with contextlib.suppress(OverLimit):
        auth_failures.check(_rate_address(websocket))
    return websocket.close(code=1008)


@app.websocket(exotel.STREAM_PATH)
async def exotel_stream(websocket: WebSocket):
    """A call from an Exotel Voicebot applet. Its URL carries one of fusion's keys as Basic auth."""
    try:
        rate.check(_rate_address(websocket))
    except OverLimit:
        with contextlib.suppress(Exception):
            await websocket.close(code=1013)
        return
    header = websocket.headers.get("authorization")
    secret = exotel.basic_password(header) or bearer(header)
    principal = auth.keys.verify(secret) if secret and auth.enabled else None
    if principal is None:
        reason = ("no keys are set, so there is nothing for Exotel's URL to carry: set FUSION_ACCEPTED_KEYS"
                  if not auth.enabled else "the key in the Exotel URL wasn't accepted")
        with contextlib.suppress(Exception):
            await _refuse_phone_stream(websocket, exotel.STREAM_PATH, reason)
        return
    await websocket.accept()
    try:
        start = await exotel.read_start(websocket)
    except exotel.NotThisProvider as e:
        with contextlib.suppress(Exception):
            await _refuse_phone_stream(websocket, exotel.STREAM_PATH, str(e))
        return
    await _phone_call(exotel.ExotelLink(websocket, start, pipeline_rate=orchestrator.config.sample_rate,
                                        reply_rate=orchestrator.config.tts.sample_rate), principal)


_plivo_answered = plivo.Answered()


@app.post(plivo.ANSWER_PATH, include_in_schema=False)
async def plivo_answer(request: Request):
    """A call to a Plivo number whose answer URL points here: stream it to us. Carries no secret:
    the stream itself is signed by Plivo, and checked when it connects."""
    if not os.getenv(plivo.AUTH_TOKEN_ENV, "").strip():
        telemetry.emit("phone.not_configured", level="error", stage="server", provider="plivo",
                       hint=f"set {plivo.AUTH_TOKEN_ENV} to the Plivo account's auth token")
        return JSONResponse(status_code=503, content={"error": {
            "code": "phone_not_configured", "message": "phone calls aren't set up on this server",
            "fix": f"Set {plivo.AUTH_TOKEN_ENV} to your Plivo account's auth token where the server runs."}})
    try:
        rate.check(_rate_address(request))
    except OverLimit:
        return Response(plivo.refuse_xml("Sorry, we can't take your call right now."), media_type="application/xml")
    form = {k: str(v) for k, v in (await request.form()).items()}
    if slots.in_use >= limits.max_sessions:
        telemetry.emit("session.rejected", level="warning", stage="server", reason="server_full",
                       transport="plivo", call_sid=form.get("CallUUID"))
        return Response(plivo.refuse_xml("Sorry, all our lines are busy. Please call again in a moment."),
                        media_type="application/xml")
    telemetry.emit("phone.incoming", stage="server", provider="plivo", call_sid=form.get("CallUUID"),
                   **telemetry.content(form.get("From"), "caller"))
    _plivo_answered.add(form.get("CallUUID", ""), form.get("From", ""), form.get("To", ""),
                        _about_this_call(request, "plivo", form.get("CallUUID")))
    return Response(plivo.stream_xml(plivo.stream_url(_request_url(request))), media_type="application/xml")


@app.websocket(plivo.STREAM_PATH)
async def plivo_stream(websocket: WebSocket):
    """The call's audio, from Plivo, which signs the connection with the account's auth token."""
    secret = os.getenv(plivo.AUTH_TOKEN_ENV, "").strip()
    try:
        rate.check(_rate_address(websocket))
    except OverLimit:
        with contextlib.suppress(Exception):
            await websocket.close(code=1013)
        return
    urls = {_request_url(websocket), str(websocket.url)}
    if not plivo.valid_signature(secret, urls, websocket.headers.get("x-plivo-signature-v3-nonce"),
                                 websocket.headers.get("x-plivo-signature-v3")):
        reason = (f"{plivo.AUTH_TOKEN_ENV} isn't set" if not secret else "the Plivo signature didn't match")
        with contextlib.suppress(Exception):
            await _refuse_phone_stream(websocket, plivo.STREAM_PATH, reason,
                                       hint=f"check {plivo.AUTH_TOKEN_ENV}, and that {PUBLIC_URL_ENV} is the address Plivo calls")
        return
    await websocket.accept()
    try:
        start = await plivo.read_start(websocket)
    except plivo.NotThisProvider as e:
        with contextlib.suppress(Exception):
            await _refuse_phone_stream(websocket, plivo.STREAM_PATH, str(e))
        return
    caller, called, info = _plivo_answered.take(start.call_id)
    await _phone_call(plivo.PlivoLink(websocket, start, pipeline_rate=orchestrator.config.sample_rate,
                                      reply_rate=orchestrator.config.tts.sample_rate,
                                      caller=caller, called=called), replace(plivo.PRINCIPAL, info=info))


# ---- phone companies of the agent's own: Agent(phone=[...]), fusion_runtime.phone.provider ----

MAX_WEBHOOK_BYTES = 64 * 1024  # a call's details are a few hundred
# Calls answered and not connected yet, by the token in the stream address given for each: who is
# calling, which a stream often doesn't say. An abandoned one is dropped once there are newer ones.
_ringing: "OrderedDict[str, Tuple[str, PhoneCall]]" = OrderedDict()  # token -> (company, call)
MAX_RINGING = 1000


class _ProviderFailed(Exception):
    """The agent's own phone code raised; it's in the log."""


def _phone_provider(name: str) -> Optional[PhoneProvider]:
    return next((p for p in agent.phone if p.name == name), None) if agent is not None else None


def _connect_ringing(provider: PhoneProvider, token: Optional[str]) -> Tuple[Optional[Principal], Optional[PhoneCall]]:
    """Spend the token a call was answered with. Only one this company's webhook was given: a website
    visitor holds a session token too, and with it could claim here to be calling from any number."""
    name, call = _ringing.pop(token or "", (None, None))
    if name != provider.name:
        return None, None
    return auth.tokens.redeem(token), call


async def _ask(provider: PhoneProvider, step: str, *args):
    try:
        said = getattr(provider, step)(*args)
        return await said if inspect.isawaitable(said) else said
    except Exception as e:
        telemetry.emit("phone.provider_failed", level="error", stage="server", provider=provider.name, step=step,
                       error=describe_error(e, "server"), hint=f"{type(provider).__name__}.{step} raised this")
        raise _ProviderFailed from e


def _provider_principal(provider: PhoneProvider) -> Principal:
    return Principal(fingerprint=provider.name, name=provider.name, via=provider.name)


async def _phone_principal(provider: PhoneProvider, scope, request: PhoneRequest) -> Optional[Principal]:
    """Who this is: one of fusion's keys, as Basic or Bearer, or the company by its own signature."""
    header = scope.headers.get("authorization")
    secret = exotel.basic_password(header) or bearer(header)
    known = auth.keys.verify(secret) if secret and auth.enabled else None
    if known is not None:
        return known
    return _provider_principal(provider) if await _ask(provider, "check", request) else None


async def _webhook_request(request: Request) -> Optional[PhoneRequest]:
    """The webhook as the agent's code sees it, or None when it's too large to be one."""
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_WEBHOOK_BYTES:
            return None
    kind = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    fields, data = dict(request.query_params) if request.method == "GET" else {}, None
    if kind == "application/x-www-form-urlencoded":
        fields = dict(parse_qsl(body.decode("utf-8", "replace"), keep_blank_values=True))
    elif body and (kind == "application/json" or kind.endswith("+json")):
        with contextlib.suppress(ValueError):
            data = json.loads(body)
    return PhoneRequest(url=_request_url(request), method=request.method, headers=request.headers, fields=fields,
                        json=data, body=body, client=_rate_address(request))


def _provider_reply(provider: PhoneProvider, said) -> Response:
    if said is None:
        return Response(status_code=200)
    return Response(said, media_type=provider.media_type) if isinstance(said, str) else JSONResponse(said)


def _no_such_phone(name: str) -> JSONResponse:
    return JSONResponse(status_code=404, content={"error": {
        "code": "no_such_phone_provider", "message": f"this agent has no phone company called {name[:32]!r}",
        "fix": "Add it to the agent file: Agent(phone=[...])."}})


@app.api_route("/v1/phone/{name}", methods=["GET", "POST"], include_in_schema=False)
async def provider_webhook(name: str, request: Request):
    """A webhook from a phone company of the agent's own: check it, and have it stream the call to us."""
    provider = _phone_provider(name)
    if provider is None or not has_webhook(provider):
        return _no_such_phone(name)
    try:
        asked = await _webhook_request(request)
        if asked is None:
            return JSONResponse(status_code=413, content={"error": {"code": "too_large", "message": "too large for a webhook"}})
        try:
            rate.check(_rate_address(request))
        except OverLimit as e:
            return await _all_lines_busy(provider, asked, e.reason)
        principal = await _phone_principal(provider, request, asked)
        if principal is None:
            telemetry.emit("auth.failed", level="warning", stage="server", path=request.url.path,
                           client=_client_host(request), checked_url=urlunsplit(urlsplit(asked.url)._replace(query="")),
                           reason=f"{type(provider).__name__}.check said no, and there's no fusion key with it",
                           hint=f"check the company's secret, and that {PUBLIC_URL_ENV} is the address it calls")
            with contextlib.suppress(OverLimit):
                auth_failures.check(_rate_address(request))
            return JSONResponse(status_code=403, content={"error": {"code": "auth_failed",
                                                                    "message": f"not a request from {provider.name}"}})
        call = await _ask(provider, "ringing", asked)
        if call is None:
            return Response(status_code=200)  # news of a call, not a call
        if slots.in_use >= limits.max_sessions:
            return await _all_lines_busy(provider, asked, "server_full", call.id)
        telemetry.emit("phone.incoming", stage="server", provider=provider.name, call_sid=call.id,
                       **telemetry.content(call.caller, "caller"))
        token = auth.tokens.mint(principal, info=_about_this_call(request, provider.name, call.id)).token
        _ringing[token] = (provider.name, call)
        while len(_ringing) > MAX_RINGING:
            _ringing.popitem(last=False)
        address = urlsplit(asked.url)
        stream = urlunsplit(("wss" if address.scheme == "https" else "ws", address.netloc,
                             f"/v1/phone/{provider.name}/stream", f"token={token}", ""))
        return _provider_reply(provider, await _ask(provider, "answer", asked, stream))
    except _ProviderFailed:
        return JSONResponse(status_code=503, content={"error": {
            "code": "phone_provider_failed", "message": "this server couldn't handle the call; its log says why"}})


async def _all_lines_busy(provider: PhoneProvider, asked: PhoneRequest, reason: str, call_id: Optional[str] = None) -> Response:
    telemetry.emit("session.rejected", level="warning", stage="server", reason=reason, transport=provider.name,
                   call_sid=call_id)
    said = await _ask(provider, "busy", asked)
    return _provider_reply(provider, said) if said is not None else Response(status_code=503)


@app.websocket("/v1/phone/{name}/stream")
async def provider_stream(websocket: WebSocket, name: str):
    """A call's audio, from a phone company of the agent's own."""
    provider = _phone_provider(name)
    path = websocket.url.path
    try:
        rate.check(_rate_address(websocket))
    except OverLimit:
        with contextlib.suppress(Exception):
            await websocket.close(code=1013)
        return
    if provider is None:
        with contextlib.suppress(Exception):
            await _refuse_phone_stream(websocket, path, "this agent has no such phone company")
        return
    token = websocket.query_params.get("token")
    principal, ringing = _connect_ringing(provider, token)
    try:
        if principal is None:
            principal = await _phone_principal(provider, websocket, PhoneRequest(
                url=_request_url(websocket), headers=websocket.headers, fields=dict(websocket.query_params),
                client=_rate_address(websocket), is_stream=True))
    except _ProviderFailed:
        with contextlib.suppress(Exception):
            await websocket.close(code=1011)
        return
    if principal is None and token:
        with contextlib.suppress(Exception):
            await _refuse_phone_stream(websocket, path, "the token in the stream's address isn't valid, or was used already")
        return
    await websocket.accept()
    try:
        started = await custom.read_start(websocket, provider)
        if principal is None:  # some companies pass it on in their first message instead
            principal, ringing = _connect_ringing(provider, started.token)
        if principal is None:
            raise NotThisProvider("nothing shows who opened the stream: no token, no key, and check said no")
    except NotThisProvider as e:
        with contextlib.suppress(Exception):
            await _refuse_phone_stream(websocket, path, str(e))
        return
    # The webhook was checked, so its numbers come first
    call = replace(started, token=None, id=started.id or (ringing.id if ringing else ""),
                   caller=(ringing.caller if ringing else None) or started.caller,
                   called=(ringing.called if ringing else None) or started.called)
    await _phone_call(custom.ProviderLink(websocket, provider, call, pipeline_rate=orchestrator.config.sample_rate,
                                          reply_rate=orchestrator.config.tts.sample_rate), principal)


async def _voice_session(link: Link, principal: Principal) -> None:
    """One conversation, whatever carries it: a browser socket or a phone line (fusion_runtime.transport).

    The slot is taken and the link accepted by the caller; it's given back here, however it ends.
    """
    websocket = link.websocket
    session_id = str(uuid.uuid4())
    started = time.monotonic()
    end_reason = "client_disconnected"
    error_code = None
    trace = SessionTrace(session_id=session_id)
    before = _transferred.pop(link.call_id or "", None)  # nobody answered: the caller is back with the agent
    call = before._back_to_the_agent() if before is not None else Call(
        caller=link.caller, called=link.called, via=link.kind, provider_id=link.call_id, can_transfer=link.can_transfer,
        info=principal.info)
    _active_sessions.add(session_id)
    _live_sessions[session_id] = (principal.fingerprint, link)

    with session_scope(session_id):
        client = websocket.client
        degraded = _degraded()
        telemetry.emit("session.start", level="warning" if degraded else "info", stage="server",
                       client=f"{client.host}:{client.port}" if client else None,
                       key=principal.label, authenticated=principal.via,
                       profile=agent.profile if agent is not None else os.getenv("FUSION_CONFIG", "development"),
                       **link.describe(),
                       **({"back_from_transfer": before.id} if before is not None else {}),
                       **({"degraded": ",".join(sorted(degraded))} if degraded else {}))
        receive_task = send_task = clock_task = None
        hearing = None
        try:
            # A token is spent by the connection that used it, so without this a
            # page could never reconnect — clicking "talk" a second time would
            # fail. Handing over the next one on the socket we already trust
            # costs nothing and keeps every token single use. A page that sits
            # idle past the expiry still has to ask its backend, as it does on
            # first load.
            next_token = auth.tokens.mint(principal, info=principal.info).token if auth.enabled else None
            await link.open(session_id, trace, {
                "sample_rate": orchestrator.config.sample_rate,  # what we want from the client
                "output_sample_rate": orchestrator.config.tts.sample_rate,  # what replies arrive in
                "channels": orchestrator.config.channels,
                **({"next_token": next_token} if next_token else {}),
            })

            # Audio buffer for incoming stream
            audio_queue: asyncio.Queue = asyncio.Queue()
            barge_in = BargeInState()

            def _handle_control(msg: dict):
                """Control messages the client sends alongside the audio stream."""
                if msg.get("type") == "interrupt":
                    # A client that detects interruptions itself, and has already
                    # stopped its own playback. Cancel generation so we stop
                    # producing a reply nobody is listening to any more.
                    if barge_in.protected or not orchestrator.config.turn_detection.interruptible:
                        trace.event("barge_in.ignored", stage="barge_in", source="client",
                                    reason="protected" if barge_in.protected else "not_interruptible")
                        return
                    barge_in.fire()
                    turn = trace.responding
                    if turn is not None:
                        turn.mark("barge_in_fired")
                    trace.event("barge_in.fired", turn=turn, stage="barge_in", source="client")
                elif msg.get("type") == "playback":
                    # The client reports whether bot audio is still coming out of
                    # its speaker. Playback usually outlasts generation, and the
                    # user has to be able to interrupt until the speaker actually
                    # goes quiet.
                    playing = bool(msg.get("playing"))
                    barge_in.set_playing(playing)
                    budget.agent_playing(playing)
                    hearing.agent_playing(playing)  # a mic held back while the agent talks isn't a dead one
                    turn = trace.responding
                    if playing and turn is not None and "playback_started" not in turn.marks:
                        turn.mark("playback_started")
                    trace.event("client.playback", turn=turn, level="debug", stage="audio", playing=playing)
                else:
                    trace.event("client.unknown_message", level="debug", stage="server", message_type=msg.get("type"))

            link.controls = _handle_control
            budget = AudioBudget(limits, orchestrator.config.sample_rate)
            from fusion_runtime.engine.audio_watch import AudioWatch

            hearing = AudioWatch(limits.dead_audio_s,
                                 floor_rms=limits.phone_floor_rms if link.phone_line else 0.0,
                                 quiet_after_s=limits.dead_line_s if link.phone_line else 0.0,
                                 phone_line=link.phone_line)

            def report_audio(change):
                """The caller's audio stopped, went digitally silent, or came back: log it, tell the client."""
                if change is None:
                    return
                if change["event"] == "audio.problem":
                    trace.event("audio.problem", level=change["level"], stage="audio", problem=change["problem"],
                                seconds=change["seconds"], hint=change["message"])
                    link.event({"type": "audio_problem", "problem": change["problem"], "message": change["message"]})
                else:
                    trace.event("audio.ok", stage="audio", problem=change["problem"], lasted_s=change["lasted_s"])
                    link.event({"type": "audio_ok"})

            async def receive_audio():
                turns_seen = trace.turn_count
                while True:
                    kind, data, size = await link.receive()
                    budget.message(size)
                    if kind == "audio":
                        if trace.turn_count != turns_seen:  # a turn ended: the budget starts again
                            turns_seen = trace.turn_count
                            budget.turn_ended()
                        budget.audio(len(data), speech_s=trace.speech_s, last_speech=trace.last_speech_mono)
                        report_audio(hearing.frame(data))
                        if data:
                            await audio_queue.put(data)
                    elif kind == "control":
                        _handle_control(data)
                    else:
                        trace.event("client.bad_message", level="warning", stage="server", bytes=size)

            async def watch_the_clock():
                """A socket that opened and went quiet, or a conversation that never
                ends, holds a slot nobody else can use. Twice a second it also checks
                that caller audio is still arriving at all."""
                ticks = 0
                while True:
                    await asyncio.sleep(0.5)
                    report_audio(hearing.check())
                    ticks += 1
                    if ticks % 10 == 0:
                        expired = budget.expired()
                        if expired is not None:
                            raise expired

            async def audio_stream():
                # asyncio.Queue has no __aiter__ — wrap it
                while True:
                    chunk = await audio_queue.get()
                    yield chunk

            async def send_audio():
                if before is not None:
                    greeting, greeting_interruptible = before.transferring_to.if_no_answer, True
                else:
                    greeting = words_of(agent).fill(greeting_for(agent) or "", call.info)
                    greeting_interruptible = agent is None or agent.greeting_interruptible
                pipeline = orchestrator.run_pipeline(
                    audio_stream(),
                    agent.words.fill(agent.instructions, call.info) if agent is not None else DEFAULT_PROMPT,
                    on_event=link.event,
                    barge_in=barge_in,
                    trace=trace,
                    call=call,
                    tools=agent.tools if agent is not None else (),
                    # only when there is one, so an orchestrator written before greetings still fits
                    **({"greeting": greeting} if greeting else {}),
                    **({"greeting_interruptible": False} if greeting and not greeting_interruptible else {}),
                    **({"if_reply_fails": agent.if_reply_fails, "if_replies_keep_failing": agent.if_replies_keep_failing}
                       if agent is not None and agent.if_reply_fails else {}),
                )
                try:
                    reply_bytes_per_s = 2 * orchestrator.config.tts.sample_rate  # 16-bit mono
                    async for chunk in pipeline:
                        budget.agent_spoke(len(chunk) / reply_bytes_per_s)
                        await link.send_audio(chunk)
                finally:
                    # Close the pipeline now (not whenever it gets garbage collected), so its
                    # tasks, per-session VAD models and decode threads are released.
                    await pipeline.aclose()

            # Whichever side ends first ends the session. Waiting on the sender alone
            # left sessions running forever after a disconnect: the pipeline kept
            # waiting for audio that would never come.
            receive_task = asyncio.create_task(receive_audio())
            send_task = asyncio.create_task(send_audio())
            clock_task = asyncio.create_task(watch_the_clock())
            done, _ = await asyncio.wait({receive_task, send_task, clock_task},
                                         return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                exc = task.exception()
                if exc is not None and not link.gone(exc):
                    raise exc
            if call.ended:
                end_reason = "agent_ended"
                if call.transferring_to is not None:
                    end_reason = "transferred"
                    _pass_on(call)  # before the line closes: the provider asks what's next at once
                await link.hang_up()

        except BadAudioFormat as e:
            end_reason, error_code = "bad_audio_format", "bad_audio_format"
            telemetry.emit("session.bad_audio", level="warning", stage="audio", key=principal.label, detail=str(e))
            await link.fail({"type": "error", "code": "bad_audio_format", "message": str(e), "retryable": False},
                            1003)  # unsupported data
        except OverLimit as e:
            end_reason, error_code = e.reason, e.reason
            telemetry.emit("session.limited", level="warning", stage="server", reason=e.reason,
                           key=principal.label, detail=str(e))
            await link.fail({"type": "error", "code": e.reason, "message": str(e), "retryable": True}, e.close_code)
        except Exception as e:
            if link.gone(e):
                end_reason = "client_disconnected"
            else:
                end_reason = "error"
                info = describe_error(e)
                error_code = info.code
                if not getattr(e, "fusion_reported", False):  # pipeline errors are already logged and counted
                    telemetry.emit("session.error", level="error", stage="server", error=info)
                current = trace.responding or trace.listening
                await link.fail({"type": "error", "session_id": session_id,
                                 # the turn that failed last, when a run of failed turns ended the call
                                 "turn_id": getattr(e, "fusion_turn_id", None) or (current.turn_id if current else None),
                                 "conversation_continues": False,
                                 **info.for_client()}, 1011)
        finally:
            for task in (send_task, receive_task, clock_task):
                if task is not None and not task.done():
                    task.cancel()
                    with contextlib.suppress(BaseException):
                        await task
            trace.finish()
            slots.give_back(principal.label)
            _live_sessions.pop(session_id, None)
            _active_sessions.discard(session_id)
            heard = {}
            if hearing is not None:
                heard["peak_rms"] = round(hearing.peak_rms)  # the call's loudest moment from the caller
                if link.phone_line:
                    heard["heard_caller"] = hearing.heard_caller  # False: never above the line's floor
            telemetry.emit("session.end", stage="server", reason=end_reason, error_code=error_code,
                           duration_s=round(time.monotonic() - started, 2), turns=trace.turn_count, **heard)
            if (link.phone_line and hearing is not None and not hearing.heard_caller
                    and time.monotonic() - started >= limits.dead_line_s):  # a call hung up at once says nothing
                telemetry.emit("phone.never_heard_caller", level="warning", stage="audio",
                               peak_rms=round(hearing.peak_rms), floor_rms=limits.phone_floor_rms,
                               hint="nothing from the caller ever rose above the line's floor: a dead audio "
                                    "path, a muted phone, or a floor set too high (FUSION_PHONE_FLOOR_RMS)")


# ============ Metrics Endpoints ============

@app.get("/metrics")
async def metrics(principal: Principal = Depends(require_key)):
    """Prometheus metrics: latency histograms, turns, errors, sessions, event-loop lag, memory, CPU."""
    return Response(telemetry.metrics.render(), media_type=telemetry.metrics.content_type)


# ============ Main ============

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "fusion_runtime.server:app",
        host="0.0.0.0",
        port=8000,
        workers=1,  # Single worker - scaling via container replication
        loop="uvloop",
        ws_per_message_deflate=False,  # see cli/up.py: compressing audio blocked the event loop
    )
