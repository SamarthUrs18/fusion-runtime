"""OpenAI-compatible HTTP LLMs: the runtime, keys from the environment only, profiles, CLI and doctor."""
import asyncio
import json
import os

import httpx
import pytest
from fusion_runtime.catalog import entries_for_profile
from fusion_runtime.cli import _checks
from fusion_runtime.cli._checks import FAIL, INFO, OK, WARN
from fusion_runtime.cli.app import app
from fusion_runtime.config import (
    DEVELOPMENT_CONFIG,
    HYBRID_CONFIG,
    LLMConfig,
    load_profile,
    with_env_overrides,
)
from fusion_runtime.contract import (
    AuthFailed,
    InvalidRequest,
    LLMRequest,
    Message,
    ModelNotFound,
    ModelSpec,
    Overloaded,
    RateLimited,
    RuntimeFailure,
)
from fusion_runtime.resolver import resolve_stage_config
from fusion_runtime.runtimes.openai_http.llm import OpenAIHTTPLLM, probe_endpoint
from fusion_runtime.testing.conformance import assert_conforms, check_runtime
from typer.testing import CliRunner

URL = "http://llm.test/v1"
LLM_ENV = ("FUSION_LLM_URL", "FUSION_LLM_MODEL", "FUSION_LLM_API_KEY_ENV")


class FakeServer:
    """An OpenAI-compatible server in memory: /models and streaming /chat/completions."""

    def __init__(self, words=("We", " open", " at", " nine."), step_s=0.005, key=None, status=200, models=("m",)):
        self.words, self.step_s, self.key, self.status, self.models = list(words), step_s, key, status, models
        self.bodies = []
        self.auth_headers = []
        self.refuses = {}  # setting: what the server says when it's sent

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.auth_headers.append(request.headers.get("authorization"))
        if self.key and request.headers.get("authorization") != f"Bearer {self.key}":
            return httpx.Response(401, json={"error": {"message": "invalid api key"}})
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": m} for m in self.models]})
        if self.status != 200:
            headers = {"retry-after": "2"} if self.status == 429 else {}
            return httpx.Response(self.status, json={"error": {"message": "nope"}}, headers=headers)
        body = json.loads(request.content)
        self.bodies.append(body)
        for setting, message in self.refuses.items():
            if setting in body:
                return httpx.Response(400, json={"error": {"message": message, "code": "unsupported_parameter"}})
        words = self.words[: body.get("max_tokens") or len(self.words)]
        step_s = self.step_s

        async def events():
            for word in words:
                await asyncio.sleep(step_s)
                yield f"data: {json.dumps({'choices': [{'delta': {'content': word}, 'finish_reason': None}]})}\n\n".encode()
            yield f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}]})}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=events())

    @property
    def transport(self):
        return httpx.MockTransport(self.handler)


def runtime(server: FakeServer, **options) -> OpenAIHTTPLLM:
    rt = OpenAIHTTPLLM(ModelSpec(stage="llm", runtime="openai_http", model=URL, options={"model_name": "m", **options}))
    rt.transport = server.transport
    return rt


def request(**kw):
    return LLMRequest(messages=[Message("system", "be brief"), Message("user", "hours?")], **kw)


@pytest.fixture(autouse=True)
def clean_llm_env(monkeypatch):
    for name in LLM_ENV + ("TEST_LLM_KEY",):
        monkeypatch.delenv(name, raising=False)


# ---- runtime -------------------------------------------------------------------------------

async def test_runtime_passes_the_conformance_kit():
    assert_conforms(await check_runtime(runtime(FakeServer(words=["w"] * 200, step_s=0.01))))


async def test_streams_text_and_sends_the_request_as_given():
    server = FakeServer()
    rt = runtime(server)
    await rt.load()
    chunks = [c async for c in rt.generate(request(max_tokens=3, stop=("\n",)))]
    assert "".join(c.text for c in chunks) == "We open at"
    assert chunks[-1].finish_reason == "stop"
    body = server.bodies[0]
    assert body["model"] == "m" and body["stream"] is True and body["stop"] == ["\n"]
    assert body["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hours?"}]
    assert server.auth_headers[-1] is None  # no key configured: none sent
    assert rt.capabilities.decodes_on_demand is False
    await rt.close()


REASONING_MODEL = {  # OpenAI's own words
    "max_tokens": "Unsupported parameter: 'max_tokens' is not supported with this model. "
                  "Use 'max_completion_tokens' instead.",
    "temperature": "Unsupported value: 'temperature' does not support 0.7 with this model. "
                   "Only the default (1) value is supported.",
    "top_p": "Unsupported parameter: 'top_p' is not supported with this model."}


@pytest.mark.parametrize("warmup", [False, True])
async def test_a_model_that_refuses_a_setting_is_asked_again_without_it(warmup):
    server = FakeServer()
    server.refuses = REASONING_MODEL
    rt = runtime(server, warmup=warmup)
    await rt.load()
    assert "".join([c.text async for c in rt.generate(request(max_tokens=50))]) == "We open at nine."
    answered = server.bodies[-1]
    assert answered["max_completion_tokens"] == 50 and not set(REASONING_MODEL) & set(answered)
    asked = len(server.bodies)
    assert [c async for c in rt.generate(request())]  # it remembers: one request
    assert len(server.bodies) == asked + 1


async def test_calls_at_once_all_get_past_a_refused_setting():
    server = FakeServer()
    server.refuses = REASONING_MODEL
    rt = runtime(server)
    await rt.load()

    async def reply():
        return "".join([c.text async for c in rt.generate(request())])

    assert await asyncio.gather(*(reply() for _ in range(5))) == ["We open at nine."] * 5


async def test_other_refusals_are_reported_not_retried():
    server = FakeServer()
    server.refuses = {"max_tokens": "max_tokens is too large: 9000. This model takes at most 4096."}
    rt = runtime(server)
    await rt.load()
    with pytest.raises(InvalidRequest, match="too large"):
        [c async for c in rt.generate(request(max_tokens=9000))]
    assert len(server.bodies) == 1


async def test_extra_body_can_leave_out_a_setting_or_bring_its_own_limit():
    server = FakeServer()
    rt = runtime(server, extra_body={"temperature": None, "max_completion_tokens": 700, "reasoning_effort": "low"})
    await rt.load()
    [c async for c in rt.generate(request(max_tokens=50))]
    body = server.bodies[0]
    assert "temperature" not in body and "max_tokens" not in body
    assert body["max_completion_tokens"] == 700 and body["reasoning_effort"] == "low" and "top_p" in body


async def test_key_comes_from_the_named_environment_variable(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test-123")
    server = FakeServer(key="sk-test-123")
    rt = runtime(server, api_key_env="TEST_LLM_KEY")
    await rt.load()
    assert "".join([c.text async for c in rt.generate(request())]) == "We open at nine."
    await rt.close()


async def test_missing_or_wrong_key_fails_at_load():
    with pytest.raises(AuthFailed, match="TEST_LLM_KEY"):
        await runtime(FakeServer(), api_key_env="TEST_LLM_KEY").load()


async def test_rejected_key_fails_at_load(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "wrong")
    with pytest.raises(AuthFailed, match="rejected the API key"):
        await runtime(FakeServer(key="right"), api_key_env="TEST_LLM_KEY").load()


async def test_model_name_is_required():
    with pytest.raises(InvalidRequest, match="model_name"):
        await OpenAIHTTPLLM(ModelSpec(stage="llm", runtime="openai_http", model=URL)).load()


async def test_unreachable_server_fails_at_load_with_a_hint():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    rt = runtime(FakeServer())
    rt.transport = httpx.MockTransport(refuse)
    with pytest.raises(RuntimeFailure, match="is the server running"):
        await rt.load()


@pytest.mark.parametrize("status, error", [(404, ModelNotFound), (429, RateLimited), (503, Overloaded),
                                           (400, InvalidRequest), (500, RuntimeFailure)])
async def test_http_errors_become_contract_errors(status, error):
    rt = runtime(FakeServer(status=status))
    await rt.load()
    with pytest.raises(error) as caught:
        async for _ in rt.generate(request()):
            pass
    if status == 429:
        assert caught.value.retry_after_s == 2
    await rt.close()


async def test_probe_reports_models_and_never_the_key(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-secret")
    report = await probe_endpoint(URL, "TEST_LLM_KEY", transport=FakeServer(key="sk-secret", models=("a", "b")).transport)
    assert report.reachable and report.auth_ok and report.models == ["a", "b"]
    assert report.lists("a") is True and report.lists("z") is False
    assert "sk-secret" not in repr(report)


# ---- config ----------------------------------------------------------------------------------

def test_keys_are_refused_in_config():
    with pytest.raises(ValueError, match="api_key_env"):
        LLMConfig(api_key="sk-live-123")


def test_hybrid_profile_reads_the_key_from_the_environment():
    resolved = resolve_stage_config("llm", HYBRID_CONFIG.llm)
    assert resolved.spec.runtime == "openai_http"
    assert resolved.spec.options["api_key_env"] == "OPENAI_API_KEY" and "api_key" not in resolved.spec.options
    assert "llm" not in {e.stage for e in entries_for_profile(HYBRID_CONFIG)}


def test_env_overrides_point_any_profile_at_an_endpoint():
    config = with_env_overrides(DEVELOPMENT_CONFIG, {"FUSION_LLM_URL": "http://localhost:8080/v1",
                                                     "FUSION_LLM_MODEL": "llama", "FUSION_LLM_API_KEY_ENV": "GROQ_KEY"})
    spec = resolve_stage_config("llm", config.llm).spec
    assert (spec.runtime, spec.model, spec.options["model_name"], spec.options["api_key_env"]) == (
        "openai_http", "http://localhost:8080/v1", "llama", "GROQ_KEY")
    assert DEVELOPMENT_CONFIG.llm.provider.value == "llama_cpp"  # the profile itself is untouched
    assert "llm" not in {e.stage for e in entries_for_profile(config)}


def test_env_url_without_a_model_name_is_explained():
    with pytest.raises(ValueError, match="FUSION_LLM_MODEL"):
        load_profile("development", {"FUSION_LLM_URL": "http://localhost:8080/v1"})
    with pytest.raises(ValueError, match="unknown profile"):
        load_profile("staging", {})


def test_config_can_name_a_runtime_and_any_model_reference():
    config = LLMConfig(runtime="openai_http", model="http://localhost:9000/v1", options={"model_name": "x"})
    spec = resolve_stage_config("llm", config).spec
    assert (spec.runtime, spec.options["model_name"]) == ("openai_http", "x")
    plugin = resolve_stage_config("llm", LLMConfig(runtime="my_pkg.llm:Engine", model="engine://local"))
    assert (plugin.source, plugin.spec.model) == ("plugin", "engine://local")


# ---- frun up / doctor -------------------------------------------------------------------------------

cli = CliRunner()


def test_up_refuses_a_missing_key_before_starting(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("fusion_runtime.cli.up._serve", lambda *a, **k: pytest.fail("server must not start"))
    monkeypatch.setattr("fusion_runtime.cli._checks.missing_models", lambda *a, **k: [])
    result = cli.invoke(app, ["up", "--config", "hybrid"])
    assert result.exit_code == 1 and "export OPENAI_API_KEY" in result.output


def test_up_llm_flags_set_the_endpoint_for_the_server(monkeypatch):
    for name in LLM_ENV:
        monkeypatch.setenv(name, "")  # restored after the test
    monkeypatch.delenv("FUSION_CONFIG", raising=False)
    calls = []
    monkeypatch.setattr("fusion_runtime.cli.up._serve", lambda *a, **k: calls.append(k))
    monkeypatch.setattr("fusion_runtime.cli._checks.missing_models", lambda *a, **k: [])
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    result = cli.invoke(app, ["up", "--llm-url", "http://localhost:8080/v1", "--llm-model", "qwen-local"])
    assert result.exit_code == 0, result.output
    assert calls and os.environ["FUSION_LLM_URL"] == "http://localhost:8080/v1"
    assert "LLM: qwen-local at http://localhost:8080/v1" in result.output


def test_up_turn_flags_reach_the_server(monkeypatch):
    for name in LLM_ENV + ("FUSION_TURN_DETECTOR", "FUSION_TURN_WAIT_MS", "FUSION_INTERRUPT_AFTER_MS"):
        monkeypatch.setenv(name, "")
    monkeypatch.delenv("FUSION_CONFIG", raising=False)
    monkeypatch.setattr("fusion_runtime.cli.up._serve", lambda *a, **k: None)
    monkeypatch.setattr("fusion_runtime.cli._checks.missing_models", lambda *a, **k: [])
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    result = cli.invoke(app, ["up", "--turn-wait-ms", "1200", "--turn-detector", "my_pkg.turns:Model",
                              "--interrupt-after-ms", "450"])
    assert result.exit_code == 0, result.output
    assert os.environ["FUSION_TURN_WAIT_MS"] == "1200" and os.environ["FUSION_TURN_DETECTOR"] == "my_pkg.turns:Model"
    assert os.environ["FUSION_INTERRUPT_AFTER_MS"] == "450"
    assert "agent answers after 1200 ms of silence" in result.output and "talking over it for 450 ms interrupts" in result.output


def test_up_url_without_model_is_an_error(monkeypatch):
    monkeypatch.setenv("FUSION_LLM_URL", "")
    result = cli.invoke(app, ["up", "--llm-url", "http://localhost:8080/v1"])
    assert result.exit_code == 1 and "FUSION_LLM_MODEL" in result.output


def _fake_probe(monkeypatch, **report):
    from fusion_runtime.runtimes.openai_http import llm as http_llm

    async def probe(url, api_key_env=None, timeout_s=5.0, transport=None):
        return http_llm.EndpointReport(url=url, **report)

    monkeypatch.setattr(http_llm, "probe_endpoint", probe)


def test_doctor_without_hybrid_key_is_informational_and_offline(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _fake_probe(monkeypatch, reachable=False)  # must not be consulted
    results = _checks.check_llm_endpoint()
    assert [r.status for r in results] == [INFO, INFO]


def test_doctor_checks_a_configured_endpoint(monkeypatch):
    monkeypatch.setenv("FUSION_LLM_URL", "http://localhost:8080/v1")
    monkeypatch.setenv("FUSION_LLM_MODEL", "qwen-local")
    _fake_probe(monkeypatch, reachable=True, auth_ok=True, models=["other"])
    statuses = {r.message: r.status for r in _checks.check_llm_endpoint()}
    assert statuses["http://localhost:8080/v1 is reachable"] == OK
    assert any(s == WARN and "isn't in the endpoint's model list" in m for m, s in statuses.items())


def test_doctor_fails_an_unreachable_configured_endpoint(monkeypatch):
    monkeypatch.setenv("FUSION_LLM_URL", "http://localhost:8080/v1")
    monkeypatch.setenv("FUSION_LLM_MODEL", "qwen-local")
    _fake_probe(monkeypatch, reachable=False, error=RuntimeFailure("can't reach it; is the server running?"))
    assert _checks.check_llm_endpoint()[-1].status == FAIL


# ---- warm-up -----------------------------------------------------------------------------

async def test_a_model_server_is_warmed_while_loading():
    """SGLang compiled on its first request (70 s on a 4090), so the first caller timed out."""
    from fusion_runtime.telemetry import telemetry
    from fusion_runtime.telemetry.sinks import ListSink

    sink = ListSink()
    telemetry.add_sink(sink)
    try:
        server = FakeServer()
        rt = runtime(server, warmup=True)
        await rt.load()
        await rt.close()
    finally:
        telemetry.remove_sink(sink)
    warm = server.bodies[0]
    assert warm["max_tokens"] == 1 and warm["messages"] == [{"role": "user", "content": "Hi"}]
    # sampled like a call: a greedy warm-up left SGLang's sampling kernel for the first caller to build
    assert warm["temperature"] > 0 and 0 < warm["top_p"] < 1
    assert [e.name for e in sink.events if e.name.startswith("llm.warm")] == ["llm.warmed"]


async def test_no_warm_up_unless_asked():
    server = FakeServer()
    rt = runtime(server)
    await rt.load()
    await rt.close()
    assert server.bodies == []  # a bare URL may be a paid API: nothing sent until a caller speaks


async def test_a_failed_warm_up_is_reported_and_loading_carries_on():
    from fusion_runtime.telemetry import telemetry
    from fusion_runtime.telemetry.sinks import ListSink

    class SlowWarmup(FakeServer):
        def handler(self, request):
            if request.url.path.endswith("/chat/completions"):
                raise httpx.ReadTimeout("timed out", request=request)
            return super().handler(request)

    sink = ListSink()
    telemetry.add_sink(sink)
    try:
        rt = runtime(SlowWarmup(), warmup=True, warmup_timeout_s=1)
        await rt.load()
        assert rt.health().ok
        await rt.close()
    finally:
        telemetry.remove_sink(sink)
    failed = [e for e in sink.events if e.name == "llm.warmup_failed"]
    assert failed and failed[0].level == "warning" and "raise warmup_timeout_s" in failed[0].attrs["hint"]


def test_served_models_warm_by_default_and_urls_do_not():
    from fusion_runtime.agent import LLM, Agent

    served = resolve_stage_config("llm", Agent(llm=LLM("vllm:hf:org/model")).config({}).llm)
    assert served.spec.options["warmup"] is True
    url = resolve_stage_config("llm", Agent(llm=LLM(URL, model_name="m")).config({}).llm)
    assert "warmup" not in url.spec.options
    off = resolve_stage_config("llm", Agent(llm=LLM("sglang:hf:org/model", warmup=False)).config({}).llm)
    assert off.spec.options["warmup"] is False
    moved = Agent(llm=LLM("vllm:hf:org/model")).config({"FUSION_LLM_URL": "http://gpu:8002/v1"}).llm
    assert moved.options.get("warmup") is True  # still a model server, just elsewhere


def test_the_warm_up_samples_like_a_call_does():
    """The core's warm-up can't import fusion-runtime's config, so its sampling is a copy: keep it equal."""
    from fusion_runtime.config import LLMConfig

    from fusion_runtime_core.runtimes.openai_http.llm import WARMUP_TEMPERATURE, WARMUP_TOP_P

    assert (LLMConfig.model_fields["temperature"].default,
                                                  LLMConfig.model_fields["top_p"].default) == (WARMUP_TEMPERATURE, WARMUP_TOP_P)


# ---- a tool call the model garbled -----------------------------------------------------------------

class Garbles(FakeServer):
    """vLLM with a model that says it will look, then writes a call nobody can read: the server leaves it out."""

    def __init__(self, left_out=5, counts=True, per_piece=1, again="my_order", **kw):
        super().__init__(words=["Let", " me", " check", "."], **kw)
        self.left_out, self.counts, self.per_piece, self.again = left_out, counts, per_piece, again

    def handler(self, request):
        if request.url.path == "/tokenize":
            text = json.loads(request.content)["prompt"]
            return httpx.Response(200, json={"count": len(text.split()) + text.count(".")}) if self.counts else httpx.Response(404)
        if not request.url.path.endswith("/chat/completions") or json.loads(request.content).get("max_tokens") == 1:
            return super().handler(request)
        body = json.loads(request.content)
        self.bodies.append(body)
        if body.get("tool_choice") == "required":
            if self.again is None:
                return httpx.Response(500, json={"error": {"message": "no"}})
            deltas = [{"tool_calls": [{"index": 0, "id": "c9", "function": {"name": self.again, "arguments": "{}"}}]}]
            finish, wrote = "tool_calls", 12
        else:
            pieces = ["".join(self.words[i:i + self.per_piece]) for i in range(0, len(self.words), self.per_piece)]
            deltas, finish, wrote = [{"content": piece} for piece in pieces], "stop", len(self.words) + 1 + self.left_out
        events = [{"choices": [{"delta": d, "finish_reason": None}]} for d in deltas]
        events.append({"choices": [{"delta": {}, "finish_reason": finish}]})
        if body.get("stream_options"):
            events.append({"choices": [], "usage": {"completion_tokens": wrote}})
        return httpx.Response(200, content="".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n")


async def answer(server, tools=True, **options):
    from fusion_runtime_core import tool

    @tool
    def my_order() -> str:
        """Look up the caller's order."""

    rt = runtime(server, **{"warmup": True, **options})
    await rt.load()
    server.bodies.clear()
    chunks = [c async for c in rt.generate(request(tools=(my_order.spec,) if tools else ()))]
    await rt.close()
    assert [bool(c.finish_reason) for c in chunks].count(True) == 1 and chunks[-1].finish_reason
    return "".join(c.text for c in chunks), [c.name for c in chunks[-1].tool_calls], chunks[-1].finish_reason


async def test_a_garbled_tool_call_is_asked_for_again():
    """1 Jan, a 7B on a pod: "let's check your latest order first", then silence until the caller spoke."""
    server = Garbles()
    assert await answer(server) == ("Let me check.", ["my_order"], "tool_calls")
    first, again = server.bodies
    assert first["tool_choice"] == "auto" and again["tool_choice"] == "required"
    assert again["messages"][-1] == {"role": "assistant", "content": "Let me check."}


@pytest.mark.parametrize("server", [Garbles(left_out=0), Garbles(left_out=0, per_piece=4), Garbles(counts=False)],
                         ids=["an ordinary reply", "several tokens in a piece", "a server that doesn't count"])
async def test_a_reply_that_only_might_have_lost_a_call_is_left_alone(server):
    assert await answer(server) == ("Let me check.", [], "stop") and len(server.bodies) == 1


async def test_when_asking_again_fails_the_reply_stands():
    assert await answer(Garbles(again=None)) == ("Let me check.", [], "stop")


@pytest.mark.parametrize("given", [{"tools": False}, {"warmup": False}])
async def test_nothing_extra_is_asked_without_tools_or_of_a_hosted_api(given):
    server = Garbles()
    await answer(server, **given)
    assert len(server.bodies) == 1 and "stream_options" not in server.bodies[0]
