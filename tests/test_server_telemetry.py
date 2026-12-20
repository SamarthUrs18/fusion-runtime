"""Server observability: sessions always end (and say why), real errors reach the client with a
code and a fix, and /metrics and /health work. Uses a fake orchestrator, so no models load."""
import time

import fusion_runtime.server as server
import pytest
from fastapi.testclient import TestClient
from fusion_runtime.contract import AuthFailed
from fusion_runtime.telemetry import ListSink, telemetry


class FakeOrchestrator:
    fail_with = None  # exception to raise after the first audio arrives

    def __init__(self, config):
        self.config = config
        self.ready = True

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def run_pipeline(self, audio_stream, system_prompt, on_event=None, barge_in=None, trace=None, tools=(), call=None):
        async for chunk in audio_stream:
            trace.audio_received(len(chunk))
            if FakeOrchestrator.fail_with is not None:
                raise FakeOrchestrator.fail_with
            yield b"\x00\x00" * 160


@pytest.fixture
def events(monkeypatch):
    monkeypatch.setenv("FUSION_LOG_FORMAT", "off")
    monkeypatch.setattr(server, "PipelineOrchestrator", FakeOrchestrator)
    FakeOrchestrator.fail_with = None
    sink = ListSink()
    telemetry.add_sink(sink)
    yield sink
    telemetry.remove_sink(sink)


def wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_disconnect_ends_the_session(events):
    """Waiting only on the sender left sessions running forever after the client left."""
    with TestClient(server.app, client=("127.0.0.1", 50000)) as client:
        with client.websocket_connect("/v1/voice/ws") as ws:
            config = ws.receive_json()
            ws.send_bytes(b"\x00\x00" * 320)
            ws.receive_bytes()
        assert wait_for(lambda: events.named("session.end")), "session never ended after the client disconnected"
        end = events.named("session.end")[0]
        assert end.attrs["reason"] == "client_disconnected"
        assert end.session_id == config["session_id"]
        assert end.attrs["duration_s"] >= 0
        assert server._active_sessions == set()


def test_pipeline_error_reaches_client_with_code_and_fix(events):
    FakeOrchestrator.fail_with = AuthFailed("401 bad key sk-abcdefghijklmnop1234")
    with TestClient(server.app, client=("127.0.0.1", 50000)) as client:
        with client.websocket_connect("/v1/voice/ws") as ws:
            ws.receive_json()
            ws.send_bytes(b"\x00\x00" * 320)
            error = ws.receive_json()
        assert error["type"] == "error"
        assert error["code"] == "auth_failed"
        assert "Check the API key" in error["fix"]
        assert "sk-abc" not in error["message"], "secrets must not reach the client"
        assert "stack" not in error
        assert wait_for(lambda: events.named("session.end"))
        assert events.named("session.end")[0].attrs["reason"] == "error"
        assert events.named("session.error")[0].error.code == "auth_failed"


def test_runtime_errors_are_no_longer_swallowed_as_disconnects(events):
    FakeOrchestrator.fail_with = RuntimeError("decode failed: CUDA error")
    with TestClient(server.app, client=("127.0.0.1", 50000)) as client:
        with client.websocket_connect("/v1/voice/ws") as ws:
            ws.receive_json()
            ws.send_bytes(b"\x00\x00" * 320)
            error = ws.receive_json()
        assert error["type"] == "error" and error["code"] == "internal_error"
        assert wait_for(lambda: events.named("session.end"))
        assert events.named("session.end")[0].attrs["reason"] == "error"


def test_session_start_and_server_lifecycle_events(events):
    with TestClient(server.app, client=("127.0.0.1", 50000)) as client:
        with client.websocket_connect("/v1/voice/ws") as ws:
            ws.receive_json()
        assert wait_for(lambda: events.named("session.end"))
    names = [e.name for e in events.events]
    assert "server.start" in names and "server.ready" in names and "session.start" in names
    assert "server.stop" in names


def test_metrics_endpoint_is_prometheus_text(events):
    with TestClient(server.app, client=("127.0.0.1", 50000)) as client:
        response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "fusion_sessions_active" in response.text
    assert "fusion_turn_response_seconds_bucket" in response.text
    assert "process_resident_memory_bytes" in response.text


def test_health_reports_version_uptime_and_sessions(events):
    with TestClient(server.app, client=("127.0.0.1", 50000)) as client:
        body = client.get("/health").json()
    assert body["status"] == "healthy"
    assert body["version"] and body["uptime_s"] >= 0 and body["active_sessions"] == 0


class TalkingOrchestrator(FakeOrchestrator):
    """A pipeline that reports one finished turn, the way the real one does."""

    async def run_pipeline(self, audio_stream, system_prompt, on_event=None, barge_in=None, trace=None, tools=(), call=None):
        if trace.on_turn_trace is None:  # the real pipeline wires traces to on_event this way
            trace.on_turn_trace = lambda turn_trace: on_event({"type": "turn.trace", **turn_trace})
        async for chunk in audio_stream:
            trace.audio_received(len(chunk))
        turn = trace.start_responding()
        on_event({"type": "transcript", "text": "I want to check my order.", "is_final": True})
        on_event({"type": "response", "text": "Sure, what is the order number?", "is_final": True})
        yield b"\x00\x00" * 160
        trace.end_turn(turn, "completed")  # sends the turn trace through on_event


def test_chat_returns_what_was_said_with_each_turn_s_metrics(monkeypatch):
    import base64

    # the app's startup builds the orchestrator, so replace the class it builds
    monkeypatch.setattr(server, "PipelineOrchestrator", TalkingOrchestrator)
    monkeypatch.setenv("FUSION_LOG_FORMAT", "off")
    with TestClient(server.app, client=("127.0.0.1", 50000)) as client:
        response = client.post("/v1/voice/chat", json={"audio_base64": base64.b64encode(b"\x00\x00" * 8000).decode()})
    assert response.status_code == 200
    body = response.json()
    assert body["transcript"] == "I want to check my order."
    assert body["response_text"] == "Sure, what is the order number?"
    assert base64.b64decode(body["audio_base64"])
    assert len(body["turns"]) == 1
    turn = body["turns"][0]
    assert turn["user"] == "I want to check my order." and turn["agent"] == "Sure, what is the order number?"
    assert turn["outcome"] == "completed" and turn["metrics"]["outcome"] == "completed"


def test_a_turn_discarded_as_the_agents_own_echo_is_not_reported_as_an_exchange():
    turns = []
    collect = server._collect_turns(turns)
    collect({"type": "transcript", "text": "the agent's own words", "is_final": True})
    collect({"type": "echo_discarded", "text": "the agent's own words"})
    collect({"type": "turn.trace", "summary": {"outcome": "echo_discarded"}})
    collect({"type": "transcript", "text": "a real question", "is_final": True})
    collect({"type": "response", "text": "a real answer", "is_final": True})
    collect({"type": "turn.trace", "summary": {"outcome": "completed", "ttfa_ms": 900}})
    assert [(t.user, t.agent) for t in turns] == [("a real question", "a real answer")]
    assert turns[0].metrics["ttfa_ms"] == 900


def test_health_names_the_server_the_llm_is_on():
    """Pod test, 13 Oct: /health said llama_cpp, the config's default provider, for a model on vLLM."""
    from types import SimpleNamespace

    from fusion_runtime.config import PipelineConfig

    on_vllm = SimpleNamespace(config=PipelineConfig(),
                              resolved_models={"llm": SimpleNamespace(metadata={"served_by": "vllm"})})
    assert server._llm_label(on_vllm) == "vllm"
    in_process = SimpleNamespace(config=PipelineConfig(), resolved_models={})
    assert server._llm_label(in_process) == PipelineConfig().llm.provider.value


# ---- one failed turn doesn't end the call -----------------------------------------------------

def _hello() -> bytes:
    import wave
    from pathlib import Path

    with wave.open(str(Path(__file__).parent / "fixtures" / "hello.wav")) as w:
        return w.readframes(w.getnframes())


def _fails_once_engine(always: bool = False):
    """The real engine, with fake speech, whose brain fails on the first turn only (or every turn)."""
    from fusion_runtime_core import BrainLLM, VoiceEngine
    from fusion_runtime_core.testing.fakes import FakeSTTRuntime, FakeTTSRuntime, fake_spec

    asked = []

    async def brain(messages):
        asked.append(messages[-1].content)
        if always or len(asked) == 1:
            raise RuntimeError("model API timed out")
        yield "Here you go."

    class Engine(VoiceEngine):
        def __init__(self, config):  # what the server builds from its PipelineConfig
            super().__init__(config, stt=FakeSTTRuntime(fake_spec("stt", step_s=0)), llm=BrainLLM(brain),
                             tts=FakeTTSRuntime(fake_spec("tts", step_s=0, voices=(config.tts.voice,))))

    return Engine, asked


def test_one_failed_turn_keeps_the_browser_session_open(monkeypatch, events):
    import json

    engine, asked = _fails_once_engine()
    monkeypatch.setattr(server, "PipelineOrchestrator", engine)
    turn = _hello() + b"\x00\x00" * 24000  # 1.7 s of speech, 1.5 s of silence
    with TestClient(server.app, client=("127.0.0.1", 50000)) as client:
        with client.websocket_connect("/v1/voice/ws") as ws:
            ws.receive_json()
            for i in range(0, len(turn), 640):
                ws.send_bytes(turn[i:i + 640])
            error = None
            while error is None:
                message = ws.receive()
                if message.get("text") and json.loads(message["text"]).get("type") == "error":
                    error = json.loads(message["text"])
            assert error["type"] == "error" and error["conversation_continues"] is True
            assert error["code"] == "internal_error" and error["turn_id"]
            for i in range(0, len(turn), 640):  # the same socket: ask again
                ws.send_bytes(turn[i:i + 640])
            while not ws.receive().get("bytes"):
                pass  # the second turn is answered out loud
        assert len(asked) == 2
        assert wait_for(lambda: events.named("session.end"))
        assert events.named("session.end")[0].attrs["reason"] == "client_disconnected"


def test_the_error_that_ends_the_call_names_the_turn_that_failed(monkeypatch):
    """7 Dec 2026: after three failed turns the closing error had no turn_id, and that turn was
    logged as "unfinished" instead of failed."""
    import json

    engine, asked = _fails_once_engine(always=True)
    monkeypatch.setattr(server, "PipelineOrchestrator", engine)
    turn = _hello() + b"\x00\x00" * 24000
    errors = []
    with TestClient(server.app, client=("127.0.0.1", 50000)) as client, client.websocket_connect("/v1/voice/ws") as ws:
        ws.receive_json()
        while len(errors) < 3:
            for i in range(0, len(turn), 640):
                ws.send_bytes(turn[i:i + 640])
            while True:
                message = ws.receive()
                if message.get("text") and json.loads(message["text"]).get("type") == "error":
                    errors.append(json.loads(message["text"]))
                    break
    assert [e["conversation_continues"] for e in errors] == [True, True, False]
    assert [e["turn_id"] for e in errors] == ["t1", "t2", "t3"]


def test_the_log_names_the_llm_an_environment_variable_put_in_place(monkeypatch):
    """With FUSION_LLM_URL set, agent.loaded named the agent file's model, as if it hadn't taken."""
    from pathlib import Path

    from fusion_runtime.agent import load_agent

    example = Path(__file__).parents[1] / "examples" / "agent.py"
    monkeypatch.delenv("FUSION_LLM_URL", raising=False)
    monkeypatch.delenv("FUSION_LLM_MODEL", raising=False)
    agent = load_agent(example)
    plain = server._described_with_overrides(agent, agent.config())
    assert plain["llm"] == agent.describe()["llm"] and "llm_from" not in plain

    monkeypatch.setenv("FUSION_LLM_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("FUSION_LLM_MODEL", "served-model")
    moved = server._described_with_overrides(agent, agent.config())
    assert moved["llm"] == "served-model at http://127.0.0.1:9/v1"
    assert moved["llm_from"] == "FUSION_LLM_URL, FUSION_LLM_MODEL"


def test_fastapis_own_opentelemetry_is_off():
    # Newer FastAPI instruments every request with OpenTelemetry; with opentelemetry-api 1.46
    # that failed every request with a 500. fusion reports through its own telemetry.
    import inspect

    from fastapi import FastAPI

    if "telemetry" not in inspect.signature(FastAPI.__init__).parameters:
        pytest.skip("this FastAPI has no built-in telemetry")
    assert not server.app._native_telemetry.enabled()
