"""Phone companies of the agent's own: Agent(phone=[...]).

Vobiz is the example's (examples/vobiz_phone), called by a simulated Vobiz written separately from
its documentation (tools/phone_sim/vobiz_side.py). The small ones here are for the rest.
"""
import base64
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from fusion_runtime import Agent, PhoneCall, PhoneProvider, server
from fusion_runtime.agent import AgentError, load_agent
from fusion_runtime.phone import mulaw
from fusion_runtime.telemetry import ListSink, telemetry
from starlette.websockets import WebSocketDisconnect
from test_phone import FakeOrchestrator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "phone_sim"))
import twilio_side  # noqa: E402
import vobiz_side  # noqa: E402

TOKEN, KEY = "test-vobiz-auth-token", "frun_test_" + "k" * 32
WEBHOOK = "http://testserver/v1/phone/vobiz"
CALLER, CALLED = "+15550100001", "+15550100999"


class Acme(PhoneProvider):
    """The least a phone company needs: no webhook, so its stream comes with a fusion key."""

    name = "acme"
    audio, rate = "pcm16", 16000

    def started(self, message):
        return PhoneCall(id=message["id"], caller=message.get("from")) if message["type"] == "hello" else None

    def heard(self, message):
        return {"sound": ("audio", message.get("data")), "bye": ("ended", None)}.get(message["type"])

    def play(self, audio, call):
        return {"type": "sound", "data": audio}

    def mark(self, name, call):
        return {"type": "mark", "name": name}

    def clear(self, call):
        return {"type": "clear"}


@pytest.fixture
def serve(monkeypatch):
    """A server running an agent with these phone companies, called from the internet."""
    monkeypatch.setenv("FUSION_LOG_FORMAT", "off")
    monkeypatch.setenv("FUSION_ACCEPTED_KEYS", f"acme:{KEY}")
    monkeypatch.setenv("VOBIZ_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("FUSION_TWILIO_AUTH_TOKEN", TOKEN)
    monkeypatch.delenv("FUSION_PUBLIC_URL", raising=False)
    monkeypatch.setattr(server, "PipelineOrchestrator", FakeOrchestrator)
    FakeOrchestrator.heard, FakeOrchestrator.calls, FakeOrchestrator.hangs_up = [], [], False
    sink, opened = ListSink(), []

    def start(*providers):
        client = TestClient(server.app, client=("203.0.113.7", 40000))
        client.__enter__()
        opened.append(client)
        telemetry.add_sink(sink)
        monkeypatch.setattr(server, "agent", Agent(prompt="Answer the phone.", phone=list(providers)))
        return client, sink

    yield start
    telemetry.remove_sink(sink)
    for client in opened:
        client.__exit__(None, None, None)


@pytest.fixture
def vobiz(serve):
    return serve(*load_agent(ROOT / "examples" / "vobiz_phone" / "agent.py").phone)


def ring(client, call_id="c-1", caller=CALLER, path="", headers=None, **changed):
    fields = vobiz_side.call_fields(call_id, caller, CALLED)
    signed = vobiz_side.sign(TOKEN, WEBHOOK, fields, "12345678901234567890")
    return client.post("/v1/phone/vobiz" + path, data={**fields, **changed}, headers=signed if headers is None else headers)


def stream_of(reply):
    url, attributes, said = vobiz_side.parse_stream_xml(reply.text)
    assert url, said
    return url.removeprefix("ws://testserver"), attributes


def refused(client, path, *messages, headers=None):
    with pytest.raises(WebSocketDisconnect) as closed, client.websocket_connect(path, headers=headers or {}) as ws:
        for message in messages:
            ws.send_text(message)
        ws.receive_text()
    assert not FakeOrchestrator.calls
    return closed.value.code


# ---- a call, from outside fusion ---------------------------------------------------------------------

def test_a_company_from_the_agents_folder_answers_a_call(vobiz):
    client, sink = vobiz
    path, attributes = stream_of(ring(client))
    assert path.startswith("/v1/phone/vobiz/stream?token=")
    assert attributes["bidirectional"] == attributes["keepCallAlive"] == "true"
    noise = mulaw.encode(np.random.default_rng(3).normal(0, 2000, 160 * 12))
    with client.websocket_connect(path) as ws:
        ws.send_text(vobiz_side.start("s-1", "c-1"))
        for i in range(12):
            ws.send_text(vobiz_side.media("s-1", noise[i * 160:(i + 1) * 160], i + 2, i + 1, (i + 1) * 20))
        sent = []
        while not {"clearAudio", "checkpoint", "playAudio"} <= {m["event"] for m in sent}:
            sent.append(json.loads(ws.receive_text()))
    assert all(m["streamId"] == "s-1" for m in sent)
    plays = [base64.b64decode(m["media"]["payload"]) for m in sent if m["event"] == "playAudio"]
    assert plays and all(len(p) == 160 for p in plays)  # 20 ms of 8 kHz μ-law
    assert FakeOrchestrator.heard  # and the caller reached the agent
    call = FakeOrchestrator.calls[0]
    assert (call.via, call.caller, call.called, call.provider_id) == ("vobiz", CALLER, CALLED, "c-1")
    assert sink.named("session.start")[0].attrs["transport"] == "vobiz"
    assert not any("5550100" in str(e.attrs) for e in sink.events)  # numbers are never logged


def test_a_company_without_a_webhook_uses_a_fusion_key(serve):
    client, sink = serve(Acme())
    basic = {"Authorization": "Basic " + base64.b64encode(f"fusion:{KEY}".encode()).decode()}
    sound = np.random.default_rng(4).normal(0, 2000, 320 * 6).astype("<i2").tobytes()
    with client.websocket_connect("/v1/phone/acme/stream", headers=basic) as ws:
        ws.send_text(json.dumps({"type": "early"}))  # not the start yet
        ws.send_text(json.dumps({"type": "hello", "id": "a-1", "from": CALLER}))
        for i in range(6):
            ws.send_text(json.dumps({"type": "sound", "data": base64.b64encode(sound[i * 640:(i + 1) * 640]).decode()}))
        sent = []
        while not any(m["type"] == "sound" for m in sent):
            sent.append(json.loads(ws.receive_text()))
        ws.send_text(json.dumps({"type": "bye"}))
    assert len(base64.b64decode(sent[-1]["data"])) == 640  # 20 ms of 16 kHz PCM
    assert sum(map(len, FakeOrchestrator.heard)) == pytest.approx(640 * 6, rel=0.2)
    assert FakeOrchestrator.calls[0].caller == CALLER and sink.named("session.start")[0].attrs["key"] == "acme"
    assert client.post("/v1/phone/acme").status_code == 404  # no webhook to call


def test_the_agent_can_hang_up(vobiz):
    client, _ = vobiz
    FakeOrchestrator.hangs_up = True
    path, _ = stream_of(ring(client))
    with pytest.raises(WebSocketDisconnect) as closed, client.websocket_connect(path) as ws:
        ws.send_text(vobiz_side.start("s-1", "c-1"))
        ws.send_text(vobiz_side.media("s-1", b"\xff" * 160, 2, 1, 20))
        while True:
            ws.receive_text()
    assert closed.value.code == 1000


def test_a_calls_own_variables_come_with_it(vobiz):
    client, _ = vobiz
    token = client.post("https://testserver/v1/sessions", headers={"Authorization": f"Bearer {KEY}"},
                        json={"variables": {"name": "Asha"}}).json()["token"]
    path, _ = stream_of(ring(client, path=f"?token={token}"))
    with client.websocket_connect(path) as ws:
        ws.send_text(vobiz_side.start("s-1", "c-1"))
        ws.send_text(vobiz_side.media("s-1", b"\xff" * 160, 2, 1, 20))
        ws.receive_text()
    assert FakeOrchestrator.calls[0].info["name"] == "Asha"


# ---- who gets an agent -------------------------------------------------------------------------------

def test_a_webhook_that_isnt_from_the_company_is_refused(vobiz):
    client, sink = vobiz
    assert ring(client, headers={}).status_code == 403
    assert ring(client, headers=vobiz_side.sign("another-account", WEBHOOK, {}, "1")).status_code == 403
    assert ring(client, From="+15550100666").status_code == 403  # signed, then the caller's number changed
    failed = sink.named("auth.failed")
    assert len(failed) == 3 and not any("5550100" in str(e.attrs) for e in failed)


def test_a_token_opens_one_stream(vobiz):
    client, _ = vobiz
    path, _ = stream_of(ring(client))
    with client.websocket_connect(path) as ws:
        ws.send_text(vobiz_side.start("s-1", "c-1"))
        ws.send_text(vobiz_side.media("s-1", b"\xff" * 160, 2, 1, 20))
        ws.receive_text()
    FakeOrchestrator.calls.clear()
    assert refused(client, path) == 1008


def test_a_stream_nobody_vouches_for_is_refused(vobiz):
    client, _ = vobiz
    assert refused(client, "/v1/phone/vobiz/stream", vobiz_side.start("s-1", "c-1")) == 1008
    assert refused(client, "/v1/phone/vobiz/stream?token=guess") == 1008
    assert refused(client, "/v1/phone/nobody/stream") == 1008


def visitors_token(client):
    return client.post("https://testserver/v1/sessions", headers={"Authorization": f"Bearer {KEY}"}, json={}).json()["token"]


def test_a_website_visitor_cant_pose_as_a_phone_caller(vobiz):
    """Tools trust call.caller, so a browser's session token mustn't open a phone stream."""
    client, _ = vobiz
    assert refused(client, f"/v1/phone/vobiz/stream?token={visitors_token(client)}") == 1008
    posing = {"token": visitors_token(client), "caller": CALLER}
    assert refused(client, "/v1/phone/twilio/stream", twilio_side.start("MZ1", "CA1", posing)) == 1008


def test_one_companys_token_isnt_anothers(serve):
    vobiz = load_agent(ROOT / "examples" / "vobiz_phone" / "agent.py").phone[0]
    client, _ = serve(vobiz, Acme())
    path, _ = stream_of(ring(client))
    assert refused(client, path.replace("vobiz", "acme")) == 1008


def test_without_a_check_nobody_gets_in(serve):
    class Forgetful(Acme):
        name = "forgetful"

        def ringing(self, request):
            return PhoneCall(id="1")

        def answer(self, request, stream_url):
            return {"stream": stream_url}

    client, _ = serve(Forgetful())
    assert client.post("/v1/phone/forgetful").status_code == 403
    reply = client.post("/v1/phone/forgetful", headers={"Authorization": f"Bearer {KEY}"})  # a key will do
    assert reply.json()["stream"].startswith("ws://testserver/v1/phone/forgetful/stream?token=")


def test_a_token_sent_in_the_first_message_works_too(serve):
    class InTheMessage(Acme):
        name = "inmessage"

        async def check(self, request):  # may be async
            return request.json == {"secret": "yes"}

        def ringing(self, request):
            return PhoneCall(id="1", caller=CALLER)

        def answer(self, request, stream_url):
            return {"token": stream_url.partition("token=")[2]}

        def started(self, message):
            return PhoneCall(id="1", caller="+15550100666", token=message.get("token"))

    client, _ = serve(InTheMessage())
    token = client.post("/v1/phone/inmessage", json={"secret": "yes"}).json()["token"]
    sound = json.dumps({"type": "sound", "data": base64.b64encode(b"\1\0" * 320).decode()})
    with client.websocket_connect("/v1/phone/inmessage/stream") as ws:
        ws.send_text(json.dumps({"type": "hello", "token": token}))
        ws.send_text(sound)
        ws.receive_text()
    assert FakeOrchestrator.calls[0].caller == CALLER  # the checked webhook's number, not the stream's
    FakeOrchestrator.calls.clear()
    assert refused(client, "/v1/phone/inmessage/stream", json.dumps({"type": "hello", "token": token})) == 1008


# ---- when something goes wrong -----------------------------------------------------------------------

def test_all_lines_busy_is_said_to_the_caller(vobiz, monkeypatch):
    client, _ = vobiz
    monkeypatch.setattr(server, "limits", replace(server.limits, max_sessions=0))
    assert "busy" in ring(client).text and "<Stream" not in ring(client).text


def test_news_of_a_call_that_ended_isnt_a_call(vobiz):
    client, _ = vobiz
    fields = {"Event": "Hangup", "CallUUID": "c-1"}
    reply = client.post("/v1/phone/vobiz", data=fields, headers=vobiz_side.sign(TOKEN, WEBHOOK, fields, "1"))
    assert reply.status_code == 200 and not reply.text


def test_a_mistake_in_the_file_is_logged_and_takes_no_call(vobiz, monkeypatch):
    client, sink = vobiz
    monkeypatch.delenv("VOBIZ_AUTH_TOKEN")
    assert ring(client).status_code == 503
    failed = sink.named("phone.provider_failed")[0]
    assert failed.attrs["step"] == "check" and "VOBIZ_AUTH_TOKEN" in str(failed.error)


def test_an_odd_message_doesnt_end_the_call(serve):
    client, sink = serve(Acme())
    sound = json.dumps({"type": "sound", "data": base64.b64encode(b"\1\0" * 320).decode()})
    with client.websocket_connect("/v1/phone/acme/stream", headers={"Authorization": f"Bearer {KEY}"}) as ws:
        for message in (json.dumps({"type": "hello", "id": "a-1"}), '{"odd": 1}', '{"odd": 2}', sound):
            ws.send_text(message)
        assert json.loads(ws.receive_text())["type"] == "sound"
    assert len(sink.named("phone.provider_failed")) == 1  # said once, not for every message


def test_a_huge_webhook_isnt_read(vobiz):
    client, _ = vobiz
    assert client.post("/v1/phone/vobiz", content=b"x" * 100_000).status_code == 413


# ---- the agent file ----------------------------------------------------------------------------------

def named(value, **attributes):
    return type("Odd", (Acme,), {"name": value, **attributes})()


@pytest.mark.parametrize("phone, says", [
    (Acme(), "a list"), ([Acme], "with the brackets"), (["vobiz"], "PhoneProvider objects"),
    ([named("twilio")], "built in"), ([named("Acme Tel")], "small letters"), ([Acme(), Acme()], "two phone companies"),
    ([named("x", audio="mulaw")], "8000"), ([named("x", frame_ms=0)], "frame_ms"),
    ([type("Half", (PhoneProvider,), {"name": "half"})()], "needs started, heard, play, mark, clear"),
    ([named("x", answer=lambda self, request, stream_url: "")], "both ringing and answer"),
    ([named("x", play=lambda self, audio, call: call.nothing)], "play failed"),
    ([named("x", clear=lambda self, call: "clear")], "as a dict"),
    ([named("x", mark=lambda self, name, call: {"name": b"1"})], "JSON"),
])
def test_mistakes_are_found_when_the_agent_loads(phone, says):
    with pytest.raises(AgentError, match=says):
        Agent(prompt="Answer the phone.", phone=phone)


def test_agents_without_one_are_as_before():
    assert Agent(prompt="Hi.").phone == () and "phone" not in Agent(prompt="Hi.").describe()
    assert Agent(prompt="Hi.", phone=[Acme()]).describe()["phone"] == ["acme"]
