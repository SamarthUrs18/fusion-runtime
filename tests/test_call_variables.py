"""{{variables}} in an agent file, and how a call brings its own: with a session token."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from fusion_runtime import server
from fusion_runtime.agent import Agent, AgentError, greeting_for
from fusion_runtime.phone import mulaw, plivo, twilio
from fusion_runtime.telemetry import ListSink, telemetry
from test_phone import TOKEN, WEBHOOK, plivo_side, twilio_side

KEY = "frun_" + "k" * 32
AGENT = '''
from fusion_runtime import Agent
agent = Agent(prompt="You call for ShopKart. You're talking to {{name}} about {{product}}.",
              greeting="Hi {{name}}, this is ShopKart.",
              variables={"name": "there", "product": "our furniture"})
'''


# ---- the agent file ----------------------------------------------------------------------------

def test_an_agent_without_variables_is_as_it_was():
    agent = Agent(prompt='Reply as {"a": {"b": 1}}.', greeting="Hello.")
    assert agent.words.fill(agent.instructions) == 'Reply as {"a": {"b": 1}}.' and "variables" not in agent.describe()


def test_a_variable_without_a_default_is_found_when_the_agent_is_made():
    with pytest.raises(AgentError, match=r"the prompt uses \{\{name\}\}.*add variables="):
        Agent(prompt="Talk to {{name}}.")
    with pytest.raises(AgentError, match="the greeting uses"):
        Agent(prompt="p", greeting="Hi {{name}}")
    with pytest.raises(AgentError, match="no time zone"):
        Agent(prompt="p", timezone="IST5")


def test_the_environments_greeting_can_use_the_agents_variables():
    agent = Agent(prompt="p", variables={"name": "there"})
    assert greeting_for(agent, {"FUSION_GREETING": "Namaste {{name}}"}) == "Namaste {{name}}"
    with pytest.raises(AgentError, match="FUSION_GREETING uses {{city}}"):
        greeting_for(agent, {"FUSION_GREETING": "Hello {{city}}"})
    with pytest.raises(AgentError, match="FUSION_GREETING"):
        greeting_for(None, {"FUSION_GREETING": "Hello {{name}}"})


def test_telling_the_time_without_saying_whose_is_pointed_out():
    assert "Asia/Kolkata" in Agent(prompt="It is {{time}}.").clock_note()
    assert Agent(prompt="It is {{time}}.", timezone="Asia/Kolkata").clock_note() is None
    assert Agent(prompt="p").clock_note() is None


# ---- a call's own ------------------------------------------------------------------------------

class Recorder:
    """An engine that only writes down what each call started with."""

    ready = True

    def __init__(self, config, **kwargs):
        self.config = config

    async def initialize(self): ...
    async def shutdown(self): ...

    async def prerender(self, text):
        Recorder.prerendered.append(text)
        return 0.1

    async def run_pipeline(self, audio_stream, system_prompt, call=None, greeting=None, **kwargs):
        Recorder.calls.append({"prompt": system_prompt, "greeting": greeting, "info": dict(call.info)})
        async for _ in audio_stream:
            yield (np.ones(480, dtype=np.int16) * 3000).tobytes()


@pytest.fixture
def serve(monkeypatch, tmp_path):
    path = tmp_path / "agent.py"
    path.write_text(AGENT)
    monkeypatch.setenv("FUSION_LOG_FORMAT", "off")
    monkeypatch.setenv("FUSION_AGENT", str(path))
    monkeypatch.setenv(twilio.AUTH_TOKEN_ENV, TOKEN)
    for name in ("FUSION_PUBLIC_URL", "FUSION_GREETING"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(server, "PipelineOrchestrator", Recorder)
    Recorder.calls, Recorder.prerendered = [], []
    sink = ListSink()
    telemetry.add_sink(sink)
    clients = []

    def start(keys=KEY, host="203.0.113.7", base_url="https://testserver"):
        monkeypatch.setenv("FUSION_ACCEPTED_KEYS", keys)
        client = TestClient(server.app, client=(host, 40000), base_url=base_url)
        clients.append(client)
        client.__enter__()
        return client

    try:
        yield start, sink
    finally:
        for client in clients:
            client.__exit__(None, None, None)
        telemetry.remove_sink(sink)


def ask_for_a_token(client, variables, key=KEY):
    return client.post("/v1/sessions", json={"variables": variables},
                       headers={"Authorization": f"Bearer {key}"} if key else {})


def talk(client, path):
    with client.websocket_connect(path) as ws:
        config = ws.receive_json()
        ws.send_bytes(b"\x01\x00" * 1600)
        ws.receive()
    return config


def test_a_page_greets_the_person_its_backend_named(serve):
    start, sink = serve
    client = start()
    token = ask_for_a_token(client, {"name": "Asha", "order": 1042}).json()["token"]
    config = talk(client, f"/v1/voice/ws?token={token}")
    call = Recorder.calls[-1]
    assert call["greeting"] == "Hi Asha, this is ShopKart."
    assert call["prompt"] == "You call for ShopKart. You're talking to Asha about our furniture."
    assert call["info"] == {"name": "Asha", "order": 1042}  # what tools read, as it was sent
    talk(client, f"/v1/voice/ws?token={config['next_token']}")  # "talk" again on the same page
    assert Recorder.calls[-1]["greeting"] == "Hi Asha, this is ShopKart."
    assert "Asha" not in json.dumps([e.to_dict() if hasattr(e, "to_dict") else vars(e) for e in sink.events], default=str)


def test_a_call_that_brings_nothing_gets_the_defaults_made_at_start_up(serve):
    start, _ = serve
    client = start()
    assert Recorder.prerendered == ["Hi there, this is ShopKart."]
    with client.websocket_connect("/v1/voice/ws?name=Mallory&variables=x", headers={"Authorization": f"Bearer {KEY}"}) as ws:
        ws.receive_json()
        ws.send_bytes(b"\x01\x00" * 1600)
        ws.receive()
    assert Recorder.calls[-1]["greeting"] == "Hi there, this is ShopKart." and Recorder.calls[-1]["info"] == {}


def test_on_this_machine_without_keys_it_works_too(serve):
    start, _ = serve
    client = start(keys="", host="127.0.0.1", base_url="http://127.0.0.1:8000")
    token = ask_for_a_token(client, {"name": "Asha"}, key=None).json()["token"]
    talk(client, f"/v1/voice/ws?token={token}")
    assert Recorder.calls[-1]["greeting"] == "Hi Asha, this is ShopKart."


@pytest.mark.parametrize("variables", [
    {"first name": "Asha"}, {"date": "today"}, {"name": "x" * 1001}, {"name": ["Asha"]}, {f"v{i}": "x" for i in range(51)}])
def test_variables_that_cannot_work_are_refused_where_they_are_sent(serve, variables):
    start, _ = serve
    assert ask_for_a_token(start(), variables).status_code == 422


# ---- a phone call your code placed ---------------------------------------------------------------

def phone_call(client, token=None):
    url = WEBHOOK.replace("http://", "https://") + (f"?token={token}" if token else "")
    params = twilio_side.call_parameters("CA" + "1" * 32, "+15550100001", "+15550100999")
    reply = client.post(url, data=params, headers={"X-Twilio-Signature": twilio_side.sign(TOKEN, url, params)})
    _, stream, _ = twilio_side.parse_twiml(reply.text)
    with client.websocket_connect("/v1/phone/twilio/stream") as ws:
        ws.send_text(twilio_side.connected())
        ws.send_text(twilio_side.start("MZ1", "CA" + "1" * 32, stream))
        for i in range(4):
            ws.send_text(twilio_side.media("MZ1", mulaw.encode(np.full(160, 2000)), i + 3, i + 1, i * 20))
        ws.receive_text()
    return reply.text


def test_a_twilio_call_knows_who_it_is_for_and_twilio_does_not(serve):
    start, _ = serve
    client = start()
    twiml = phone_call(client, ask_for_a_token(client, {"name": "Asha", "product": "a sofa"}).json()["token"])
    assert Recorder.calls[-1]["greeting"] == "Hi Asha, this is ShopKart."
    assert "about a sofa" in Recorder.calls[-1]["prompt"]
    assert "Asha" not in twiml and "sofa" not in twiml  # nothing about the person goes to the provider


def test_a_plivo_call_knows_who_it_is_for(serve, monkeypatch):
    start, _ = serve
    monkeypatch.setenv(plivo.AUTH_TOKEN_ENV, TOKEN)
    client = start()
    token = ask_for_a_token(client, {"name": "Asha"}).json()["token"]
    reply = client.post(f"/v1/phone/plivo?token={token}", data={"CallUUID": "c-1", "From": "+15550100001"})
    url, _, _ = plivo_side.parse_stream_xml(reply.text)
    with client.websocket_connect("/v1/phone/plivo/stream", headers={
            "X-Plivo-Signature-V3": plivo_side.sign(TOKEN, url.replace("wss:", "ws:"), "n"), "X-Plivo-Signature-V3-Nonce": "n"}) as ws:
        ws.send_text(plivo_side.start("s-1", "c-1"))
        for i in range(4):
            ws.send_text(plivo_side.media("s-1", mulaw.encode(np.full(160, 2000)), i + 2, i + 1, i * 20))
        ws.receive_text()
    assert "Asha" not in reply.text and token not in reply.text
    assert Recorder.calls[-1]["greeting"] == "Hi Asha, this is ShopKart."


def test_a_call_answered_after_its_token_expired_is_still_answered(serve):
    start, sink = serve
    phone_call(start(), "long-gone")
    assert Recorder.calls[-1]["greeting"] == "Hi there, this is ShopKart."
    assert any(e.name == "call.variables_lost" for e in sink.events)


def test_the_token_of_a_refused_webhook_is_not_logged(serve):
    start, sink = serve
    reply = start().post("/v1/phone/twilio?token=sekret", data={"CallSid": "CA1"}, headers={"X-Twilio-Signature": "no"})
    refused = next(e for e in sink.events if e.name == "auth.failed")
    logged = str(vars(refused))
    assert reply.status_code == 403
    assert "/v1/phone/twilio?" in logged and "sekret" not in logged
