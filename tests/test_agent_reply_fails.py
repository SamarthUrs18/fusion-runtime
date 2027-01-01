"""Agent(if_reply_fails=...): checked when the agent loads, made when the server starts, passed to each call."""
import pytest
from fusion_runtime import server
from fusion_runtime.agent import Agent, AgentError
from fusion_runtime.cli._talk_client import ReplyGate

from fusion_runtime_core.call import KEEPS_FAILING

SORRY = "Sorry, could you say that again?"


def test_an_agent_says_nothing_unless_asked_to():
    agent = Agent(prompt="p")
    assert agent.if_reply_fails is None and agent.if_replies_keep_failing is None
    assert "if_reply_fails" not in agent.describe()


def test_one_line_is_enough_and_both_sentences_can_be_changed():
    assert Agent(prompt="p", if_reply_fails=f" {SORRY} ").if_reply_fails == SORRY
    assert Agent(prompt="p", if_reply_fails=SORRY).if_replies_keep_failing == KEEPS_FAILING
    assert Agent(prompt="p", if_reply_fails="Phir se?", if_replies_keep_failing="Baad mein.").if_replies_keep_failing == "Baad mein."


@pytest.mark.parametrize("given, problem", [
    ({"if_reply_fails": ""}, "must be the words"),
    ({"if_reply_fails": True}, "must be the words"),
    ({"if_reply_fails": "Sorry. " * 100}, "a sentence or two"),
    ({"if_reply_fails": "Sorry {{name}}?", "variables": {"name": "there"}}, "can't use {{variables}}"),
    ({"if_replies_keep_failing": "Call later."}, "goes with if_reply_fails"),
])
def test_a_mistake_is_said_when_the_agent_loads(given, problem):
    with pytest.raises(AgentError, match=problem):
        Agent(prompt="p", **given)


async def test_both_are_made_at_startup_and_a_voice_that_is_down_doesnt_stop_the_server():
    class Pipeline:
        made = []

        async def prerender(self, text):
            self.made.append(text)
            if "down" in text:
                raise ConnectionError("503")

    await server._prerender_apologies(Pipeline(), SORRY, KEEPS_FAILING)
    assert Pipeline.made == [SORRY, KEEPS_FAILING]
    await server._prerender_apologies(Pipeline(), "down", KEEPS_FAILING)


def test_frun_talk_plays_it_even_after_a_reply_that_was_cut_off():
    from fusion_runtime.cli._talk_client import VoiceChatClient

    client = VoiceChatClient.__new__(VoiceChatClient)
    client.replies = ReplyGate()
    client.replies.on_interrupted()
    client._handle_server_message({"type": "response", "text": SORRY, "is_final": True})
    assert not client.replies.should_play()
    client._handle_server_message({"type": "response", "text": SORRY, "is_final": True, "apology": True})
    assert client.replies.should_play()


@pytest.mark.parametrize("line, passed_on", [(f'if_reply_fails="{SORRY}"', (SORRY, KEEPS_FAILING)), ("", (None, None))])
def test_each_call_on_the_server_has_them(monkeypatch, tmp_path, line, passed_on):
    from fastapi.testclient import TestClient

    seen, made = [], []

    class Engine:
        ready = True

        def __init__(self, config, **kwargs):
            self.config = config

        async def initialize(self): ...
        async def shutdown(self): ...

        async def prerender(self, text):
            made.append(text)
            return 0.1

        async def run_pipeline(self, audio_stream, system_prompt, call=None, if_reply_fails=None,
                               if_replies_keep_failing=None, **kwargs):
            seen.append((if_reply_fails, if_replies_keep_failing))
            async for _ in audio_stream:
                yield bytes(960)

    path = tmp_path / "agent.py"
    path.write_text(f"from fusion_runtime import Agent\nagent = Agent(prompt='p', {line})\n")
    monkeypatch.setenv("FUSION_LOG_FORMAT", "off")
    monkeypatch.setenv("FUSION_AGENT", str(path))
    monkeypatch.setenv("FUSION_ACCEPTED_KEYS", "")
    monkeypatch.setattr(server, "PipelineOrchestrator", Engine)
    with (TestClient(server.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5000)) as client,
          client.websocket_connect("/v1/voice/ws") as ws):
        ws.receive_json()
        ws.send_bytes(b"\x01\x00" * 1600)
        ws.receive()
    assert seen == [passed_on] and made == [words for words in passed_on if words]
