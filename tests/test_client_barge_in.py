"""
Tests for the `frun talk` client's interruption handling
(fusion_runtime/cli/_talk_client.py).

The audio side — echo cancellation, instant flush, the send gate — is tested
in test_duplex_audio.py. What's left in the client is small but easy to get
wrong: dropping the stale tail of an interrupted reply, and telling the server
when the bot is audible, so interruptions keep working until the speaker
actually goes quiet rather than only until the reply finishes generating.
"""
import json

import pytest
from fusion_runtime.cli._talk_client import PlaybackReporter, ReplyGate


class TestReplyGate:
    def test_plays_bot_audio_normally(self):
        assert ReplyGate().should_play()

    def test_drops_the_rest_of_an_interrupted_reply(self):
        gate = ReplyGate()
        gate.on_interrupted()
        assert not gate.should_play(), "the bot would resume talking over the user"

    def test_plays_again_once_the_next_turn_starts(self):
        gate = ReplyGate()
        gate.on_interrupted()
        gate.on_new_turn()
        assert gate.should_play()


class TestPlaybackReporter:
    def test_reports_each_change_exactly_once(self):
        reporter = PlaybackReporter()
        assert reporter.update(False) is None, "nothing to report before anything plays"
        assert json.loads(reporter.update(True)) == {"type": "playback", "playing": True}
        assert reporter.update(True) is None, "must not flood the socket while playing"
        assert json.loads(reporter.update(False)) == {"type": "playback", "playing": False}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestMicMeter:
    """The level bar redraws itself with a carriage return, which needs a terminal.

    Where output is captured line by line — a pipe, a log, an editor's output pane —
    each redraw arrives as another line, and a single turn fills the screen with
    meters. There we say only what changed.
    """

    def _client(self, redraws: bool, bot_audible: bool = False):
        from fusion_runtime.cli._talk_client import VoiceChatClient

        class FakeAudio:
            echo_stats = None

        client = VoiceChatClient.__new__(VoiceChatClient)
        client._last_meter, client._last_state, client.redraws = 0.0, None, redraws
        client.audio = FakeAudio()
        client.audio.bot_audible = bot_audible
        return client

    def _chunk(self):
        from fusion_runtime.audio.duplex_audio import MicChunk

        return MicChunk(pcm16=b"\x00\x00" * 800, echo_possible=False, echo_cancelled=True)

    def test_a_terminal_gets_the_live_bar(self, capsys):
        client = self._client(redraws=True)
        for _ in range(3):
            client._last_meter = 0
            client._show_meter(self._chunk())
        printed = capsys.readouterr().out
        assert printed.count("\r") == 3 and "mic" in printed

    def test_captured_output_gets_one_line_per_change_instead(self, capsys):
        client = self._client(redraws=False)
        for _ in range(6):
            client._last_meter = 0
            client._show_meter(self._chunk())
        client.audio.bot_audible = True
        client._last_meter = 0
        client._show_meter(self._chunk())
        lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
        assert len(lines) == 2  # "listening", then "bot talking"
        assert "\r" not in "".join(lines)


def _bare_client(audio=None):
    from fusion_runtime.cli._talk_client import VoiceChatClient

    client = VoiceChatClient.__new__(VoiceChatClient)
    client.uri, client.key, client.verbose = "ws://127.0.0.1:1/v1/voice/ws", None, False
    client.replies, client.reporter = ReplyGate(), PlaybackReporter()
    client._last_meter, client._last_state, client.redraws = 0.0, None, False
    client.audio = audio
    return client


class TestInterruptedShowsWhatWasHeard:
    """The reply's text can be printed before its audio plays; when the caller cuts in, the
    client says how much of it they heard (13 Dec 2026: a reply printed whole was never heard)."""

    class _Audio:
        def flush(self):
            pass

    def test_the_part_heard(self, capsys):
        _bare_client(self._Audio())._handle_server_message(
            {"type": "interrupted", "turn_id": "t2", "heard": "Our return policy is"})
        assert "you heard: Our return policy is" in capsys.readouterr().out

    def test_none_of_it(self, capsys):
        _bare_client(self._Audio())._handle_server_message({"type": "interrupted", "turn_id": "t2", "heard": ""})
        assert "you heard none of it" in capsys.readouterr().out

    def test_a_server_that_doesnt_say(self, capsys):
        _bare_client(self._Audio())._handle_server_message({"type": "interrupted"})
        assert "heard" not in capsys.readouterr().out


async def test_ctrl_c_ends_talk_without_tracebacks(monkeypatch):
    """13 Dec 2026: Ctrl+C in `frun talk` printed "Task exception was never retrieved" twice, one
    ConnectionClosedOK each for the sending and the receiving half."""
    import asyncio
    import gc
    import time

    import websockets
    from websockets.exceptions import ConnectionClosedOK

    class Socket:
        def __init__(self):
            self.closed, self.config_sent = asyncio.Event(), False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            self.closed.set()

        async def recv(self):
            if not self.config_sent:
                self.config_sent = True
                return json.dumps({"type": "config"})
            await self.closed.wait()
            raise ConnectionClosedOK(None, None)

        async def send(self, data):
            if self.closed.is_set():
                raise ConnectionClosedOK(None, None)

    class Audio:
        echo_cancellation, bot_audible = True, False

        def start(self):
            pass

        def stop(self):
            pass

        def read(self, timeout):
            time.sleep(0.01)

    monkeypatch.setattr(websockets, "connect", lambda *a, **k: Socket())
    loop = asyncio.get_running_loop()
    problems = []
    loop.set_exception_handler(lambda _loop, context: problems.append(context))
    try:
        run = asyncio.create_task(_bare_client(Audio()).run())
        await asyncio.sleep(0.2)
        run.cancel()  # what asyncio.run does on Ctrl+C
        with pytest.raises(asyncio.CancelledError):
            await run
        await asyncio.sleep(0.05)
        leftovers = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()
                     and t.get_coro().__qualname__.startswith("VoiceChatClient.")]
        assert leftovers == [], f"still running after Ctrl+C: {leftovers}"
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(None)
    assert problems == []
