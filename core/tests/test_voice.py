"""Voice: an agent you can talk to in a few lines. Fake speech models, the real engine and voice detector."""
import asyncio
import sys
import time
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from fusion_runtime_core import EngineSettings, FunctionSTT, FunctionTTS, TurnSettings, Voice
from fusion_runtime_core.audio import duplex_audio
from fusion_runtime_core.contract import ModelNotFound
from fusion_runtime_core.voice import _PlaybackEstimate, _Printer, _wants_event

FIXTURES = Path(__file__).parent / "fixtures"
CHUNK = 640  # 20 ms of 16 kHz 16-bit mono
RATE = 24000


def speech() -> bytes:
    with wave.open(str(FIXTURES / "hello.wav")) as w:
        return w.readframes(w.getnframes())


async def mic(*parts):
    """Recordings (bytes) and silences (seconds), as a microphone: 20 ms chunks in real time."""
    for part in parts:
        pcm = part if isinstance(part, bytes) else bytes(int(16000 * part) * 2)
        for i in range(0, len(pcm), CHUNK):
            yield pcm[i:i + CHUNK]
            await asyncio.sleep(0.02)


async def transcribe(pcm16: bytes) -> str:
    return "what time do you open"


def synthesizer(seconds: float):
    async def synthesize(text: str):
        yield (np.full(int(RATE * seconds), 2000, dtype=np.int16)).tobytes()
    return synthesize


async def brain(messages):
    yield "We open at nine."


def make_voice(agent=brain, seconds=0.2, **kwargs) -> Voice:
    return Voice(agent, stt=FunctionSTT(transcribe), tts=FunctionTTS(synthesizer(seconds), sample_rate=RATE),
                 settings=EngineSettings(turn_detection=TurnSettings(min_silence_ms=400)), **kwargs)


# ---- a conversation

async def test_a_turn_is_heard_answered_and_spoken_with_nothing_else_to_set_up():
    heard, events = [], []

    async def agent(messages):
        heard.append([(m.role, m.content) for m in messages])
        yield "We open at nine."

    voice = make_voice(agent, greeting="Hi.", instructions="Be brief.")
    voice.on("transcript", lambda e: events.append(e["text"]) if e.get("is_final") else None)
    audio = b"".join([pcm async for pcm in voice.run(mic(speech(), 1.2))])
    await voice.close()
    (system, user), = heard
    assert system[0] == "system" and system[1].startswith("Be brief.") and '"Hi."' in system[1]  # already greeted
    assert user == ("user", "what time do you open")
    assert events == ["what time do you open"]
    assert len(audio) / 2 / voice.output_rate == pytest.approx(0.4, abs=0.05)  # the greeting and the reply


@pytest.mark.parametrize("report", [True, False])
async def test_talking_over_the_end_of_a_reply_interrupts_it(report):
    """The reply is made at once and takes 6 s to say, so only playback says it's still going."""
    interrupted = []
    voice = make_voice(seconds=6.0)
    voice.on("interrupted", lambda: interrupted.append(time.monotonic()))
    playing_until = 0.0
    playing = (lambda: time.monotonic() < playing_until) if report else None
    async for pcm in voice.run(mic(speech(), 1.5, speech(), 0.5), playing=playing):
        playing_until = max(playing_until, time.monotonic()) + len(pcm) / 2 / voice.output_rate
    await voice.close()
    assert len(interrupted) == 1


async def test_two_conversations_at_once_keep_their_events_apart():
    voice = make_voice()
    own, everyone = {"a": [], "b": []}, []
    voice.on("transcript", lambda e: everyone.append(e) if e.get("is_final") else None)

    async def call(name):
        def on_event(event):
            if event["type"] == "transcript" and event.get("is_final"):
                own[name].append(event)
        async for _ in voice.run(mic(speech(), 1.0), on_event=on_event):
            pass

    await asyncio.gather(call("a"), call("b"))
    await voice.close()
    assert len(own["a"]) == len(own["b"]) == 1 and len(everyone) == 2


async def test_leaving_a_conversation_early_stops_everything_it_started():
    async with make_voice(greeting="Hi.") as voice:
        before = asyncio.all_tasks()
        run = voice.run(mic(5.0))
        await run.__anext__()  # the greeting
        await run.aclose()
        await asyncio.sleep(0.05)
        assert asyncio.all_tasks() == before


# ---- handlers

async def test_a_broken_handler_is_logged_and_the_conversation_goes_on(monkeypatch):
    logged, after = [], []
    monkeypatch.setattr("fusion_runtime_core.voice.telemetry",
                        types.SimpleNamespace(emit=lambda name, **f: logged.append((name, f))))
    voice = make_voice()

    async def broken_async(event):
        raise RuntimeError("async one")

    voice.on("transcript", lambda event: 1 / 0)
    voice.on("transcript", broken_async)
    voice.on("transcript", lambda event: after.append(event))
    audio = [pcm async for pcm in voice.run(mic(speech(), 1.0))]
    await voice.close()
    failures = [f for name, f in logged if name == "voice.handler_failed"]
    assert audio and after and len(failures) >= 2


def test_a_handler_gets_the_event_only_if_it_needs_one():
    class Speaker:
        def flush(self): ...
        def stop(self, ignore_errors=True): ...
        def heard(self, event): ...
    assert not _wants_event(Speaker().flush)
    assert not _wants_event(Speaker().stop)  # the event must not land in ignore_errors
    assert _wants_event(Speaker().heard)
    assert _wants_event(lambda event=None: None)
    assert _wants_event(lambda e=None: None)
    assert _wants_event(print) and _wants_event(lambda *args: None)  # on("transcript", print) printed blank lines
    speaker = Speaker()
    assert not _wants_event(lambda s=speaker: s.flush())  # nor in place of what a lambda holds on to


def test_mistakes_are_caught_when_the_voice_is_made():
    tts = FunctionTTS(synthesizer(0.1), sample_rate=RATE)
    stt = FunctionSTT(transcribe)
    with pytest.raises(ValueError, match="no event 'interupted'"):
        make_voice().on("interupted", print)
    with pytest.raises(TypeError, match="FunctionSTT"):
        Voice(brain, stt=transcribe, tts=tts)
    with pytest.raises(ValueError, match="tts model"):
        Voice(brain, stt="kokoro-v1.0", tts=tts)
    with pytest.raises(ValueError, match="no speech model 'whisper-huge'"):
        Voice(brain, stt="whisper-huge", tts=tts)
    with pytest.raises(ValueError, match="no voice 'nobody'"):
        Voice(brain, stt=stt, tts="kokoro-v1.0", voice="nobody")
    with pytest.raises(ValueError, match="voice= is for a model given by name"):
        Voice(brain, stt=stt, tts=tts, voice="af_heart")


async def test_a_playing_that_is_not_a_function_fails_before_anything_loads():
    voice = make_voice()
    with pytest.raises(TypeError, match="playing="):
        await voice.run(mic(0.1), playing=True).__anext__()
    with pytest.raises(TypeError, match="async iterator"):
        await voice.run([b"\0\0"]).__anext__()
    assert voice.engine is None


# ---- models by name

class FakeModels:
    def __init__(self, installed):
        self.installed, self.calls = installed, []

    def get(self, model_id):
        return types.SimpleNamespace(stage="stt", voices=(), installed=self.installed)

    async def _fetch(self, on_progress):
        on_progress(5, 10)
        on_progress(10, 10)
        self.installed = True

    def download(self, model_id, on_progress):
        self.calls.append(("download", model_id))
        return self._fetch(on_progress)

    def stt(self, model_id, **options):
        self.calls.append(("stt", model_id, options))
        if not self.installed:
            raise ModelNotFound("not downloaded")
        return FunctionSTT(transcribe)


def named(models, **kwargs) -> Voice:
    return Voice(brain, stt="whisper-x", tts=FunctionTTS(synthesizer(0.1), sample_rate=RATE),
                 language="en", models=models, **kwargs)


async def test_a_named_model_is_fetched_once_when_the_voice_loads_and_not_before():
    models, progress = FakeModels(installed=False), []
    voice = named(models)
    voice.on("download", lambda e: progress.append((e["model"], e["done"], e["total"])))
    assert models.calls == []
    await asyncio.gather(voice.load(), voice.load())
    assert models.calls == [("download", "whisper-x"), ("stt", "whisper-x", {"language": "en"})]
    assert progress == [("whisper-x", 5, 10), ("whisper-x", 10, 10)]
    await voice.close()


async def test_download_false_never_touches_the_network():
    models = FakeModels(installed=False)
    voice = named(models, download=False)
    with pytest.raises(ModelNotFound):
        await voice.load()
    assert models.calls == [("stt", "whisper-x", {"language": "en"})] and voice.engine is None


# ---- talk(): this machine's mic and speakers, with a fake sound driver

class FakeStream:
    """Drives DuplexAudio's callback the way a driver does: 10 ms blocks, on its own thread."""

    recording = b""
    played = None

    def __init__(self, samplerate, blocksize, callback, **kwargs):
        import threading

        self.callback, self.frames, self.rate = callback, blocksize, samplerate
        self.latency = (0.01, 0.01)
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._drive, daemon=True)
        samples = np.frombuffer(FakeStream.recording, dtype=np.int16).astype(np.float32) / 32768.0
        wanted = int(samples.size * samplerate / 16000)
        self.mic = np.interp(np.arange(wanted) * 16000 / samplerate, np.arange(samples.size), samples)

    def _drive(self):
        started, block = time.monotonic(), 0
        while not self.stopping.is_set():
            at = block * self.frames
            # Room noise when nobody speaks: a live microphone is never exactly zero
            indata = np.random.default_rng(block).normal(0, 1e-4, (self.frames, 1)).astype(np.float32)
            piece = self.mic[at:at + self.frames]
            indata[:piece.size, 0] += piece
            out = np.zeros((self.frames, 1), dtype=np.float32)
            now = at / self.rate + 1.0
            self.callback(indata, out, self.frames, types.SimpleNamespace(
                currentTime=now, inputBufferAdcTime=now - 0.008, outputBufferDacTime=now + 0.012), None)
            FakeStream.played.append(out[:, 0].copy())
            block += 1
            time.sleep(max(0.0, started + block * self.frames / self.rate - time.monotonic()))

    def start(self):
        self.thread.start()

    def stop(self):
        self.stopping.set()
        self.thread.join(2)

    def close(self): ...


@pytest.fixture
def sound(monkeypatch):
    FakeStream.recording, FakeStream.played = speech(), []
    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(Stream=FakeStream))
    return FakeStream


async def test_talk_hears_the_mic_and_plays_the_reply(sound, capsys):
    voice = make_voice()
    answered = asyncio.Event()
    voice.on("response", lambda e: answered.set() if e.get("is_final") else None)
    talking = asyncio.create_task(voice.talk_async())
    await asyncio.wait_for(answered.wait(), 10)
    await asyncio.sleep(0.5)
    talking.cancel()
    with pytest.raises(asyncio.CancelledError):
        await talking
    assert voice.engine is not None  # still loaded, for the next one
    await voice.close()
    played = np.concatenate(sound.played)
    assert np.count_nonzero(np.abs(played) > 0.05) / RATE == pytest.approx(0.2, abs=0.05)
    out = capsys.readouterr().out
    assert "You:   what time do you open" in out and "Agent: We open at nine." in out
    assert not any(voice._handlers.get(e) for e in ("transcript", "interrupted"))  # its printing is gone again


def test_ctrl_c_ends_talk_cleanly_and_it_can_start_again(sound, capsys):
    voice = make_voice(greeting="Hi.")

    def stop(event):
        raise KeyboardInterrupt

    for _ in range(2):
        voice._handlers.clear()
        voice.on("response", stop)
        voice.talk()
    assert capsys.readouterr().out.count("Stopped.") == 2
    assert voice.engine is None


async def test_talk_inside_async_code_says_what_to_use():
    with pytest.raises(RuntimeError, match="await voice.talk_async"):
        make_voice().talk()


async def test_no_microphone_is_said_plainly_and_leaves_no_thread(monkeypatch):
    def no_device(**kwargs):
        raise OSError("Error querying device -1")

    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(Stream=no_device))
    voice = make_voice()
    with pytest.raises(duplex_audio.AudioDeviceError, match="can't open the microphone and speakers.*device -1"):
        await voice.talk_async(show=False)
    await voice.close()
    import threading
    assert not [t for t in threading.enumerate() if t.name == "duplex-audio"]


async def test_without_the_audio_extra_it_says_what_to_install_before_loading(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    voice = make_voice()
    with pytest.raises(ImportError, match=r"fusion-runtime-core\[audio\]"):
        await voice.talk_async()
    assert voice.engine is None


def test_playback_estimate_runs_in_real_time_and_stops_on_flush():
    estimate = _PlaybackEstimate()
    assert not estimate()
    estimate.add(5.0)
    estimate.add(5.0)
    assert estimate() and estimate._until - time.monotonic() == pytest.approx(10, abs=0.1)
    estimate.flush()
    assert not estimate()


def test_the_printer_shows_problems_with_their_fix():
    line = _Printer._line
    assert line({"type": "response", "text": "part"}) is None
    assert "fix it" in line({"type": "error", "message": "broke", "fix": "fix it"})
    assert "Microphone: muted" in line({"type": "audio_problem", "problem": "silent_audio", "message": "muted"})
