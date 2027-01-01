"""Speech services with their own API: Deepgram and Sarvam (live speech to text), ElevenLabs and Sarvam (voices).

The fakes speak each service's protocol as its docs describe it. A "word" is 0.5 s of audio, whose
samples all hold the word's number, so what was sent can be read back out of the audio.
"""
import asyncio
import contextlib
import json
import struct
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fusion_runtime.agent import STT, TTS, Agent, AgentError, load_agent
from fusion_runtime.contract import (
    AuthFailed,
    Cancelled,
    InvalidRequest,
    ModelSpec,
    RateLimited,
    RuntimeFailure,
    STTRequest,
    TTSRequest,
)
from fusion_runtime.contract.common import CancelToken
from fusion_runtime.resolver import resolve_stage_config
from fusion_runtime.testing.conformance import assert_conforms, check_runtime
from websockets.asyncio.server import serve

from fusion_runtime_core.engine.streaming import LiveTranscriber
from fusion_runtime_core.runtimes.deepgram.stt import DeepgramSTT
from fusion_runtime_core.runtimes.elevenlabs.tts import ElevenLabsTTS
from fusion_runtime_core.runtimes.sarvam.stt import SarvamSTT
from fusion_runtime_core.runtimes.sarvam.tts import SarvamTTS

WORDS = ["", "where", "is", "my", "order", "please", "thanks"]
WORD_BYTES = 16000  # 0.5 s
KEYS = ("DEEPGRAM_API_KEY", "ELEVENLABS_API_KEY", "SARVAM_API_KEY")


def say(*words) -> bytes:
    return b"".join(struct.pack("<h", WORDS.index(w)) * (WORD_BYTES // 2) for w in words)


def words_in(pcm: bytes) -> str:
    whole = [pcm[i:i + WORD_BYTES] for i in range(0, len(pcm) - WORD_BYTES + 1, WORD_BYTES)]
    return " ".join(WORDS[struct.unpack_from("<h", piece)[0]] for piece in whole)


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    for name in KEYS:
        monkeypatch.setenv(name, "good-key")


@pytest.fixture
def events():
    from fusion_runtime_core.telemetry import telemetry
    from fusion_runtime_core.telemetry.sinks import ListSink

    sink = ListSink()
    telemetry.add_sink(sink)
    yield sink.events
    telemetry.remove_sink(sink)


class FakeService:
    """What the two live services share. `calls` holds each connection's address, headers and audio."""

    def __init__(self):
        self.calls, self.sockets, self.messages = [], [], []
        self.silent = False  # takes the audio and never answers
        self.answer_s = 0.0

    async def __aenter__(self):
        self.server = await serve(self._serve, "127.0.0.1", 0, process_request=self.check)
        self.url = f"ws://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"
        return self

    async def __aexit__(self, *exc):
        self.server.close()
        await self.server.wait_closed()

    def check(self, connection, request):
        return None

    async def _serve(self, socket):
        call = {"query": parse_qs(urlsplit(socket.request.path).query), "headers": socket.request.headers,
                "path": urlsplit(socket.request.path).path, "audio": bytearray()}
        self.calls.append(call)
        self.sockets.append(socket)
        with contextlib.suppress(Exception):
            await self.talk(socket, call)

    async def hang_up(self):
        await self.sockets[-1].close(1011, "NET-0001")

    @property
    def heard_s(self):
        return sum(len(c["audio"]) for c in self.calls) / 32000


class FakeDeepgram(FakeService):
    runtime, name = DeepgramSTT, "nova-3"

    def check(self, connection, request):
        if request.headers.get("Authorization") != "Token good-key":
            response = connection.respond(401, json.dumps({"err_code": "INVALID_AUTH", "err_msg": "Invalid credentials."}))
            return response

    async def talk(self, socket, call):
        done = 0

        async def results(text, **more):
            await socket.send(json.dumps({"type": "Results", "channel": {"alternatives": [{"transcript": text}]}, **more}))

        async for message in socket:
            if isinstance(message, bytes):
                call["audio"] += message
                if not self.silent:
                    await results(words_in(bytes(call["audio"][done:])), is_final=False)
                continue
            message = json.loads(message)
            self.messages.append(message)
            if message["type"] == "Finalize" and not self.silent:
                text, done = words_in(bytes(call["audio"][done:])), len(call["audio"])
                await asyncio.sleep(self.answer_s)
                await results(text, is_final=True, from_finalize=True)
            elif message["type"] == "CloseStream":
                return


class FakeSarvam(FakeService):
    runtime, name = SarvamSTT, "saaras:v4"

    async def talk(self, socket, call):
        if socket.request.headers.get("api-subscription-key") != "good-key":
            await socket.send(json.dumps({"event": "error", "code": "invalid_subscription_key", "is_fatal": True,
                                          "message": "Invalid API key"}))
            await socket.close(1003)
            return
        await socket.send(json.dumps({"event": "session.begin"}))
        start, speaking, utterance = 0, False, 0
        async for message in socket:
            if isinstance(message, bytes):
                assert speaking, "audio before speech_start"
                call["audio"] += message
                if not self.silent:
                    await socket.send(json.dumps({"event": "transcript.partial", "utterance_idx": utterance,
                                                  "text": words_in(bytes(call["audio"][start:]))}))
                continue
            message = json.loads(message)
            self.messages.append(message)
            if message["event"] == "speech_start":
                speaking, start = True, len(call["audio"])
            elif message["event"] == "speech_end":
                speaking = False
                if not self.silent:
                    await asyncio.sleep(self.answer_s)
                    await socket.send(json.dumps({"event": "transcript.final", "utterance_idx": utterance,
                                                  "text": words_in(bytes(call["audio"][start:])), "language": "hi-IN"}))
                    utterance += 1
            elif message["event"] == "end":
                return


BOTH = pytest.mark.parametrize("service", [FakeDeepgram, FakeSarvam])


def runtime(fake: FakeService, **options):
    return type(fake).runtime(ModelSpec("stt", type(fake).runtime.service, type(fake).name, None,
                                        {"url": fake.url, **options}))


async def until(condition, timeout=3.0):
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


# ---- live speech to text: the runtime -----------------------------------------------------------

@BOTH
async def test_words_come_while_they_talk_and_are_final_after_a_pause(service):
    async with service() as fake:
        rt = runtime(fake, language="en")
        await rt.load()
        stream = await rt.open_stream("en")
        await stream.send(say("where", "is"))
        await until(lambda: stream.text == "where is")
        await stream.finish()
        assert stream.text == "where is"
        await stream.send(say("my", "order"))  # they carry on: the same turn
        await stream.finish()
        assert stream.text == "where is my order"
        stream.start_turn()
        assert stream.text == ""
        await stream.send(say("thanks"))
        await stream.finish()
        assert stream.text == "thanks"
        await stream.close()
        await stream.close()


@BOTH
async def test_a_bad_key_is_said_at_load(service, monkeypatch):
    async with service() as fake:
        env = f"{type(fake).runtime.service.upper()}_API_KEY"
        monkeypatch.setenv(env, "bad-key")
        with pytest.raises(AuthFailed, match=env) as refused:
            await runtime(fake).load()
        assert "bad-key" not in str(refused.value)
        monkeypatch.delenv(env)
        with pytest.raises(AuthFailed, match=f"set the environment variable {env}"):
            await runtime(fake).load()
        monkeypatch.setenv("CLIENT_KEY", "good-key")
        await runtime(fake, api_key_env="CLIENT_KEY").load()


@BOTH
async def test_a_live_runtime_passes_the_conformance_kit(service):
    async with service() as fake:
        assert_conforms(await check_runtime(runtime(fake), stt_audio=say("where", "is")))


@BOTH
async def test_a_silent_call_is_kept_open(service, monkeypatch):
    async with service() as fake:
        rt = runtime(fake)
        stream = await rt.open_stream()
        stream.keep_alive_s = 0.1
        stream._last_sent = 0
        for task in stream._tasks[1:]:  # the one that has just begun its 4 s wait
            task.cancel()
        stream._tasks[1] = asyncio.create_task(stream._keep_alive())
        await until(lambda: len([m for m in fake.messages if m in ({"type": "KeepAlive"}, {"event": "ping"})]) >= 3)
        await stream.close()


async def test_deepgram_s_settings():
    async with FakeDeepgram() as fake:
        await runtime(fake, language="en-IN", keyterm=["Acme", "Zoho"], mip_opt_out=True, params={"numerals": True}).load()
        await runtime(fake).load()
    first, second = (call["query"] for call in fake.calls)
    assert fake.calls[0]["path"] == "/v1/listen"
    assert first["keyterm"] == ["Acme", "Zoho"] and first["mip_opt_out"] == ["true"] and first["numerals"] == ["true"]
    assert first["language"] == ["en-IN"] and second["language"] == ["multi"]
    assert first["model"] == ["nova-3"] and first["endpointing"] == ["false"] and first["encoding"] == ["linear16"]
    with pytest.raises(InvalidRequest, match="nova-3"):
        await DeepgramSTT(ModelSpec("stt", "deepgram", "flux-general-en", None, {})).load()


async def test_sarvam_s_settings():
    async with FakeSarvam() as fake:
        await runtime(fake, language="hi", keyterms=["Acme"]).load()
        await runtime(fake, language="od-IN", stream_type="balanced").load()
        await runtime(fake).load()
    first, odia, detected = (call["query"] for call in fake.calls)
    assert first["language_code"] == ["hi-IN"] and first["endpointing"] == ["manual"] and first["stream_type"] == ["fast"]
    assert json.loads(first["keyterms"][0]) == ["Acme"] and first["model"] == ["saaras:v4"]
    assert odia["language_code"] == ["or-IN"] and odia["stream_type"] == ["balanced"]
    assert detected["language_code"] == ["auto"]


# ---- live speech to text: turns -------------------------------------------------------------------

class Talk:
    """A LiveTranscriber with its stream being read, as the engine does."""

    def __init__(self, fake, **options):
        rt = runtime(fake, **options)
        self.live = LiveTranscriber(lambda: rt.open_stream())
        self.live.RETRY_AFTER_S = 0.05
        self.partials, self.failures = [], []
        self._audio = asyncio.Queue()

    async def __aenter__(self):
        async def audio():
            while (chunk := await self._audio.get()) is not None:
                yield chunk

        async def read():
            async for result in self.live.stream(audio(), on_failure=self.failures.append):
                self.partials.append(result.text)

        self._reading = asyncio.create_task(read())
        await until(lambda: self.live._opening is not None and self.live._opening.done())
        return self

    async def say(self, *words):
        pcm = say(*words)
        for start in range(0, len(pcm), 3200):
            self._audio.put_nowait(pcm[start:start + 3200])
        await until(self._audio.empty)
        await asyncio.sleep(0.02)

    async def __aexit__(self, *exc):
        self._audio.put_nowait(None)
        async with asyncio.timeout(8):
            await self._reading


@BOTH
async def test_each_piece_of_speech_is_sent_once(service):
    async with service() as fake:
        async with Talk(fake) as talk:
            await talk.say("where", "is", "my", "order")
            assert (await talk.live.finalize()).text == "where is my order"
            assert await talk.live.finalize() is None  # nothing new
            talk.live.reset()
            await talk.say("thanks")
            assert (await talk.live.finalize()).text == "thanks"
        assert talk.partials and talk.partials[-1] == "thanks" and not talk.failures
        assert len(fake.calls) == 1 and fake.heard_s == 2.5


@BOTH
async def test_a_lost_connection_loses_no_words(service):
    async with service() as fake:
        async with Talk(fake) as talk:
            await talk.say("where", "is")
            await fake.hang_up()
            await asyncio.sleep(0.05)
            await talk.say("my", "order")
            assert (await talk.live.finalize()).text == "where is my order"
        lengths = [len(p.split()) for p in talk.partials]
        assert lengths == sorted(lengths), "what they see never goes backwards"
        assert len(fake.calls) == 2


@BOTH
async def test_a_connection_lost_during_the_pause_is_replaced(service):
    async with service() as fake, Talk(fake) as talk:
        await talk.say("where", "is")
        fake.answer_s = 0.2
        finishing = asyncio.create_task(talk.live.finalize())
        await asyncio.sleep(0.05)
        await fake.hang_up()
        assert (await finishing).text == "where is"


@BOTH
async def test_one_lost_between_turns_is_no_failure(service):
    async with service() as fake, Talk(fake) as talk:
        await talk.say("where")
        await talk.live.finalize()
        talk.live.reset()
        await fake.hang_up()
        await asyncio.sleep(0.05)
        await talk.say("thanks")
        assert (await talk.live.finalize()).text == "thanks"
        assert not talk.failures


@BOTH
async def test_a_turn_ended_before_its_last_words_keeps_them_out_of_the_next(service):
    async with service() as fake, Talk(fake) as talk:
        await talk.say("where", "is")
        talk.live.reset()  # nobody waited for these
        await talk.say("thanks")
        assert (await talk.live.finalize()).text == "thanks"


@BOTH
async def test_a_cough_the_service_ignores_is_not_a_fault(service):
    async with service() as fake, Talk(fake) as talk:
        fake.silent = True
        await talk.say("")
        assert (await talk.live.finalize()).text == ""
        assert len(fake.calls) == 1 and not talk.failures


async def test_long_noise_gets_one_more_try_and_then_counts_as_no_words(events):
    async with FakeSarvam() as fake:
        async with Talk(fake) as talk:
            fake.silent = True
            await talk.say("", "", "")
            assert (await talk.live.finalize()).text == ""
        assert len(fake.calls) == 2 and [e for e in events if e.name == "stt.no_answer"]


@BOTH
async def test_a_service_that_is_down_fails_the_turn_and_then_recovers(service):
    async with service() as fake:
        rt = runtime(fake)
        up = {"now": False}

        async def connect():
            if not up["now"]:
                raise RuntimeFailure("down")
            return await rt.open_stream()

        live = LiveTranscriber(connect)
        live.RETRY_AFTER_S = 0.0
        for start in range(0, WORD_BYTES * 2, 3200):
            with contextlib.suppress(RuntimeFailure):
                await live.feed(say("where", "is")[start:start + 3200])
        with pytest.raises(RuntimeFailure, match="down"):
            await live.finalize()
        up["now"] = True
        assert (await live.finalize()).text == "where is"  # the audio was kept
        live.close()


# ---- voices ------------------------------------------------------------------------------------

class FakeVoice:
    """ElevenLabs' and Sarvam's streaming endpoints: raw PCM back, in pieces that split samples."""

    def __init__(self, header, refuse=None, chunks=4):
        self.header, self.refuse, self.chunks = header, refuse, chunks
        self.requests = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.headers.get(self.header) != "good-key":
            if self.header == "xi-api-key":
                return httpx.Response(401, json={"detail": {"status": "invalid_api_key", "message": "Invalid API key"}})
            return httpx.Response(403, json={"error": {"message": "Invalid API key", "code": "invalid_api_key_error"}})
        if request.method == "GET":
            return httpx.Response(200, json={}) if "v1" in request.url.path and "nobody" not in request.url.path \
                else httpx.Response(400, json={"detail": {"status": "voice_not_found", "message": "no such voice"}})
        body = json.loads(request.content)
        if not body["text"]:
            return httpx.Response(400, json={"error": {"message": "text is empty"}})
        self.requests.append((request.url, body))
        if self.refuse:
            return httpx.Response(self.refuse[0], json=self.refuse[1])

        async def audio():
            pcm = struct.pack("<2400h", *([700] * 2400))
            for _ in range(self.chunks):
                await asyncio.sleep(0.002)
                yield pcm[:1501]
                yield pcm[1501:]

        return httpx.Response(200, content=audio())


def eleven(fake, model="eleven_flash_v2_5", **options):
    rt = ElevenLabsTTS(ModelSpec("tts", "elevenlabs", model, None, {"voice": "v1ce", **options}))
    rt.transport = httpx.MockTransport(fake.handler)
    return rt


def bulbul(fake, model="bulbul:v4-flash", **options):
    rt = SarvamTTS(ModelSpec("tts", "sarvam", model, None, options))
    rt.transport = httpx.MockTransport(fake.handler)
    return rt


VOICES = pytest.mark.parametrize("make, header", [(eleven, "xi-api-key"), (bulbul, "api-subscription-key")])


@VOICES
async def test_a_voice_passes_the_conformance_kit(make, header):
    assert_conforms(await check_runtime(make(FakeVoice(header, chunks=200))))


@VOICES
async def test_audio_streams_in_whole_samples(make, header):
    rt = make(FakeVoice(header))
    await rt.load()
    chunks = [c async for c in rt.synthesize(TTSRequest(text="Your order shipped."))]
    assert len(chunks) > 1 and all(len(c.pcm) % 2 == 0 and c.sample_rate == 24000 for c in chunks)
    assert b"".join(c.pcm for c in chunks) == struct.pack("<9600h", *([700] * 9600))


@VOICES
async def test_a_bad_voice_key_is_said_at_load(make, header, monkeypatch):
    for name in KEYS:
        monkeypatch.setenv(name, "bad-key")
    with pytest.raises(AuthFailed, match="_API_KEY.*Invalid API key"):
        await make(FakeVoice(header)).load()


@VOICES
async def test_refusals_say_what_went_wrong(make, header):
    for refuse, error, words in [((429, {"error": {"message": "slow down"}}), RateLimited, "slow down"),
                                 ((402, {"error": {"message": "no credits"}}), RuntimeFailure, "credits or plan.*no credits"),
                                 ((400, {"error": {"message": "bad speaker"}}), InvalidRequest, "bad speaker")]:
        rt = make(FakeVoice(header, refuse=refuse))
        await rt.load()
        with pytest.raises(error, match=words):
            [c async for c in rt.synthesize(TTSRequest(text="Hi."))]


@VOICES
async def test_an_interrupted_reply_stops_at_once(make, header):
    rt = make(FakeVoice(header, chunks=5000))
    await rt.load()
    request = TTSRequest(text="A long story.", cancel=CancelToken())
    asyncio.get_running_loop().call_later(0.1, request.cancel.cancel, "interrupted")
    started = asyncio.get_running_loop().time()
    with pytest.raises(Cancelled):
        [c async for c in rt.synthesize(request)]
    assert asyncio.get_running_loop().time() - started < 1


async def test_what_elevenlabs_is_sent():
    fake = FakeVoice("xi-api-key")
    rt = eleven(fake, stability=0.4, speed=1.1, language="hi-IN", enable_logging=False, extra_body={"seed": 7})
    await rt.load()
    [c async for c in rt.synthesize(TTSRequest(text="Hello."))]
    url, body = fake.requests[0]
    assert url.path == "/v1/text-to-speech/v1ce/stream" and dict(url.params) == {
        "output_format": "pcm_24000", "enable_logging": "false"}
    assert body == {"seed": 7, "text": "Hello.", "model_id": "eleven_flash_v2_5", "language_code": "hi",
                    "voice_settings": {"stability": 0.4, "speed": 1.1}}
    rt = eleven(fake, model="eleven_multilingual_v2", language="hi")
    await rt.load()
    [c async for c in rt.synthesize(TTSRequest(text="Hello."))]
    assert "language_code" not in fake.requests[1][1]
    with pytest.raises(InvalidRequest, match="Copy voice ID"):
        await eleven(fake, voice="").load()
    with pytest.raises(InvalidRequest, match="no such voice"):
        await eleven(fake, voice="nobody").load()


async def test_what_sarvam_is_sent():
    fake = FakeVoice("api-subscription-key")
    rt = bulbul(fake, voice="simran_en_customer", speed=1.2, language="or", temperature=0.5)
    await rt.load()
    [c async for c in rt.synthesize(TTSRequest(text="Hello."))]
    assert fake.requests[0][1] == {"text": "Hello.", "model": "bulbul:v4-flash", "language_code": "od-IN", "pace": 1.2,
                                   "output_audio_codec": "linear16", "speech_sample_rate": 24000, "temperature": 0.5,
                                   "speaker": "simran_en_customer"}
    rt = bulbul(fake)
    await rt.load()
    [c async for c in rt.synthesize(TTSRequest(text="Hello."))]
    assert "speaker" not in fake.requests[1][1] and fake.requests[1][1]["language_code"] == "en-IN"
    with pytest.raises(InvalidRequest, match="44100"):
        await bulbul(fake, sample_rate=44100).load()


# ---- naming them ---------------------------------------------------------------------------------

def specs(**agent):
    config = Agent(prompt="hi", **agent).config({})
    return resolve_stage_config("stt", config.stt).spec, resolve_stage_config("tts", config.tts).spec


def test_naming_a_service_in_agent_py():
    stt, tts = specs(stt="deepgram:nova-3", tts=TTS("elevenlabs:eleven_flash_v2_5", voice="abc", stability=0.4))
    assert (stt.runtime, stt.model) == ("deepgram", "nova-3")
    assert (tts.runtime, tts.model, tts.options["voice"]) == ("elevenlabs", "eleven_flash_v2_5", "abc")
    stt, tts = specs(stt=STT("sarvam:saaras:v4", language="hi"),
                     tts=TTS("sarvam:bulbul:v4-flash", speaker="simran_en_customer", pace=1.1, language_code="hi-IN"))
    assert (stt.runtime, stt.model, stt.options["language"]) == ("sarvam", "saaras:v4", "hi")
    assert (tts.model, tts.options["voice"], tts.options["speed"]) == ("bulbul:v4-flash", "simran_en_customer", 1.1)
    _, tts = specs(stt="deepgram:nova-3", tts="sarvam:bulbul:v3")
    assert not tts.options.get("voice"), "a Kokoro voice's name isn't sent to a service"


@pytest.mark.parametrize("agent, says", [
    ({"stt": STT("deepgram:nova-3", keyterms=["a"])}, "Did you mean 'keyterm'"),
    ({"stt": "elevenlabs:scribe"}, "text to speech"),
    ({"stt": "deepgram"}, "deepgram:nova-3"),
    ({"tts": TTS("sarvam:bulbul:v3", voice="shubh", speaker="amit")}, "same setting"),
])
def test_a_mistake_is_said_before_anything_loads(agent, says):
    with pytest.raises((InvalidRequest, AgentError), match=says):
        specs(**agent)


def test_the_core_s_voice_takes_a_service_by_name():
    from fusion_runtime_core import Voice, hosted_tts

    async def brain(messages):
        yield "hi"

    voice = Voice(brain, stt="deepgram:nova-3", language="en", tts=hosted_tts("elevenlabs:eleven_flash_v2_5", voice_id="abc"))
    assert isinstance(voice._stt, DeepgramSTT) and voice._stt.spec.options == {"language": "en"}
    assert voice._tts.spec.options == {"voice": "abc"}
    with pytest.raises(InvalidRequest, match="Did you mean 'stability'"):
        hosted_tts("elevenlabs:x", stabilty=1)


def test_an_adapter_beside_agent_py_is_found_without_importing_it(tmp_path):
    (tmp_path / "client_voice_a1.py").write_text("class MyTTS:\n    def __init__(self, spec): self.spec = spec\n")
    (tmp_path / "agent.py").write_text(
        "from fusion_runtime import Agent, TTS\n"
        'agent = Agent(prompt="hi", tts=TTS("m", runtime="client_voice_a1:MyTTS", voice="x"))\n')
    load_agent(tmp_path / "agent.py")
    import importlib

    assert importlib.import_module("client_voice_a1").MyTTS


async def test_a_whole_clip_can_be_cancelled():
    async with FakeDeepgram() as fake:
        fake.silent = True
        request = STTRequest(audio=say("where", "is", "my"), cancel=CancelToken())
        asyncio.get_running_loop().call_later(0.05, request.cancel.cancel, "hung up")
        started = asyncio.get_running_loop().time()
        [result] = await runtime(fake).transcribe([request])
        assert isinstance(result, Cancelled) and asyncio.get_running_loop().time() - started < 1


# ---- a whole conversation --------------------------------------------------------------------------

class HelloDeepgram(FakeDeepgram):
    """Hears real speech: every half second of it is a word."""

    async def talk(self, socket, call):
        done = 0

        def text():
            return " ".join(["hello", "there", "again", "friend"][: (len(call["audio"]) - done) // WORD_BYTES])

        async for message in socket:
            final = not isinstance(message, bytes)
            if final and json.loads(message)["type"] != "Finalize":
                continue
            if not final:
                call["audio"] += message
            await socket.send(json.dumps({"type": "Results", "is_final": final, "from_finalize": final,
                                          "channel": {"alternatives": [{"transcript": text()}]}}))
            if final:
                done = len(call["audio"])


async def converse(fake, *audio, on_event=lambda e: None):
    from fusion_runtime_core import (
        BargeInState,
        BrainLLM,
        EngineSettings,
        FunctionTTS,
        TurnSettings,
        VoiceEngine,
    )

    asked, events = [], []

    async def brain(messages):
        asked.append(messages[-1].content)
        yield "Okay."

    async def speak(text):
        yield bytes(4800)

    async def mic():
        pcm = b"".join(p if isinstance(p, bytes) else bytes(int(16000 * p) * 2) for p in audio)
        for i in range(0, len(pcm), 640):
            yield pcm[i:i + 640]
            await asyncio.sleep(0.02)

    def hear(event):
        events.append(event)
        on_event(event)

    engine = VoiceEngine(EngineSettings(turn_detection=TurnSettings(min_silence_ms=300)), stt=runtime(fake),
                         tts=FunctionTTS(speak, sample_rate=24000), llm=BrainLLM(brain))
    await engine.initialize()
    try:
        async for _ in engine.run_pipeline(mic(), system_prompt="", on_event=hear, barge_in=BargeInState()):
            pass
    finally:
        await engine.shutdown()
    return asked, events


@pytest.fixture(scope="module")
def speech():
    import wave
    from pathlib import Path

    with wave.open(str(Path(__file__).parents[1] / "core/tests/fixtures/hello.wav")) as w:
        return w.readframes(w.getnframes())


async def test_a_conversation_over_a_live_service(speech):
    async with HelloDeepgram() as fake:
        asked, events = await converse(fake, speech, 1.4, speech, 1.4)
    assert len(asked) == 2 and all(a.startswith("hello there") for a in asked)
    assert not [e for e in events if e["type"] == "error"]
    assert len(fake.calls) == 2  # the check at load, and the call's one connection
    assert fake.heard_s < 2 * len(speech) / 32000 + 1.5, "silence isn't sent, and nothing is sent twice"


async def test_a_conversation_survives_a_lost_connection(speech):
    async with HelloDeepgram() as fake:
        dropped = []

        def drop(event):
            if event["type"] == "transcript" and not dropped:
                dropped.append(asyncio.ensure_future(fake.hang_up()))

        asked, events = await converse(fake, speech, 1.6, speech, 1.4, on_event=drop)
    assert dropped and len(asked) == 2 and not [e for e in events if e["type"] == "error"]
