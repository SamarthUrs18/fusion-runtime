"""Any function as speech-to-text or text-to-speech: async or plain, all at once or in pieces."""
import asyncio
import time
import wave
from pathlib import Path

import pytest

from fusion_runtime_core import (
    BrainLLM,
    EngineSettings,
    FunctionSTT,
    FunctionTTS,
    TurnSettings,
    VoiceEngine,
)
from fusion_runtime_core.contract import (
    Cancelled,
    CancelToken,
    RuntimeFailure,
    STTRequest,
    Transcript,
    TTSRequest,
)

FIXTURES = Path(__file__).parent / "fixtures"
SECOND_24K = bytes(24000 * 2)  # one second of silence, 16-bit mono at 24 kHz


async def _transcribe(stt, audio=b"\x00\x00" * 160, language=None):
    [result] = await stt.transcribe([STTRequest(audio=audio, language=language)])
    return result


async def _speak(tts, text="Hello.", **kwargs):
    return [chunk async for chunk in tts.synthesize(TTSRequest(text=text, **kwargs))]


# ---- speech-to-text ----------------------------------------------------------------------------

async def test_an_async_function_hears():
    async def transcribe(pcm16):
        return f"  heard {len(pcm16)} bytes  "

    result = await _transcribe(FunctionSTT(transcribe))
    assert isinstance(result, Transcript) and result.text == "heard 320 bytes"


async def test_a_plain_function_runs_off_the_event_loop():
    def transcribe(pcm16):
        time.sleep(0.2)  # a blocking recogniser
        return "hello"

    stt = FunctionSTT(transcribe)
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    running = asyncio.create_task(ticker())
    try:
        assert (await _transcribe(stt)).text == "hello"
    finally:
        running.cancel()
    assert ticks >= 10, "the event loop was blocked while it transcribed"


async def test_the_language_is_passed_when_asked_for_and_a_transcript_kept():
    def transcribe(pcm16, language=None):
        return Transcript(text="namaste", language=language, confidence=0.9)

    result = await _transcribe(FunctionSTT(transcribe), language="hi")
    assert (result.text, result.language, result.confidence) == ("namaste", "hi", 0.9)


async def test_a_failing_recogniser_fails_only_its_request():
    def transcribe(pcm16):
        raise ConnectionError("speech service unreachable")

    result = await _transcribe(FunctionSTT(transcribe, name="cloud_stt"))
    assert isinstance(result, RuntimeFailure) and "cloud_stt" in str(result) and "unreachable" in str(result)

    result = await _transcribe(FunctionSTT(lambda pcm16: 42))
    assert isinstance(result, RuntimeFailure) and "return the text" in str(result)


def test_it_takes_a_function():
    with pytest.raises(TypeError):
        FunctionSTT("whisper")
    with pytest.raises(TypeError):
        FunctionTTS("kokoro", sample_rate=24000)
    with pytest.raises(ValueError):
        FunctionTTS(lambda text: b"", sample_rate=0)


# ---- text-to-speech ----------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["async_generator", "coroutine", "plain", "plain_generator"])
async def test_audio_all_at_once_or_in_pieces_comes_out_in_100_ms_pieces(kind):
    async def async_generator(text):
        yield SECOND_24K[:24000]
        yield SECOND_24K[24000:]

    async def coroutine(text):
        return SECOND_24K

    def plain(text):
        return SECOND_24K

    def plain_generator(text):
        yield SECOND_24K[:24000]
        yield SECOND_24K[24000:]

    fn = {"async_generator": async_generator, "coroutine": coroutine, "plain": plain,
          "plain_generator": plain_generator}[kind]
    chunks = await _speak(FunctionTTS(fn, sample_rate=24000))
    assert b"".join(c.pcm for c in chunks) == SECOND_24K
    assert all(c.sample_rate == 24000 for c in chunks)
    assert max(len(c.pcm) for c in chunks) == 4800, "pieces of 100 ms, so a cut-in stops it quickly"


async def test_voice_and_speed_are_passed_when_asked_for():
    asked = []

    def synthesize(text, voice=None, speed=1.0):
        asked.append((text, voice, speed))
        return b"\x00\x00"

    await _speak(FunctionTTS(synthesize, sample_rate=24000), voice="af_heart", speed=1.2)
    assert asked == [("Hello.", "af_heart", 1.2)]


async def test_a_cancelled_request_stops_between_pieces():
    cancel = CancelToken()
    tts = FunctionTTS(lambda text: SECOND_24K, sample_rate=24000)
    stream = tts.synthesize(TTSRequest(text="Hello.", cancel=cancel))
    first = await stream.__anext__()
    assert len(first.pcm) == 4800
    cancel.cancel()
    with pytest.raises(Cancelled):
        await stream.__anext__()


async def test_a_failing_voice_raises_a_runtime_failure():
    async def synthesize(text):
        raise TimeoutError("voice service timed out")
        yield b""  # pragma: no cover

    with pytest.raises(RuntimeFailure, match="timed out"):
        await _speak(FunctionTTS(synthesize, sample_rate=24000, name="cloud_tts"))

    with pytest.raises(RuntimeFailure, match="PCM bytes"):
        await _speak(FunctionTTS(lambda text: "not audio", sample_rate=24000))


# ---- a whole turn ------------------------------------------------------------------------------

async def test_a_spoken_turn_through_your_own_speech_functions():
    """Real voice detection on a real recording; the functions are yours."""
    with wave.open(str(FIXTURES / "hello.wav")) as w:
        speech = w.readframes(w.getnframes())

    async def mic():
        audio = speech + bytes(16000 * 2 * 2)
        for i in range(0, len(audio), 640):
            yield audio[i:i + 640]
            await asyncio.sleep(0.02)

    heard = []

    def transcribe(pcm16):
        return "hello there"

    async def synthesize(text):
        yield bytes(int(24000 * 0.3) * 2)

    async def brain(messages):
        heard.append(messages[-1].content)
        yield "Hi. How can I help?"

    engine = VoiceEngine(EngineSettings(turn_detection=TurnSettings(min_silence_ms=400)),
                         stt=FunctionSTT(transcribe), llm=BrainLLM(brain),
                         tts=FunctionTTS(synthesize, sample_rate=24000))
    await engine.initialize()
    try:
        audio = b"".join([chunk async for chunk in engine.run_pipeline(mic(), system_prompt="Test.")])
    finally:
        await engine.shutdown()
    assert heard == ["hello there"]
    assert len(audio) > 0, "the reply was spoken"


@pytest.mark.parametrize("sizes", [(999, 1001), (1, 1, 1, 1997), (4801, 4799, 3)])
async def test_pieces_cut_in_the_middle_of_a_sample_are_put_back_together(sizes):
    """A network stream is cut anywhere: an odd-sized piece crashed the resampler, or sent noise."""
    sound = bytes(i % 251 for i in range(sum(sizes)))

    async def synthesize(text):
        at = 0
        for size in sizes:
            yield sound[at:at + size]
            at += size

    chunks = await _speak(FunctionTTS(synthesize, sample_rate=22050))
    assert all(len(c.pcm) % 2 == 0 and c.pcm for c in chunks)
    assert b"".join(c.pcm for c in chunks) == sound[:len(sound) // 2 * 2]
