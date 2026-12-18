#!/usr/bin/env python3
"""Your own agent as the brain of a voice conversation, with fusion-runtime-core.

fusion-runtime-core does the voice part: voice detection, when the user's turn is over,
interruptions, speaking a reply sentence by sentence as it streams. You bring the brain (your
LLM, or an agent of your own) and the speech models.

    pip install openai                                           # the client for the LLM below
    python3 examples/bring_your_own_brain.py                     # the test recording
    python3 examples/bring_your_own_brain.py my-recording.wav    # 16 kHz mono 16-bit

The recording plays as if it were a microphone; the spoken reply is saved to brain_reply.wav.

The brain: an LLM behind any OpenAI-compatible API answers. By default that's Ollama on this
machine (http://localhost:11434/v1, model llama3.1:8b), so nothing leaves it; vLLM and llama.cpp's
llama-server work the same way. Point it elsewhere with LLM_URL, LLM_MODEL and LLM_API_KEY. With
no LLM reachable it falls back to echoing what was said, so the voice part still runs.

Speech: with `pip install "fusion-runtime-core[speech]"` this uses Whisper and Kokoro, downloading
them the first time (about 400 MB, from Hugging Face). Without it, it uses the built-in fakes (the
"transcript" is a sample count and the "voice" a tone), which is enough to see the engine work.
Your own speech-to-text and text-to-speech go in the same two slots: FunctionSTT and FunctionTTS
turn any function into one.
"""
import asyncio
import os
import sys
import wave
from pathlib import Path

from fusion_runtime_core import BargeInState, BrainLLM, EngineSettings, TurnSettings, VoiceEngine

RECORDING = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "hello.wav"
OUTPUT_RATE = 24000
CHUNK = 640  # 20 ms of 16 kHz 16-bit mono


# ---- the brain: replace this with your agent ------------------------------------------------

LLM_URL = os.environ.get("LLM_URL", "http://localhost:11434/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.1:8b")
llm = None  # set in pick_brain()


async def brain(messages):
    """The LLM answers. messages: the system prompt, then the conversation so far.

    Yield the reply in pieces: speech starts as soon as the first sentence is complete. To use an
    agent of your own (LangChain, your own code), call it here instead: whatever it yields is
    spoken, and it keeps its own memory and tools.
    """
    reply = await llm.chat.completions.create(
        model=LLM_MODEL, stream=True,
        messages=[{"role": m.role, "content": m.content} for m in messages],
    )
    async for chunk in reply:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


async def echo_brain(messages, turn):
    """The fallback with no LLM: repeats what was said, so the voice part can still be tried.

    `turn` is for an agent with its own state: which conversation and turn this is, and
    `turn.replaces`, a turn the user took back by carrying on after a pause (its words are in
    this message too).
    """
    if turn.replaces:
        print(f"  ({turn.turn_id} replaces {turn.replaces}: undo anything done for it)")
    heard = messages[-1].content.strip().rstrip(".?!")
    yield f"You said: {heard}."
    await asyncio.sleep(0.2)
    yield " What would you like to do next?"


async def pick_brain():
    """The LLM if one answers at LLM_URL, otherwise the echo."""
    global llm
    try:
        from openai import AsyncOpenAI
    except ImportError:
        return echo_brain, "echo, not an LLM (pip install openai to use one)"
    llm = AsyncOpenAI(base_url=LLM_URL, api_key=os.environ.get("LLM_API_KEY", "unused"))
    try:
        await llm.models.list()
    except Exception as e:
        return echo_brain, f"echo, not an LLM (nothing answered at {LLM_URL}: {type(e).__name__})"
    return brain, f"{LLM_MODEL} at {LLM_URL}"


# ---- speech ---------------------------------------------------------------------------------

async def speech_models():
    """Whisper and Kokoro from the core's [speech] extra, downloaded the first time; otherwise fakes."""
    try:
        import faster_whisper  # noqa: F401  (installed by [speech])
        import kokoro_onnx  # noqa: F401

        from fusion_runtime_core import Models

        models = Models()
        for model_id in ("whisper-tiny.en", "kokoro-v1.0"):
            if not models.get(model_id).installed:
                print(f"downloading {model_id} ({models.get(model_id).size_mb} MB)...")
                await models.download(model_id, on_progress=lambda done, total: print(
                    f"  {done / total:.0%}", end="\r", flush=True))
                print()
        stt = models.stt("whisper-tiny.en", language="en")
        tts = models.tts("kokoro-v1.0", voice="af_heart")
        return stt, tts, "Whisper + Kokoro"
    except Exception as e:  # [speech] not installed, or the download failed
        from fusion_runtime_core.testing.fakes import FakeSTTRuntime, FakeTTSRuntime, fake_spec

        if isinstance(e, ImportError):
            reason = 'pip install "fusion-runtime-core[speech]" for real speech'
        else:
            reason = f"Whisper or Kokoro isn't ready: {e}"
        return FakeSTTRuntime(fake_spec("stt")), FakeTTSRuntime(fake_spec("tts")), f"stand-ins, not real speech ({reason})"


async def microphone(path: Path):
    """The recording, then a second of silence so the turn can end, in real time."""
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            sys.exit(f"{path} must be 16 kHz mono 16-bit")
        audio = w.readframes(w.getnframes()) + bytes(16000 * 2)
    for i in range(0, len(audio), CHUNK):
        yield audio[i:i + CHUNK]
        await asyncio.sleep(0.02)


class Speaker:
    """Stands in for a sound card: plays at real time, so it is still playing after the engine has
    handed over all the audio, and it can be stopped. What it played is what the user heard."""

    def __init__(self, barge_in: BargeInState, rate: int):
        self.barge_in, self.step = barge_in, int(rate * 0.02) * 2  # 20 ms
        self.queued, self.played = bytearray(), bytearray()

    def play(self, pcm: bytes):
        self.queued.extend(pcm)

    def flush(self):  # the user talked over her: what hasn't played yet is dropped
        self.queued.clear()

    async def run(self):
        while True:
            piece = bytes(self.queued[:self.step])
            del self.queued[:self.step]
            self.played.extend(piece)
            self.barge_in.set_playing(bool(piece))  # so talking over the end of a reply stops it
            await asyncio.sleep(0.02)


def show(event):
    if event.get("type") == "transcript" and event.get("is_final"):
        print(f"  user:  {event['text']}")
    elif event.get("type") == "response" and event.get("is_final"):
        print(f"  agent: {event['text']}")


async def main():
    recording = Path(sys.argv[1]) if len(sys.argv) > 1 else RECORDING
    stt, tts, which = await speech_models()
    chosen, brain_is = await pick_brain()
    engine = VoiceEngine(
        EngineSettings(turn_detection=TurnSettings(min_silence_ms=500), output_sample_rate=OUTPUT_RATE),
        stt=stt, llm=BrainLLM(chosen), tts=tts,
    )
    print(f"speech: {which}")
    print(f"brain:  {brain_is}")
    await engine.initialize()
    barge_in = BargeInState()
    speaker = Speaker(barge_in, OUTPUT_RATE)
    playing = asyncio.create_task(speaker.run())

    def on_event(event):
        if event["type"] == "interrupted":
            speaker.flush()
        show(event)

    try:
        async for audio in engine.run_pipeline(microphone(recording), system_prompt="You are a friendly voice assistant. Answer in one or two short sentences.",
                                               barge_in=barge_in, on_event=on_event):
            speaker.play(audio)
        while speaker.queued:  # let the end of the reply play
            await asyncio.sleep(0.05)
    finally:
        playing.cancel()
        await engine.shutdown()
    reply = speaker.played
    with wave.open("brain_reply.wav", "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(OUTPUT_RATE)
        out.writeframes(bytes(reply))
    print(f"saved {len(reply) / 2 / OUTPUT_RATE:.1f} s of reply to brain_reply.wav")


if __name__ == "__main__":
    asyncio.run(main())
