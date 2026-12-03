#!/usr/bin/env python3
"""Your own agent as the brain of a voice conversation, with fusion-runtime-core.

fusion-runtime-core does the voice part: voice detection, when the user's turn is over,
interruptions, speaking a reply sentence by sentence as it streams. You bring the brain (any
function that turns the conversation into text) and the speech models.

    python3 examples/bring_your_own_brain.py                     # the test recording
    python3 examples/bring_your_own_brain.py my-recording.wav    # 16 kHz mono 16-bit

The recording plays as if it were a microphone; the spoken reply is saved to brain_reply.wav.

Speech: with fusion-runtime installed and its development models downloaded (`frun models
pull`), this uses Whisper and Kokoro. With only fusion-runtime-core it uses the built-in fakes
(the "transcript" is a sample count and the "voice" a tone), which is enough to see the engine
work. Your own speech-to-text and text-to-speech go in the same two slots: implement
`fusion_runtime_core.contract.STTRuntime` and `TTSRuntime`.
"""
import asyncio
import sys
import wave
from pathlib import Path

from fusion_runtime_core import BrainLLM, EngineSettings, TurnSettings, VoiceEngine

RECORDING = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "hello.wav"
OUTPUT_RATE = 24000
CHUNK = 640  # 20 ms of 16 kHz 16-bit mono


# ---- the brain: replace this with your agent ------------------------------------------------

async def brain(messages, turn):
    """messages: the system prompt, then the conversation; the last one is what was just said.

    Yield the reply in pieces: speech starts as soon as the first sentence is complete. Your
    agent keeps its own memory and tools; the engine only needs the words. `turn` is for an
    agent with its own state: which conversation and turn this is, and `turn.replaces`, a turn
    the user took back by carrying on after a pause (its words are in this message too).
    """
    if turn.replaces:
        print(f"  ({turn.turn_id} replaces {turn.replaces}: undo anything done for it)")

    heard = messages[-1].content.strip().rstrip(".?!")
    yield f"You said: {heard}."
    await asyncio.sleep(0.2)  # e.g. your agent thinking, or a model streaming from somewhere else
    yield " What would you like to do next?"


# ---- speech ---------------------------------------------------------------------------------

def speech_models():
    """Whisper and Kokoro from fusion-runtime when they're there, otherwise the core's fakes."""
    try:
        from fusion_runtime.config import DEVELOPMENT_CONFIG
        from fusion_runtime.registry import create_runtime
        from fusion_runtime.resolver import resolve_stage_config

        stt = create_runtime(resolve_stage_config("stt", DEVELOPMENT_CONFIG.stt).spec)
        tts = create_runtime(resolve_stage_config("tts", DEVELOPMENT_CONFIG.tts).spec)
        return stt, tts, "Whisper + Kokoro (fusion-runtime)"
    except Exception as e:  # not installed, or models not downloaded
        from fusion_runtime_core.testing.fakes import FakeSTTRuntime, FakeTTSRuntime, fake_spec

        reason = type(e).__name__
        return FakeSTTRuntime(fake_spec("stt")), FakeTTSRuntime(fake_spec("tts")), f"fakes ({reason})"


async def microphone(path: Path):
    """The recording, then a second of silence so the turn can end, in real time."""
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            sys.exit(f"{path} must be 16 kHz mono 16-bit")
        audio = w.readframes(w.getnframes()) + bytes(16000 * 2)
    for i in range(0, len(audio), CHUNK):
        yield audio[i:i + CHUNK]
        await asyncio.sleep(0.02)


def show(event):
    if event.get("type") == "transcript" and event.get("is_final"):
        print(f"  user:  {event['text']}")
    elif event.get("type") == "response" and event.get("is_final"):
        print(f"  agent: {event['text']}")


async def main():
    recording = Path(sys.argv[1]) if len(sys.argv) > 1 else RECORDING
    stt, tts, which = speech_models()
    engine = VoiceEngine(
        EngineSettings(turn_detection=TurnSettings(min_silence_ms=500), output_sample_rate=OUTPUT_RATE),
        stt=stt, llm=BrainLLM(brain), tts=tts,
    )
    print(f"speech: {which}")
    await engine.initialize()
    reply = bytearray()
    try:
        async for audio in engine.run_pipeline(microphone(recording), system_prompt="You are a helpful assistant.",
                                               on_event=show):
            reply.extend(audio)  # in an app: play it as it arrives
    finally:
        await engine.shutdown()
    with wave.open("brain_reply.wav", "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(OUTPUT_RATE)
        out.writeframes(bytes(reply))
    print(f"saved {len(reply) / 2 / OUTPUT_RATE:.1f} s of reply to brain_reply.wav")


if __name__ == "__main__":
    asyncio.run(main())
