<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SamarthUrs18/fusion-runtime/main/docs/brand/logo-dark.png">
    <img alt="fusion-runtime" src="https://raw.githubusercontent.com/SamarthUrs18/fusion-runtime/main/docs/brand/logo-light.png" width="340">
  </picture>
</p>

# fusion-runtime-core

**The voice layer for any agent. Bring your own brain.**

`fusion-runtime-core` is the real-time voice engine from
[fusion-runtime](https://github.com/SamarthUrs18/fusion-runtime), as its own small package: voice
detection, turn taking, interruptions and speaking early, plus an echo canceller. No torch and no
speech models. It needs only numpy and onnxruntime, so it fits inside a desktop app or an
existing agent. Importing it turns off onnxruntime's built-in Microsoft usage telemetry; to
keep that on, set `ORT_DISABLE_TELEMETRY=0` before the import. If your app imports onnxruntime
before this package, set `ORT_DISABLE_TELEMETRY=1` yourself: onnxruntime reads it only once, when
it's imported (you'll get a warning when this happens).

```bash
pip install fusion-runtime-core
```

If you want a complete self-hosted voice agent (Whisper, an LLM, Kokoro, a WebSocket server and
phone calls), install `fusion-runtime` instead. It is built on this package and installs it for you.

## What's in it

| Piece | Module |
|---|---|
| Voice detection: Silero VAD on onnxruntime. The model ships in the package, so nothing is downloaded. One loaded model serves any number of audio streams. | `fusion_runtime_core.vad.silero_onnx` |
| Turn taking: a real end of turn vs. a pause to think | `fusion_runtime_core.turns`, `fusion_runtime_core.vad.turn` |
| Interruptions (barge-in) | `fusion_runtime_core.engine.barge_in` |
| Echo cancellation and resampling, numpy only. You connect it to your own audio: each block of microphone audio goes in with the speaker audio played alongside it. The engine doesn't do this on its own yet; fusion-runtime's `frun talk` does it for you. | `fusion_runtime_core.audio.echo_canceller` |
| Speaking early: splitting a streamed reply into speakable pieces | `fusion_runtime_core.engine.text`, `.engine.streaming` |
| Dead-audio and format checks | `fusion_runtime_core.engine.audio_watch`, `.engine.audio_format` |
| The conversation loop itself, given its speech models and a brain | `fusion_runtime_core.VoiceEngine` |
| Bring your own brain: any agent function as the LLM | `fusion_runtime_core.BrainLLM` |
| Plug-in contracts for speech-to-text, text-to-speech, LLM and turn detector | `fusion_runtime_core.contract` |
| Telemetry: structured events and per-turn timelines | `fusion_runtime_core.telemetry` |

## A conversation with your own agent

Your LLM writes the replies; the engine speaks them. Here it's a model behind an OpenAI-compatible
API (Ollama on this machine; vLLM, llama.cpp's llama-server and hosted APIs work the same way):

```python
from openai import AsyncOpenAI
from fusion_runtime_core import BargeInState, BrainLLM, VoiceEngine

llm = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="unused")

async def brain(messages):            # the system prompt, then the conversation so far
    reply = await llm.chat.completions.create(
        model="llama3.1:8b", stream=True,
        messages=[{"role": m.role, "content": m.content} for m in messages])
    async for chunk in reply:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content   # spoken a sentence at a time, as it arrives

engine = VoiceEngine(stt=my_speech_to_text, llm=BrainLLM(brain), tts=my_text_to_speech)
await engine.initialize()

barge_in = BargeInState()
speaker.on_playing = barge_in.set_playing   # your speaker reports when it starts and stops

def on_event(event):
    if event["type"] == "interrupted":
        speaker.flush()               # the user talked over her: stop playing, now

async for audio in engine.run_pipeline(microphone_chunks(), system_prompt="...",
                                       barge_in=barge_in, on_event=on_event):
    speaker.play(audio)               # 16-bit mono PCM, 24 kHz by default
```

`microphone_chunks()` yields 16-bit mono PCM at `EngineSettings.sample_rate` (16 kHz by
default; other rates are resampled). The engine decides when the user has finished, sends what
they said to your brain, speaks the reply as it streams, and when the user talks over it, stops
the reply and closes your brain's generator. An `async` brain stops even in the middle of a wait
(thinking, or running a tool). One engine serves several conversations at once; each `run_pipeline`
call is one.

**Already have an agent?** Call it in the brain instead of the model: whatever it yields is
spoken, and it keeps its own memory and tools.

```python
async def brain(messages):
    async for piece in my_agent.stream(messages[-1].content):   # LangChain, your own code, ...
        yield piece
```

**Playback.** A reply usually takes longer to say than to make, so it is still playing after the
engine has handed over all its audio. For talking over that part to stop it, the engine has to
know it's still playing: report it with `barge_in.set_playing(True / False)`. On an
`{"type": "interrupted"}` event, drop the audio you haven't played yet.

**When a turn fails.** If your brain (or the model) raises, that turn is reported as an
`{"type": "error", "conversation_continues": true, ...}` event, nothing is said for it, and the
engine keeps listening: the user can just ask again. After `TurnSettings.max_failed_turns` (3)
failures in a row, run_pipeline raises the last one.

**Your agent's own state.** A brain can take a second argument, `turn`:

```python
async def brain(messages, turn):
    turn.session_id   # which conversation: each run_pipeline call is its own
    turn.turn_id      # this turn, unique within it
    turn.replaces     # set when the user paused, your agent was asked, then they carried on:
                      # that turn is withdrawn and messages[-1] holds both parts. Undo or ignore
                      # what you did for it, or your agent acts twice.
```

A plain `def` brain (or one that returns a plain iterator) runs on worker threads, so a blocking
call in it doesn't stall the engine: other conversations, and listening in this one, carry on.
But a thread can't be stopped from outside: when the user cuts in, the call (or the piece being
made) runs to its end before the brain is closed. For a brain that stops mid-wait, use `async def`.

Speech-to-text and text-to-speech plug in through `fusion_runtime_core.contract.STTRuntime` and
`TTSRuntime`. fusion-runtime's Whisper and Kokoro are such runtimes, and
[`examples/bring_your_own_brain.py`](https://github.com/SamarthUrs18/fusion-runtime/blob/main/examples/bring_your_own_brain.py)
uses them when they're installed, or the built-in fakes (`fusion_runtime_core.testing.fakes`) when
they aren't.

Settings (when a turn ends, how long the user must talk to interrupt, voice detection
thresholds) are `EngineSettings`, `TurnSettings` and `VADSettings` in `fusion_runtime_core.config`,
with the same names and defaults as fusion-runtime's configuration.

## Voice detection on its own

```python
import numpy as np
from fusion_runtime_core.vad.silero_onnx import SileroOnnx

model = SileroOnnx()              # load once, share across streams
stream = model.stream()           # one per audio stream
p = stream(frame, 16000)          # frame: 512 float32 samples in -1..1 at 16 kHz -> speech probability
```

Each call takes about 0.1 ms on a laptop CPU.

## Licence

Apache-2.0. The bundled Silero VAD model is MIT (Silero Team); see `NOTICE`.
