# fusion-runtime-core

**The voice layer for any agent. Bring your own brain.**

`fusion-runtime-core` is the real-time voice engine from
[fusion-runtime](https://github.com/SamarthUrs18/fusion-runtime), as its own small package: voice
detection, turn taking, interruptions, echo cancellation and speaking early. No torch and no
speech models. It needs only numpy and onnxruntime, so it fits inside a desktop app or an
existing agent.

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
| Echo cancellation and resampling, numpy only | `fusion_runtime_core.audio.echo_canceller` |
| Speaking early: splitting a streamed reply into speakable pieces | `fusion_runtime_core.engine.text`, `.engine.streaming` |
| Dead-audio and format checks | `fusion_runtime_core.engine.audio_watch`, `.engine.audio_format` |
| The conversation loop itself, given its speech models and a brain | `fusion_runtime_core.VoiceEngine` |
| Bring your own brain: any agent function as the LLM | `fusion_runtime_core.BrainLLM` |
| Plug-in contracts for speech-to-text, text-to-speech, LLM and turn detector | `fusion_runtime_core.contract` |
| Telemetry: structured events and per-turn timelines | `fusion_runtime_core.telemetry` |

## A conversation with your own agent

```python
from fusion_runtime_core import BrainLLM, VoiceEngine

async def brain(messages):            # the system prompt, then the conversation so far
    async for piece in my_agent.stream(messages[-1].content):
        yield piece                   # spoken a sentence at a time, as it arrives

engine = VoiceEngine(stt=my_speech_to_text, llm=BrainLLM(brain), tts=my_text_to_speech)
await engine.initialize()
async for audio in engine.run_pipeline(microphone_chunks(), system_prompt="..."):
    play(audio)                       # 16-bit mono PCM, 24 kHz by default
```

`microphone_chunks()` yields 16-bit mono PCM at `EngineSettings.sample_rate` (16 kHz by
default; other rates are resampled). The engine decides when the user has finished, sends what
they said to your brain, speaks the reply as it streams, and stops speaking (and closes your
brain's generator) when the user talks over it. Your agent keeps its own memory and tools. One
engine serves several conversations at once; each `run_pipeline` call is one.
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
made) runs to its end before the brain is closed.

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
