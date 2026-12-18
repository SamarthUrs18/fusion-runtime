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

With speech models on the machine (Whisper-family speech-to-text, Kokoro text-to-speech), and a
model list and downloads your app can show:

```bash
pip install "fusion-runtime-core[speech]"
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
| Bring your own brain: any agent function, or a LangGraph graph, as the LLM | `fusion_runtime_core.BrainLLM`, `.LangGraphBrain` |
| Speech models: list, download with progress, cancel, delete, open (`[speech]`) | `fusion_runtime_core.Models` |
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

A compiled LangGraph graph needs no function: `BrainLLM(graph)`. Only the words of its reply are
spoken (not tool calls or results), a graph with a checkpointer gets one thread per conversation,
and when the user talks over a reply, cuts in mid-run or carries on after a pause, the turn is
rebuilt from the checkpoint before it with what was really said and heard.
`BrainLLM(LangGraphBrain(graph, nodes=["agent"]))` speaks only the nodes named.

**What the user heard.** `messages` holds only what they heard of earlier replies. A reply they
talked over has `cut_off=True`, so an agent with its own history can tell; a model is never sent
the flag.

**Numbers read out in pieces.** When the words so far end in a number, the engine waits 1 s
instead of the usual pause, since people read phone and order numbers out a few digits at a time.
`VoiceEngine(..., wait_rules=[NumbersReadOut(acknowledge="Mm-hm.")])` also says "Mm-hm." after each
piece while the turn stays open (`acknowledge="repeat"` reads it back), and the brain gets the whole
number in one message. The acknowledgement comes as a `{"type": "response", "acknowledgement": true}`
event. Write your own rule by subclassing `WaitRule` (see `fusion_runtime_core.contract.turn`);
`wait_rules=[]` turns the defaults off.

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

**Your own speech.** Any function becomes speech-to-text or text-to-speech: Apple speech, a cloud
API, a model you load yourself.

```python
from fusion_runtime_core import FunctionSTT, FunctionTTS

async def transcribe(pcm16: bytes) -> str:        # 16-bit mono PCM, 16 kHz
    return await my_recogniser(pcm16)

async def synthesize(text: str):                  # 16-bit mono PCM, at the rate you give below
    async for pcm in my_voice.stream(text):
        yield pcm

engine = VoiceEngine(stt=FunctionSTT(transcribe), llm=BrainLLM(brain),
                     tts=FunctionTTS(synthesize, sample_rate=24000))
```

A plain `def` works too and runs on a worker thread. Text-to-speech can return all the audio at
once or yield it in pieces; either way it's sent on 100 ms at a time, so talking over the agent
stops it quickly. A function that raises fails only that request, and the conversation goes on.
`transcribe` may take `language=`, and `synthesize` may take `voice=` and `speed=`.

**Speech models on the machine.** With `[speech]` installed, `Models` lists the speech models,
downloads them, and opens one for the engine. It's built for an app's model picker:

```python
from fusion_runtime_core import Models

models = Models()                     # or Models("~/Library/Application Support/MyApp/models")

for model in models.list("stt"):      # "stt", "tts", or all of them
    print(model.id, model.size_mb, model.license, model.installed)

download = models.download("whisper-small", on_progress=lambda done, total: bar.set(done / total))
await download                        # download.cancel() stops it within a moment
models.delete("whisper-tiny.en")

engine = VoiceEngine(stt=models.stt("whisper-small", language="en"),
                     tts=models.tts("kokoro-v1.0", voice="af_heart"), llm=BrainLLM(brain))
```

Downloads come from Hugging Face, at a pinned revision, and only when `download()` is called:
nothing is fetched when the package is imported, the list is read or a model is opened. Each file's
size is checked, and its SHA-256 where Hugging Face publishes one, before it's put in place. A
cancelled or broken download keeps what arrived, and the next `download()` carries on from there.
The default folder is `FUSION_MODEL_DIR`, else `~/.cache/fusion-runtime/models`, the same one
fusion-runtime uses, so a model downloaded by either is found by both. Kokoro's phoneme step uses
espeak-ng, which is GPL-3.0: check that fits before you ship `[speech]` inside an app you distribute.

For more control, implement `fusion_runtime_core.contract.STTRuntime` and `TTSRuntime` directly.
The runtimes `Models` opens are such runtimes, and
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
