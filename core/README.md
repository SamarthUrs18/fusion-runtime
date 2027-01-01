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
detection, turn taking, interruptions, speaking early and echo cancellation. No torch. It needs only
numpy and onnxruntime, so it fits inside a desktop app or an existing agent; speech models and the
microphone are optional extras. Importing it turns off onnxruntime's built-in Microsoft usage telemetry; to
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

And with this machine's microphone and speakers, echo cancelled (Linux also needs
`sudo apt install libportaudio2`):

```bash
pip install "fusion-runtime-core[speech,audio]"
```

If you want a complete self-hosted voice agent (Whisper, an LLM, Kokoro, a WebSocket server and
phone calls), install `fusion-runtime` instead. It is built on this package and installs it for you.

## Talk to your agent

```python
from openai import AsyncOpenAI
from fusion_runtime_core import Voice

llm = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="unused")   # any OpenAI-compatible API

async def brain(messages):           # the conversation in, your LLM's reply out
    reply = await llm.chat.completions.create(
        model="llama3.1:8b", stream=True,
        messages=[{"role": m.role, "content": m.content} for m in messages])
    async for chunk in reply:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content   # spoken a sentence at a time, as it arrives

voice = Voice(brain=brain, stt="whisper-tiny.en", tts="kokoro-v1.0",
              greeting="Hi, how can I help?")
voice.talk()                         # this machine's mic and speakers, until Ctrl+C
```

That's a whole voice agent. Put your own agent in the brain instead of the model (LangChain, your
own code): whatever it yields is spoken, and it keeps its own memory and tools. A compiled LangGraph
graph needs no function: `Voice(brain=graph, ...)`.

`talk()` removes the agent's own voice from the microphone, so you can talk over it on laptop
speakers as well as on headphones. For the first second or so of its first reply the microphone
stays closed, while it learns which of the two you're on and what your room sounds like.

In an app with its own audio, use `run()`. Each call is one conversation, and one `Voice` can hold
several at once:

```python
voice.on("interrupted", speaker.flush)             # they talked over the agent: stop playing, now

async for audio in voice.run(mic_chunks(), playing=speaker.is_playing):
    speaker.play(audio)                            # 16-bit mono PCM at voice.output_rate
```

- **`mic_chunks()`** yields 16-bit mono PCM at 16 kHz (`EngineSettings.sample_rate`), without the
  agent's own voice in it if it plays on speakers (see *Echo* below).
- **`playing`** says whether the agent is coming out of the speaker right now. A reply is made faster
  than it's said, so this is what lets people talk over the end of one. Without it, audio is taken to
  play in real time as you receive it.
- **`voice.on(event, handler)`** hears `transcript`, `response`, `interrupted`, `error`, `download`
  and the rest (`fusion_runtime_core.voice.EVENTS`). A handler gets the event if it takes an argument.
  `run(..., on_event=...)` gets one conversation's events only.
- **`stt` and `tts`** are names of [speech models](#your-own-speech-and-models), downloaded when the
  voice first loads (`download=False` raises instead, and nothing goes over the network), or your own
  `FunctionSTT` and `FunctionTTS`. `await voice.load()` gets them ready before the first conversation.
- **The agent can end the conversation.** A brain that takes `turn` calls `turn.call.end()`. The
  goodbye is heard first, then `run()` or `talk()` finishes (and `ended` is sent). If the person talks
  over the goodbye, the conversation goes on.
- **`run(..., call=Call(info={"user_id": 42}))`** tells the brain who this is: it reads
  `turn.call.info`. Keep the `Call` to end the conversation from your own code, such as a button
  (`call.end()`, from any thread).
- **`{{name}}` in the greeting or `instructions`** is filled in from the same `info`:
  `Voice(greeting="Hi {{name}}!", variables={"name": "there"}, ...)` says "Hi Asha!" with
  `Call(info={"name": "Asha"})`, and "Hi there!" without. `{{date}}` and `{{time}}` are always there, on
  this machine's clock unless you set `timezone="Asia/Kolkata"`.
- **`await voice.talk_async()`** is `talk()` for async code and notebooks.

**Echo.** In an app that plays through speakers, the agent's voice comes back into the microphone.
If your audio system cancels echo already (browsers and phones do), there's nothing to do. Otherwise
`fusion_runtime_core.audio.duplex_audio.DuplexAudio` is the microphone and speakers as one
echo-cancelled stream, and `audio.echo_canceller` is the canceller alone, for audio you handle yourself.

## What's in it

| Piece | Module |
|---|---|
| An agent you can talk to: the simple way in | `fusion_runtime_core.Voice` |
| Voice detection: Silero VAD on onnxruntime. The model ships in the package, so nothing is downloaded. One loaded model serves any number of audio streams. | `fusion_runtime_core.vad.silero_onnx` |
| Turn taking: a real end of turn vs. a pause to think | `fusion_runtime_core.turns`, `fusion_runtime_core.vad.turn` |
| Interruptions (barge-in) | `fusion_runtime_core.engine.barge_in` |
| This machine's microphone and speakers as one stream, echo cancelled (`[audio]`) | `fusion_runtime_core.audio.duplex_audio` |
| Echo cancellation and resampling, numpy only, for audio you handle yourself: each block of microphone audio goes in with the speaker audio played alongside it | `fusion_runtime_core.audio.echo_canceller` |
| Speaking early: splitting a streamed reply into speakable pieces | `fusion_runtime_core.engine.text`, `.engine.streaming` |
| Dead-audio and format checks | `fusion_runtime_core.engine.audio_watch`, `.engine.audio_format` |
| The conversation loop itself, given its speech models and a brain | `fusion_runtime_core.VoiceEngine` |
| Bring your own brain: any agent function, or a LangGraph graph, as the LLM | `fusion_runtime_core.BrainLLM`, `.LangGraphBrain` |
| Speech models: list, download with progress, cancel, delete, open (`[speech]`) | `fusion_runtime_core.Models` |
| Speech services: Deepgram, ElevenLabs, Sarvam (`[speech]`) | `fusion_runtime_core.hosted_stt`, `.hosted_tts` |
| Plug-in contracts for speech-to-text, text-to-speech, LLM and turn detector | `fusion_runtime_core.contract` |
| Telemetry: structured events and per-turn timelines | `fusion_runtime_core.telemetry` |

## Full control: `VoiceEngine`

`Voice` is a thin layer over `VoiceEngine`, which you can also drive yourself. Everything below
about brains, numbers, failed turns and speech is true of both:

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
        speaker.flush()               # the user talked over it: stop playing, now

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
`BrainLLM(LangGraphBrain(graph, nodes=["agent"]))` speaks only the nodes named. A graph that stops to
ask, with `interrupt("Cancel order 104, are you sure?")`, has its question spoken, and `interrupt()`
returns what the user answers, as text. The greeting and `instructions` reach the graph as a system
message at the start of the conversation.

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

**Slow speech models.** Someone still talking is transcribed every second, or less often when the
model needs longer, so it doesn't fall behind; what's left is always transcribed when they pause.
`transcribe_pace=SteadyPace(every_s=0.5)`, on `Voice` or `VoiceEngine`, changes that. For a pace of
your own, subclass `TranscribePace` (see `fusion_runtime_core.contract.stt`).

**Playback.** A reply usually takes longer to say than to make, so it is still playing after the
engine has handed over all its audio. For talking over that part to stop it, the engine has to
know it's still playing: report it with `barge_in.set_playing(True / False)`. On an
`{"type": "interrupted"}` event, drop the audio you haven't played yet.

**When a turn fails.** If your brain (or the model) raises, the user's words can't be transcribed (a
failed request is tried again first), or the reply can't be made into speech, that turn is reported as an
`{"type": "error", "conversation_continues": true, ...}` event, the rest of its reply isn't said, and the
engine keeps listening: the user can just ask again. After `TurnSettings.max_failed_turns` (3)
failures in a row, run_pipeline raises the last one.

The user hears nothing of that unless you give `Voice` (or `run_pipeline`) something to say:
`if_reply_fails="Sorry, I didn't catch that. Could you say it again?"`. `Voice` makes it when it loads, so
it can be said with the speech service down; with a `VoiceEngine`, call `await engine.prerender(text)`. It
comes as a `{"type": "response", "apology": true}` event. Before too many failures end the conversation,
`if_replies_keep_failing` is said (there's a default, in English). If the agent had already ended the
conversation, it ends instead.

**Logs** go to stderr, one line per event, without what was said. `FUSION_LOG_FORMAT=off` turns them off
(`json` is for a log collector), `FUSION_LOG_LEVEL=warning` keeps only problems, and
`FUSION_LOG_CONTENT=1` adds the words. Set them before the first conversation.

**Your agent's own state.** A brain can take a second argument, `turn`:

```python
async def brain(messages, turn):
    turn.session_id   # which conversation: each run_pipeline call is its own
    turn.turn_id      # this turn, unique within it
    turn.replaces     # set when the user paused, your agent was asked, then they carried on:
                      # that turn is withdrawn and messages[-1] holds both parts. Undo or ignore
                      # what you did for it, or your agent acts twice.
    turn.call         # the conversation: turn.call.info, and turn.call.end() to finish it
```

Code deeper in the agent, such as a LangGraph tool, gets the same call from `current_call()`:

```python
from fusion_runtime_core import current_call

@langchain_tool
def finish() -> str:
    """End the conversation, once the person has nothing else."""
    current_call().end()
    return "Done: the conversation ends after your goodbye."
```

A plain `def` brain (or one that returns a plain iterator) runs on worker threads, so a blocking
call in it doesn't stall the engine: other conversations, and listening in this one, carry on.
But a thread can't be stopped from outside: when the user cuts in, the call (or the piece being
made) runs to its end before the brain is closed. For a brain that stops mid-wait, use `async def`.

## Your own speech, and models

Any function becomes speech-to-text or text-to-speech: Apple speech, a cloud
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
once or yield it in pieces of any size; either way it's sent on 100 ms at a time, so talking over the agent
stops it quickly. A function that raises fails only that request, and the conversation goes on.
`transcribe` may take `language=`, and `synthesize` may take `voice=` and `speed=`.

**Speech services.** Deepgram, ElevenLabs and Sarvam are built in (`[speech]`), with the key in the
environment. Audio and text then go to that service:

```python
voice = Voice(brain=brain, stt="deepgram:nova-3", language="en",
              tts=hosted_tts("elevenlabs:eleven_flash_v2_5", voice="<voice id>"))
```

`hosted_stt()` and `hosted_tts()` take a service's settings. A runtime of your own can listen live
too: implement `open_stream` (`fusion_runtime_core.contract.STTStream`) and set `streaming_input=True`.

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

The `[speech]` extra installs `phonemizer` and `espeak-ng`, which Kokoro needs and which are GPL-3.0.
Running them is fine for any business; an app you hand to people with them inside comes under the
GPL's terms. The core on its own, with your own text-to-speech, has neither.
