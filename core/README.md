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
| Plug-in contracts for speech-to-text, text-to-speech, LLM and turn detector | `fusion_runtime_core.contract` |
| Telemetry: structured events and per-turn timelines | `fusion_runtime_core.telemetry` |

## Voice detection in five lines

```python
import numpy as np
from fusion_runtime_core.vad.silero_onnx import SileroOnnx

model = SileroOnnx()              # load once, share across streams
stream = model.stream()           # one per audio stream
p = stream(frame, 16000)          # frame: 512 float32 samples in -1..1 at 16 kHz -> speech probability
```

Each call takes well under a millisecond on a laptop CPU.

## Status

This package is new in 0.1.6. Still to come in this release: running a whole conversation in your
own process (microphone audio in, events and speech out, with no server), and plugging your own
agent in as the brain. Until then the conversation loop itself lives in `fusion-runtime`.

## Licence

Apache-2.0. The bundled Silero VAD model is MIT (Silero Team); see `NOTICE`.
