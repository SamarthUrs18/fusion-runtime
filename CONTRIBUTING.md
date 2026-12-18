# Contributing

Thanks for looking. This file is for people changing the code. If you want to *use*
fusion-runtime, the [README](README.md) and [fusion-runtime.dev/docs](https://fusion-runtime.dev/docs)
are the right places.

## Before you start

**The licence is [Apache-2.0](LICENSE).** It was chosen so that anyone can embed this in a
commercial product and rebrand it, which is what most of the people who'll rely on it need to do.

**Your first pull request will ask you to sign a [CLA](CLA.md).** A bot posts the link; you reply
with one line and it's done, once, for every contribution you ever make. It asks for a licence,
not ownership — you keep the copyright in everything you write. It exists because a licence
change can't be applied retroactively to code that arrived without one, and a project that may
one day offer different terms has to ask on day one or never.

**Don't paste code from other voice frameworks.** LiveKit, Pipecat and the rest are fine to read
and learn from; their code, their packages and their model weights carry licences this project
hasn't accepted. A contribution that copies from them can't be merged, and it's much cheaper to
catch that before you write it than in review.

## Setup

```bash
uv sync --extra dev --extra talk     # or: pip install -e ./core -e ".[dev,talk]"
frun models pull                     # ~0.9 GB, needed for the integration tests
pytest
```

`uv.lock` is committed on purpose: everyone tests against the same versions. (When two
libraries that had to match exactly drifted apart, voice activity detection broke *silently* and
stayed broken for days before anyone noticed.) If you change a dependency, commit the regenerated
lock file with it.

## Tests

```bash
pytest                       # everything
pytest -m "not integration"  # what CI runs — no model weights needed
pytest -m integration        # the real models, end to end
```

CI runs the non-integration suite on Python 3.11, 3.12 and 3.13. Integration tests skip
themselves when the models aren't downloaded, which is why CI stays fast and why a green CI run
doesn't prove a model change works — run them locally for anything touching a runtime.

```bash
ruff check .          # CI runs this; it passes on main
ruff check . --fix    # for the mechanical ones
```

`mypy` is configured but **not** enforced: it reports 82 errors today, nearly all of them
`Optional` narrowing. Gating on it means fixing those first, so it stays a local tool until
someone does that pass. `B904` (`raise ... from e`) is off the ruff gate for the same reason —
22 sites, each a real if small improvement, better as one deliberate change than 22 rushed ones.

## How the code is laid out

Two packages, one repo, always released together at the same version:

```
core/fusion_runtime_core/     fusion-runtime-core: the voice engine; numpy + onnxruntime, the rest is optional extras
├── contract/     the interface every model runtime implements
├── engine/       the conversation loop (VoiceEngine), scheduler, barge-in, streaming, text
├── vad/          Silero on onnxruntime (the model ships here), per-turn speech state
├── turns/        turn detectors
├── audio/        echo cancellation and resampling; the mic and speakers as one stream ([audio])
├── runtimes/     one adapter per engine, not per model ([speech]; llama.cpp's is in fusion_runtime)
├── catalog/      model catalog, install checks, downloads
├── telemetry/    events, per-turn timelines, sinks
├── voice.py      Voice: an agent you can talk to, on top of the engine
├── models.py     Models: list, download and open speech models
├── speech.py     FunctionSTT, FunctionTTS: any function as speech
├── brain.py      BrainLLM: any agent function as the LLM
├── config.py     plain settings, the same names and defaults as fusion_runtime/config.py
├── tools.py      @tool functions
└── testing/      fake runtimes

fusion_runtime/               fusion-runtime: models, server, calls, CLI, on top of the core
├── cli/          frun commands, one file per command
├── runtimes/     the in-process language model (llama.cpp)
├── engine/       PipelineOrchestrator: the core's engine, loading models from a config
├── security/     keys, session tokens, limits, origins
├── web/          the console and the browser client
├── telemetry/    Prometheus metrics on the core's hub
├── phone/        phone calls: Twilio, Exotel, Plivo
```

Code that moved into the core keeps its old `fusion_runtime.*` import path: that path *is* the
core module (`fusion_runtime/_core.py`), so nothing that imports or monkeypatches it breaks.

**The core stays small.** Nothing in `core/` may import torch, scipy, pydantic, a web framework or
anything from `fusion_runtime`; `core/tests/test_imports.py` fails if it does, and CI runs the core's
tests with only the core installed.

## Rules a review will hold you to

These aren't style preferences. Each one is here because breaking it cost real debugging time.

**Adapters go per runtime, not per model.** `llama_cpp` runs any GGUF because the architecture and
chat template are read out of the file. `ctranslate2` runs any Whisper because the language list
comes from the vocabulary. If your change needs a branch on a model's *name*, the design is wrong —
put the knowledge in the file format, the catalog, or a family spec.

**Nothing blocking runs on the event loop.** A llama.cpp decode step and a faster-whisper
`transcribe()` are blocking C calls. Run them in an executor. Iterating faster-whisper's lazy
segment generator on the loop froze every connection for ~200 ms per window before it was moved
into the worker thread.

**New runtimes must pass the conformance kit.** `fusion_runtime.testing.conformance` checks
cancellation, sample rates, capability reporting and error types:

```python
from fusion_runtime.testing.conformance import assert_conforms, check_runtime
assert_conforms(await check_runtime(MyRuntime(spec)))
```

Runtimes register through entry points, so a new engine can live in its own package:

```toml
[project.entry-points."fusion_runtime.runtimes"]
"tts.my_engine" = "my_package.tts:MyEngineRuntime"
```

**Secrets are named, never stored.** Config and agent files hold the *name* of an environment
variable (`api_key_env="GROQ_API_KEY"`), never a key. That's what makes `agent.py` safe to commit.

**Telemetry never leaks.** Transcript and reply content is off by default, secrets are redacted
always, and stack traces are never sent to a client. If you add an event, it carries what happened
and not what was said.

**Errors say what to do.** `frun models pull qwen2.5-7b-q4` beats "model not found". The failure
a user actually hits is part of the feature.

## Pull requests

Keep a pull request to one change. Say what broke or what was missing, not only what you did —
the reason a change exists is the part that's hard to recover later. If the change fixes something
that was silently wrong, say how you noticed, because the next person will hit it too.

Tests for behaviour you changed, and run the integration suite locally if you touched a runtime,
the engine, or the audio path.

## Releasing

Two packages leave this repo, always at one version: `fusion-runtime-core` (from `core/`) and
`fusion-runtime`. The full package pins the core exactly, so:

1. Bump `version` in both `pyproject.toml` and `core/pyproject.toml`, and the
   `fusion-runtime-core[speech]==` pin. `tests/test_versions.py` fails until all three agree.
2. `make release-build` builds both into `dist/` and checks them.
3. `make release-upload` uploads the **core first**, then `fusion-runtime`. In the other order,
   `pip install fusion-runtime` fails for anyone who installs in between.
4. Tag `vX.Y.Z` and push the tag. The Docker image builds from the checkout, core included, so it
   doesn't wait for PyPI.

## Security

Don't open a public issue for a security problem. Email **security@fusion-runtime.dev**
instead, and give it a few days before disclosing.

Things worth reporting: anything that gets past authentication, reaches audio or transcripts
across sessions, or turns a model reference into code execution.
