"""An agent in one Python file: what it says, which models it uses, how it takes turns.

    # agent.py
    from fusion_runtime import Agent, LLM, TTS, Turns

    agent = Agent(
        prompt="You take orders for ShopKart. Keep answers to one short sentence.",
        llm=LLM("qwen2.5-0.5b-q4", max_tokens=200),
        tts=TTS("kokoro-v1.0", voice="af_heart"),
        turns=Turns(wait_ms=500),
    )

    frun up agent.py

Tools are plain functions the model can call mid-call (see fusion_runtime.tools):

    @tool(description="Look up where an order is")
    async def order_status(order_id: str) -> str:
        ...

    agent = Agent(prompt="...", llm=LLM("http://localhost:8000/v1", model_name="..."), tools=[order_status])

An agent you already have (a LangGraph graph, or a function that streams a reply) can be the
brain instead of a prompt and a model. It keeps its own instructions, tools and memory; fusion
does the voice:

    from my_agent import graph

    agent = Agent(brain=graph, stt="whisper-tiny.en", tts=TTS("kokoro-v1.0", voice="af_heart"))

The agent is the product, so it lives in code: versioned, reviewed, and it
holds the tools. Secrets never belong here — those come from
environment variables (`api_key_env`, `HF_TOKEN`).

A stage takes a model name, with settings when it needs them:

    stt="whisper-tiny.en"                       just the model
    llm=LLM("qwen2.5-0.5b-q4", max_tokens=200)  model plus settings

A model is named the way the resolver understands, optionally with the runtime
in front:

    "qwen2.5-0.5b-q4"                          a catalog model (`frun models list`)
    "./models/my-finetune.gguf"                a file
    "hf:Systran/faster-whisper-small"          a Hugging Face model
    "vllm:hf:mistralai/Mistral-7B-Instruct"    that model, served by vLLM
    "http://localhost:8000/v1"                 an OpenAI-compatible endpoint
    "deepgram:nova-3", "elevenlabs:...", "sarvam:..."   a speech service, with its key in the environment

Settings the runtime's config already knows (`max_tokens`, `voice`, `n_ctx`,
...) are applied to it; anything else is handed to that runtime untouched, so a
new engine flag needs no change here.
"""
import contextlib
import importlib
import importlib.util
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Union

from fusion_runtime_core.call import failure_words
from fusion_runtime_core.contract import InvalidRequest
from fusion_runtime_core.contract.turn import check_wait_rules
from fusion_runtime_core.runtimes.hosted import SERVICES, own_names
from fusion_runtime_core.variables import CLOCK, VariableError, Variables

DEFAULT_PROMPT = "You are a helpful voice assistant. Answer briefly."

# Runtimes that can appear in front of a model reference ("vllm:hf:org/repo").
# "module:Class" works too, for plugins.
KNOWN_RUNTIMES = ("llama_cpp", "ctranslate2", "onnx", "openai_http", "vllm", "sglang", "llama_server", *SERVICES)


MAX_GREETING_CHARS = 400
GREETING_ENV = "FUSION_GREETING"  # overrides the agent's greeting, so a deployment can change it without a new file


def greeting_for(agent: Optional["Agent"], environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """What the agent says when a caller connects: $FUSION_GREETING, else the agent's, else nothing.

    As written: `words_of(agent).fill(...)` puts a call's variables in it.
    """
    env = os.environ if environ is None else environ
    from_env = (env.get(GREETING_ENV) or "").strip()
    if from_env:
        try:
            words_of(agent).check(from_env[:MAX_GREETING_CHARS], GREETING_ENV)
        except VariableError as e:
            raise AgentError(str(e)) from None
        return from_env[:MAX_GREETING_CHARS]
    return agent.greeting if agent is not None else None


def words_of(agent: Optional["Agent"]) -> Variables:
    """Fills {{variables}} in this agent's texts."""
    return agent.words if agent is not None else Variables()


class AgentError(ValueError):
    """The agent file can't be used as written."""


@dataclass(frozen=True)
class Stage:
    """One stage's model and its settings. Use STT, LLM or TTS, not this."""

    ref: str
    runtime: Optional[str] = None
    options: Dict[str, Any] = field(default_factory=dict)
    stage: str = ""

    def __init__(self, ref: str, runtime: Optional[str] = None, **options: Any) -> None:
        name = type(self).__name__
        if not isinstance(ref, str) or not ref.strip():
            raise AgentError(f"{name} needs a model, for example {name}('kokoro-v1.0')")
        object.__setattr__(self, "ref", ref.strip())
        object.__setattr__(self, "runtime", runtime.strip() if isinstance(runtime, str) else None)
        object.__setattr__(self, "options", dict(options))
        object.__setattr__(self, "stage", getattr(type(self), "STAGE", ""))

    @classmethod
    def of(cls, value: Union[str, "Stage", None], stage: str) -> Optional["Stage"]:
        """Accept a plain model name, or the stage class for this stage."""
        if value is None:
            return None
        if isinstance(value, str):
            return _STAGE_CLASSES[stage](value)
        if isinstance(value, Stage):
            if value.stage and value.stage != stage:
                raise AgentError(f"{type(value).__name__}(...) was given as the {stage} model; "
                                 f"use {_STAGE_CLASSES[stage].__name__}(...) instead")
            return value
        raise AgentError(f"{stage} takes a model name or {_STAGE_CLASSES[stage].__name__}(...), "
                         f"got {type(value).__name__}")

    def split(self) -> tuple:
        """(runtime, model reference).

            "vllm:hf:org/repo"        → ("vllm", "hf:org/repo")         a runtime in front
            "my_pkg.turns:Detector"   → ("my_pkg.turns:Detector", "")   a plugin runtime
            "hf:org/repo", a URL, an id, a path → (None, as written)    the format decides
        """
        if self.runtime:
            return self.runtime, self.ref
        prefix, _, rest = self.ref.partition(":")
        if (rest or prefix in SERVICES) and prefix in KNOWN_RUNTIMES:
            return prefix, rest
        if rest and "." in prefix and "/" not in rest and ":" not in rest:
            return self.ref, ""  # "module:Class": the whole thing names the runtime
        return None, self.ref


class STT(Stage):
    """The speech recognition model: STT("whisper-tiny.en", beam_size=5)."""

    STAGE = "stt"


class LLM(Stage):
    """The language model: LLM("qwen2.5-0.5b-q4", max_tokens=200)."""

    STAGE = "llm"


class TTS(Stage):
    """The voice: TTS("kokoro-v1.0", voice="af_heart", speed=1.1)."""

    STAGE = "tts"


_STAGE_CLASSES = {"stt": STT, "llm": LLM, "tts": TTS}


@dataclass(frozen=True)
class Turns:
    """Turn taking: when the agent answers, and when it stops for the caller.

        Turns(wait_ms=500, interrupt_after_ms=300)
        Turns("my_package.turns:MyDetector", wait_ms=400)   # with a turn detector model
        Turns(wait_rules=[NumbersReadOut(acknowledge="Mm-hm.")])  # "mm-hm" after each piece of a number

    A detector predicts whether the caller is done, which shortens or lengthens
    the wait (see fusion_runtime.contract.turn). Without one, the agent answers
    after `wait_ms` of silence, or a wait rule's wait after some words: by default
    a longer one after a number, which people read out in pieces. `wait_rules`
    replaces the defaults ([] for none); see fusion_runtime_core.contract.turn.WaitRule.

    `transcribe_pace` is how often the caller is transcribed while still talking: every second by
    default, less often when the speech model is slow. SteadyPace(every_s=0.5) changes that, and
    you can write your own; see fusion_runtime_core.contract.stt.TranscribePace.
    """

    detector: Optional[Stage] = None
    wait_ms: Optional[int] = None  # silence before the agent answers
    interrupt_after_ms: Optional[int] = None  # speech over the agent before it stops
    resume_window_ms: Optional[int] = None  # carrying on within this long of the turn's end continues that turn
    wait_rules: Optional[tuple] = None  # longer waits (and acknowledgements) after some words; None: the defaults
    transcribe_pace: Optional[Any] = None  # how often a caller still talking is transcribed; None: the default
    options: Dict[str, Any] = field(default_factory=dict)

    def __init__(self, detector: Union[str, Stage, None] = None, *, wait_ms: Optional[int] = None,
                 interrupt_after_ms: Optional[int] = None, resume_window_ms: Optional[int] = None,
                 wait_rules: Optional[Sequence[Any]] = None, transcribe_pace: Optional[Any] = None,
                 **options: Any) -> None:
        if isinstance(detector, str):
            detector = Stage(detector)
        elif detector is not None and not isinstance(detector, Stage):
            raise AgentError(f"Turns takes a detector name or Stage(...), got {type(detector).__name__}")
        object.__setattr__(self, "detector", detector)
        for name, value in (("wait_ms", wait_ms), ("interrupt_after_ms", interrupt_after_ms),
                            ("resume_window_ms", resume_window_ms)):
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
                raise AgentError(f"Turns({name}=...) must be a whole number of milliseconds, got {value!r}")
            object.__setattr__(self, name, value)
        if wait_rules is not None:
            try:
                wait_rules = tuple(check_wait_rules(wait_rules))
            except TypeError as e:
                raise AgentError(f"Turns(wait_rules=...): {e}") from None
        object.__setattr__(self, "wait_rules", wait_rules)
        if transcribe_pace is not None and (isinstance(transcribe_pace, type)
                                            or not callable(getattr(transcribe_pace, "next_after", None))):
            raise AgentError(
                f"Turns(transcribe_pace=...) takes a pace with a next_after(took_s, turn_s) method, such as "
                f"SteadyPace(), got {transcribe_pace!r}")
        object.__setattr__(self, "transcribe_pace", transcribe_pace)
        object.__setattr__(self, "options", dict(options))


@dataclass(frozen=True)
class VAD:
    """Which audio counts as speech: VAD(threshold=0.6).

    Feeds both turn taking and interruption. Silero is the only detector today,
    so a model reference isn't accepted yet.
    """

    threshold: Optional[float] = None  # higher ignores more background noise
    min_speech_ms: Optional[int] = None
    min_silence_ms: Optional[int] = None
    pre_roll_ms: Optional[int] = None  # audio kept from just before speech starts, so first sounds aren't lost

    def __init__(self, model: Optional[str] = None, *, threshold: Optional[float] = None,
                 min_speech_ms: Optional[int] = None, min_silence_ms: Optional[int] = None,
                 pre_roll_ms: Optional[int] = None) -> None:
        if model is not None:
            raise AgentError(
                "VAD models can't be swapped yet (Silero is built in); VAD(threshold=..., "
                "min_speech_ms=..., min_silence_ms=..., pre_roll_ms=...) sets its behaviour"
            )
        if threshold is not None and not 0.0 <= float(threshold) <= 1.0:
            raise AgentError(f"VAD(threshold=...) is between 0 and 1, got {threshold!r}")
        object.__setattr__(self, "threshold", threshold)
        for name, value in (("min_speech_ms", min_speech_ms), ("min_silence_ms", min_silence_ms),
                            ("pre_roll_ms", pre_roll_ms)):
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
                raise AgentError(f"VAD({name}=...) must be a whole number of milliseconds, got {value!r}")
            object.__setattr__(self, name, value)


@dataclass
class Agent:
    """Everything that makes one voice agent."""

    prompt: str = DEFAULT_PROMPT
    name: Optional[str] = None
    stt: Union[str, Stage, None] = None
    llm: Union[str, Stage, None] = None
    tts: Union[str, Stage, None] = None
    language: Optional[str] = None  # what callers speak; None keeps the profile's setting
    turns: Optional[Turns] = None
    vad: Optional[VAD] = None
    tools: Sequence[Any] = ()  # functions the model can call; plain functions become tools
    greeting: Optional[str] = None  # said when a caller connects, before they speak; None = wait for them
    greeting_interruptible: bool = True  # False: always heard in full ("this call may be recorded")
    # Said when a reply can't be made (the model is down, a limit was hit), such as "Sorry, I didn't catch
    # that. Could you say it again?". None: the caller hears nothing. Made when the server starts.
    if_reply_fails: Optional[str] = None
    if_replies_keep_failing: Optional[str] = None  # said before several failures end the call; None: in English
    profile: str = "development"  # the defaults everything above is applied to: development (laptops), production (GPU)
    # An agent you already have, answering in place of prompt + llm: a compiled LangGraph graph,
    # LangGraphBrain(graph, ...), or a function (see fusion_runtime_core.brain). It brings its own
    # instructions, tools and memory.
    brain: Any = None
    source: Optional[Path] = None  # the file it was loaded from, when it came from one
    # {{name}} in the prompt or greeting: what it says for a call that has no name of its own, such as
    # {"name": "there"}. A call's own come with it (POST /v1/sessions {"variables": {...}}) and are in
    # call.info. {{date}} and {{time}} are when the call started, in `timezone` ("Asia/Kolkata").
    variables: Optional[Mapping[str, Any]] = None
    timezone: Optional[str] = None
    # Phone companies of your own, besides Twilio, Exotel and Plivo: phone=[Vobiz()], where Vobiz is a
    # PhoneProvider in a file next to this one (fusion_runtime.phone.provider).
    phone: Sequence[Any] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise AgentError("prompt must not be empty: it's what the agent is told to do")
        if self.greeting is not None:
            if not isinstance(self.greeting, str) or not self.greeting.strip():
                raise AgentError("greeting must be the words to say, or None for the agent to wait for the caller")
            if len(self.greeting) > MAX_GREETING_CHARS:
                raise AgentError(f"greeting is {len(self.greeting)} characters; keep it under {MAX_GREETING_CHARS}, "
                                 "a sentence or two: callers wait through all of it before they can talk")
            self.greeting = self.greeting.strip()
        try:
            self.if_reply_fails, self.if_replies_keep_failing = failure_words(self.if_reply_fails, self.if_replies_keep_failing)
        except ValueError as e:
            raise AgentError(str(e)) from None
        for name in ("if_reply_fails", "if_replies_keep_failing"):
            words = getattr(self, name) or ""
            if len(words) > MAX_GREETING_CHARS:
                raise AgentError(f"{name} is {len(words)} characters; keep it under {MAX_GREETING_CHARS}, a sentence or two")
        try:
            self.words = Variables(self.variables, self.timezone)
            self.words.check(self.prompt, "prompt")
            self.words.check(self.greeting or "", "greeting")
        except VariableError as e:
            raise AgentError(str(e)) from None
        for stage in ("stt", "llm", "tts"):
            setattr(self, stage, Stage.of(getattr(self, stage), stage))
        if self.brain is not None:
            self._check_brain()
        if self.turns is not None and not isinstance(self.turns, Turns):
            raise AgentError(f"turns takes Turns(...), got {type(self.turns).__name__}")
        if self.vad is not None and not isinstance(self.vad, VAD):
            raise AgentError(f"vad takes VAD(...), got {type(self.vad).__name__}")
        from fusion_runtime.tools import ToolError, as_tools

        try:
            self.tools = as_tools(self.tools)
        except ToolError as e:
            raise AgentError(str(e)) from None
        from fusion_runtime.phone.provider import check_providers

        try:
            self.phone = check_providers(self.phone)
        except ValueError as e:
            raise AgentError(str(e)) from None

    def _check_brain(self) -> None:
        from fusion_runtime_core.langgraph_brain import LangGraphBrain, is_langgraph

        if self.llm is not None:
            raise AgentError("brain= answers in place of llm=: remove llm=... (the brain picks its own model)")
        if self.tools:
            raise AgentError("the brain brings its own tools: give them to your agent, not to Agent(tools=...)")
        is_graph = is_langgraph(self.brain) or isinstance(self.brain, LangGraphBrain)
        if is_graph and self.prompt != DEFAULT_PROMPT:
            raise AgentError("a LangGraph brain keeps its own instructions: put the prompt in your graph "
                             "and remove prompt=... here")
        if not is_graph and not callable(self.brain):
            raise AgentError(f"brain takes a compiled LangGraph graph or a function that returns the reply, "
                             f"not {type(self.brain).__name__}")

    @property
    def instructions(self) -> str:
        """The system prompt the conversation starts with: the prompt, or for a brain, the prompt
        only if one was given (a brain has its own)."""
        if self.brain is not None and self.prompt == DEFAULT_PROMPT:
            return ""
        return self.prompt

    def clock_note(self) -> Optional[str]:
        """What to say at start-up when the agent tells the time but not whose: a rented server is
        usually on UTC, so callers in India would be told a time 5½ hours early."""
        used = Variables.used_in(f"{self.prompt} {self.greeting or ''}")
        if self.timezone is not None or not any(name in CLOCK for name in used):
            return None
        return (f"{{{{date}}}} and {{{{time}}}} are this machine's: {self.words.fill('{{time}}, {{date}}')} now. "
                "Set Agent(timezone=\"Asia/Kolkata\"), or your callers' own")

    def brain_name(self) -> Optional[str]:
        if self.brain is None:
            return None
        graph = getattr(self.brain, "graph", self.brain)
        name = getattr(graph, "name", None)
        if isinstance(name, str) and name and name != "LangGraph":
            return name
        return getattr(self.brain, "__qualname__", None) or type(self.brain).__name__

    def wait_rules(self) -> Optional[list]:
        """The turn's wait rules, or None for the defaults (a longer wait after a number)."""
        rules = self.turns.wait_rules if self.turns is not None else None
        return list(rules) if rules is not None else None

    def transcribe_pace(self) -> Optional[Any]:
        """How often a caller still talking is transcribed, or None for the default."""
        return self.turns.transcribe_pace if self.turns is not None else None

    def brain_runtime(self):
        """The brain as the engine's LLM, or None when this agent has a prompt and model instead."""
        if self.brain is None:
            return None
        from fusion_runtime_core.brain import BrainLLM

        return BrainLLM(self.brain, name=self.brain_name())

    def config(self, environ: Optional[Mapping[str, str]] = None):
        """This agent as a PipelineConfig: profile defaults, the agent on top, then the environment."""
        from fusion_runtime.config import (
            LLM_MODEL_ENV,
            LLM_URL_ENV,
            PROFILES,
            profile_choices,
            with_env_overrides,
        )

        if self.profile not in PROFILES:
            raise AgentError(f"unknown profile {self.profile!r}; choose one of: {profile_choices()}")
        config = PROFILES[self.profile]
        parts: Dict[str, Any] = {}

        for stage in ("stt", "llm", "tts"):
            model = getattr(self, stage)
            stage_config = getattr(config, stage)
            updates: Dict[str, Any] = {}
            if model is not None:
                runtime, ref = model.split()
                given = model.options
                if runtime in SERVICES:
                    try:
                        given = own_names(runtime, given)
                    except InvalidRequest as e:
                        raise AgentError(str(e)) from None
                    if stage == "tts":
                        given = {"voice": "", **given}  # not the profile's: that's a Kokoro voice
                fields, options = _split_settings(given, stage_config)
                updates.update(model=ref, runtime=runtime, options=options, **fields)
            if self.language is not None and stage in ("stt", "tts"):
                updates["language"] = self.language
            if updates:
                parts[stage] = stage_config.model_copy(update=updates)

        if self.turns is not None:
            turn_config = config.turn_detection
            updates = {}
            for setting, field_name in (("wait_ms", "min_silence_ms"),
                                        ("interrupt_after_ms", "barge_in_min_speech_ms"),
                                        ("resume_window_ms", "resume_window_ms")):
                value = getattr(self.turns, setting)
                if value is not None:
                    updates[field_name] = value
            if self.turns.detector is not None:
                runtime, ref = self.turns.detector.split()
                updates.update(runtime=runtime or ref, model=ref if runtime else None)
            fields, options = _split_settings(self.turns.options, turn_config)
            updates.update(fields)
            if options:
                updates["options"] = options
            parts["turn_detection"] = turn_config.model_copy(update=updates)

        if self.vad is not None:
            updates = {k: v for k, v in {
                "threshold": self.vad.threshold,
                "min_speech_ms": self.vad.min_speech_ms,
                "min_silence_ms": self.vad.min_silence_ms,
                "pre_roll_ms": self.vad.pre_roll_ms,
            }.items() if v is not None}
            if updates:
                parts["vad"] = config.vad.model_copy(update=updates)

        if self.brain is not None:
            env = os.environ if environ is None else environ
            moved = [name for name in (LLM_URL_ENV, LLM_MODEL_ENV) if env.get(name)]
            if moved:
                raise AgentError(f"{' and '.join(moved)} would replace the LLM, but this agent's brain answers: "
                                 f"unset {' and '.join(moved)}")
            # Nothing to resolve, download or start for this stage: the engine is handed the brain
            parts["llm"] = config.llm.model_copy(update={"runtime": "brain", "model": self.brain_name()})

        # Environment last: a deployment can point the LLM elsewhere or change the
        # waits without editing the agent (see fusion_runtime.config.with_env_overrides).
        return with_env_overrides(config.model_copy(update=parts) if parts else config, environ)

    def describe(self) -> Dict[str, Any]:
        """A short summary for logs and `frun up` output. Never includes the prompt text."""
        def model_of(stage: str) -> Optional[str]:
            model = getattr(self, stage)
            return model.ref if model is not None else None

        detector = self.turns.detector if self.turns is not None else None
        return {k: v for k, v in {
            "agent": self.name or (self.source.stem if self.source else None),
            "source": str(self.source) if self.source else None,
            "prompt_chars": len(self.instructions) or None,
            "stt": model_of("stt"), "llm": model_of("llm"), "tts": model_of("tts"),
            "brain": self.brain_name(),
            "turn_detector": detector.ref if detector is not None else None,
            "wait_rules": [repr(rule) for rule in self.wait_rules()] if self.wait_rules() is not None else None,
            "transcribe_pace": repr(self.transcribe_pace()) if self.transcribe_pace() is not None else None,
            "language": self.language,
            "tools": [t.name for t in self.tools] or None,
            "greeting_chars": len(self.greeting) if self.greeting else None,
            "if_reply_fails": "said" if self.if_reply_fails else None,
            "variables": sorted(self.words.defaults) or None,
            "phone": [provider.name for provider in self.phone] or None,
            "profile": self.profile,
        }.items() if v is not None}


def _split_settings(options: Mapping[str, Any], stage_config) -> tuple:
    """Settings the config declares become config fields; the rest go to the runtime."""
    known = set(type(stage_config).model_fields) - {"model", "runtime", "family", "options", "provider"}
    fields = {k: v for k, v in options.items() if k in known}
    return fields, {k: v for k, v in options.items() if k not in known}


def _import_neighbours(module) -> None:
    """Import runtimes of the agent's own, TTS(..., runtime="my_voice:MyTTS"), while its folder can be
    imported from: they're loaded by name later, when it can't. One that fails is reported then."""
    for agent in [value for value in vars(module).values() if isinstance(value, Agent)]:
        stages = [agent.stt, agent.llm, agent.tts, agent.turns.detector if agent.turns is not None else None]
        for stage in stages:
            name, colon, _ = ((stage.runtime or stage.ref) if stage is not None else "").partition(":")
            if colon and name.isidentifier() and name not in KNOWN_RUNTIMES and name != "hf":
                with contextlib.suppress(ImportError):
                    importlib.import_module(name)


def load_agent(path: Union[str, Path]) -> Agent:
    """Run an agent file and return the Agent it defines.

    The file is ordinary Python: it may import anything and define helpers. It
    needs one Agent, either assigned to `agent` or as the only one defined.
    """
    file_path = Path(path).expanduser().resolve()
    if file_path.is_dir():
        raise AgentError(f"{file_path} is a folder; point at one agent file (running a folder of agents comes later)")
    if not file_path.is_file():
        raise AgentError(f"no agent file at {file_path}")
    if file_path.suffix != ".py":
        raise AgentError(f"an agent file must be a .py file, got {file_path.name}")

    module_name = f"fusion_agent_{abs(hash(str(file_path)))}"
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise AgentError(f"can't load {file_path} as Python")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    # The file's own folder first, so `import my_tools` next to the agent works
    added_path = str(file_path.parent)
    inserted = added_path not in sys.path
    if inserted:
        sys.path.insert(0, added_path)
    try:
        spec.loader.exec_module(module)
        _import_neighbours(module)
    except AgentError:
        raise
    except Exception as e:
        raise AgentError(f"{file_path.name} failed while loading: {type(e).__name__}: {e}") from e
    finally:
        if inserted:
            sys.path.remove(added_path)
        sys.modules.pop(module_name, None)

    agent = getattr(module, "agent", None)
    if not isinstance(agent, Agent):
        found = [value for value in vars(module).values() if isinstance(value, Agent)]
        if len(found) == 1:
            agent = found[0]
        elif not found:
            raise AgentError(
                f"{file_path.name} defines no Agent. Add one:\n"
                "    from fusion_runtime import Agent\n"
                '    agent = Agent(prompt="...")'
            )
        else:
            raise AgentError(f"{file_path.name} defines {len(found)} agents; name the one to run `agent`")
    agent.source = file_path
    return agent
