"""
fusion-runtime Configuration

Centralized config for all models. Default = self-hosted, low-latency.
Cloud providers require explicit opt-in.
"""
import os
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field, field_validator


def model_dir() -> Path:
    """Directory that model files live in and get downloaded to.

    FUSION_MODEL_DIR wins. Otherwise a `models/` folder beside the source
    tree is used if one exists (editable installs, existing dev setups),
    else the per-user cache. Never the current working directory, so the
    server finds its models no matter where it's started from.
    """
    env = os.getenv("FUSION_MODEL_DIR")
    if env:
        return Path(env).expanduser()
    source_models = Path(__file__).resolve().parent.parent / "models"
    if source_models.is_dir():
        return source_models
    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
    return cache / "fusion-runtime" / "models"


def model_dir_source() -> str:
    """Why model_dir() picked its directory, for showing to users."""
    if os.getenv("FUSION_MODEL_DIR"):
        return "FUSION_MODEL_DIR"
    if (Path(__file__).resolve().parent.parent / "models").is_dir():
        return "models/ folder next to the source code"
    return "user cache"


def resolve_model_path(path: str) -> Path:
    """Absolute paths are used as-is; anything else is relative to model_dir()."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else model_dir() / p


# Model paths are relative to model_dir() unless absolute (see resolve_model_path)
_LLM_MODEL_7B = "llm/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"  # split in 2; llama.cpp loads part 2 itself
_LLM_MODEL_SMALL = "llm/qwen2.5-0.5b-instruct-q4_k_m.gguf"  # ~470MB, for 8GB machines
_TTS_MODEL = "tts/onnx/model.onnx"


class Provider(str, Enum):
    # STT
    FASTER_WHISPER = "faster_whisper"

    # LLM
    LLAMA_CPP = "llama_cpp"
    OPENAI = "openai"  # any OpenAI-compatible endpoint (api_base)

    # TTS
    KOKORO = "kokoro"

    # VAD
    SILERO = "silero"

    # Turn Detection
    SILENCE = "silence"  # end the turn after a pause; plug in a model with TurnDetectionConfig.runtime


class _StageRuntime(BaseModel):
    """Naming a runtime directly, instead of through `provider`.

    runtime: a built-in name (llama_cpp, ctranslate2, onnx, openai_http), a
    plugin name or "module:Class". When set, `model` can be any model
    reference the resolver understands (catalog id, path, hf:owner/repo, URL).
    family: the model family, for formats that don't describe themselves (ONNX).
    options: extra settings passed to the runtime as they are.
    """
    runtime: Optional[str] = None
    family: Optional[str] = None
    options: Dict[str, Any] = Field(default_factory=dict)


class STTConfig(_StageRuntime):
    provider: Provider = Provider.FASTER_WHISPER
    model: str = "tiny.en"
    device: str = "auto"  # auto | cpu | cuda — auto falls back to cpu on Mac
    compute_type: str = "auto"  # auto | int8 | float16 — auto picks int8 on CPU
    language: Optional[str] = "en"  # what callers speak (BCP-47 code: "en", "hi", "es"); None = detect per turn
    beam_size: int = 1
    vad_filter: bool = True


class LLMConfig(_StageRuntime):
    provider: Provider = Provider.LLAMA_CPP
    model: str = _LLM_MODEL_7B
    n_ctx: int = 4096
    n_gpu_layers: int = -1  # -1 = all
    n_batch: int = 512
    n_threads: int = 8
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 512
    max_tool_rounds: int = 4  # tool calls the model may make before it has to answer, per turn
    # Streaming
    stream: bool = True
    # OpenAI-compatible endpoints (provider=openai, or a URL as the model)
    api_base: Optional[str] = None  # e.g. http://localhost:8000/v1; default https://api.openai.com/v1
    api_key_env: Optional[str] = None  # name of the environment variable holding the key; never the key itself
    api_key: Optional[str] = None  # rejected: keys don't belong in config

    @field_validator("api_key")
    @classmethod
    def _no_keys_in_config(cls, value):
        if value is not None:
            raise ValueError(
                "don't put API keys in config: export the key in an environment variable "
                "and set api_key_env to its name (for example api_key_env=\"OPENAI_API_KEY\")"
            )
        return value


class TTSConfig(_StageRuntime):
    provider: Provider = Provider.KOKORO
    model: str = _TTS_MODEL
    voice: str = "af_heart"
    language: Optional[str] = None  # None = the voice's own language (Kokoro: af_ = American English)
    sample_rate: int = 24000
    speed: float = 1.0
    # Streaming
    stream: bool = True
    chunk_size: int = 256


class VADConfig(BaseModel):
    provider: Provider = Provider.SILERO
    threshold: float = 0.5
    min_silence_ms: int = 100
    min_speech_ms: int = 250
    # Audio kept from just before speech starts. Silero is only sure a frame or two into a word,
    # and its soft first sounds ("w" of "wait") scored under the threshold and never reached
    # the recogniser: short words said while cutting in lost their start. 0 = off
    pre_roll_ms: int = 256


class TurnDetectionConfig(BaseModel):
    """When the user's turn is over, and the agent may speak.

    By default a turn ends after `min_silence_ms` of silence: set it to how
    long the agent should wait before answering. Longer is more patient with
    people who pause mid-sentence; shorter answers faster.

    A turn detector model can refine that wait (see fusion_runtime.contract.turn):
    it predicts how likely the user is done, and the wait becomes
    `min_confident_silence_ms` when that's likely (>= likely_threshold) and
    `max_silence_ms` when it's unlikely (< unlikely_threshold). Silence always
    has to confirm the end of a turn; a detector that's slow or fails just
    leaves the default wait in place.
    """
    provider: Provider = Provider.SILENCE
    runtime: Optional[str] = None  # a turn detector: plugin name ("my_detector"), or "module:Class"
    model: Optional[str] = None  # model reference passed to the detector (path, hf:owner/repo, URL), if it needs one
    options: Dict[str, Any] = Field(default_factory=dict)  # passed to the detector as they are

    min_silence_ms: int = 500  # the wait before the agent speaks
    # The wait instead when the words so far end in a number ("my order is 1-0"): people read numbers
    # out in pieces with a pause between, and answering the first piece looks up the wrong order.
    # Only longer than min_silence_ms counts; a turn detector's answer takes its place. 0 = off.
    number_wait_ms: int = 1000
    min_confident_silence_ms: int = 300  # when the detector says the user is likely done
    max_silence_ms: int = 1800  # when the detector says the user is likely mid-thought
    likely_threshold: float = 0.85
    unlikely_threshold: float = 0.15
    detector_timeout_ms: int = 250  # predictions slower than this don't hold the turn up
    detector_audio_s: float = 8.0  # most recent speech kept for detectors that use audio
    detector_history_messages: int = 6  # recent messages given to detectors that use history

    # Speaking again this soon after pausing (and cutting off the reply) continues that turn
    # instead of starting a new one: "hello ... my name is" reaches the LLM as one message.
    # Measured from when the wait before answering was over to when they started again. 0 turns this off.
    resume_window_ms: int = 1500

    # How long the caller must talk over the agent before it stops (interruption).
    # Shorter stops sooner; longer ignores coughs, "mm-hm" and leftover echo of
    # the agent's own voice. Measured as sustained speech by Silero VAD.
    barge_in_min_speech_ms: int = 300
    # A turn whose LLM fails (an error from the model, the server it's on, or the agent) is reported
    # to the client as an error event and the call goes on: the caller can ask again. This many
    # failures in a row end the call. 0 = never.
    max_failed_turns: int = 3
    # False: the agent always finishes what it's saying; talking over it is heard and answered after.
    # Turns(interruptible=False) in an agent file.
    interruptible: bool = True
    # Text-domain self-echo rejection: a candidate "user" turn is discarded
    # (never sent to the LLM) if a long enough run of its words appears
    # verbatim, in order, inside the text the bot itself most recently
    # spoke. This exists because the bot's own speaker bleed sometimes
    # slips past the client's mute/barge-in gating (a genuine barge-in
    # unmutes the mic before room reverb of the bot's *own* last sentence
    # has fully decayed) and gets transcribed as if it were new user
    # speech — see [[client-side-barge-in]]. Unlike acoustic echo
    # cancellation, this needs no audio reference signal at all: we
    # already know the bot's own words exactly, with zero noise, because
    # we generated them.
    #
    # `echo_min_match_words` is a floor so short, ordinary phrases (e.g.
    # a real "yes" or "computer" that happens to also appear in the bot's
    # last reply) can never match on their own — only a genuinely long
    # shared run trips this. `echo_containment_ratio` additionally
    # requires that run to cover most of what was said, not just a
    # fragment of a much longer, otherwise-unrelated utterance — so a
    # real follow-up question that merely reuses a couple of the bot's
    # words (ordinary topic continuity) is not discarded.
    echo_min_match_words: int = 4
    echo_containment_ratio: float = 0.5


class PipelineConfig(BaseModel):
    """Main pipeline configuration. Defaults to all self-hosted."""
    stt: STTConfig = Field(default_factory=STTConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    turn_detection: TurnDetectionConfig = Field(default_factory=TurnDetectionConfig)

    # Global settings
    target_latency_ms: int = 500
    allow_cloud_fallback: bool = False  # Must explicitly enable
    enable_batching: bool = True
    batch_timeout_ms: int = 50
    max_batch_size: int = 8

    # Audio
    sample_rate: int = 16000
    channels: int = 1
    chunk_ms: int = 20


# Default configs for different deployment profiles

DEVELOPMENT_CONFIG = PipelineConfig(
    stt=STTConfig(provider=Provider.FASTER_WHISPER, model="tiny.en", device="cpu", compute_type="int8"),
    llm=LLMConfig(
        provider=Provider.LLAMA_CPP,
        model=_LLM_MODEL_SMALL,
        n_gpu_layers=0,
        n_ctx=2048,
        max_tokens=256,
    ),
    tts=TTSConfig(provider=Provider.KOKORO, model=_TTS_MODEL, voice="af_heart"),
)

PRODUCTION_CONFIG = PipelineConfig(
    # Whisper small, not tiny.en. Measured on an RTX 3090: small costs about 30 ms
    # of a ~900 ms turn, and tiny.en misheard four utterances in seven during a live
    # call — the agent then answers the wrong question, which is the most visible
    # failure this product has. Development keeps tiny.en, because on a laptop CPU
    # small is several times slower and that 30 ms becomes seconds.
    stt=STTConfig(provider=Provider.FASTER_WHISPER, model="whisper-small", device="cuda"),
    llm=LLMConfig(provider=Provider.LLAMA_CPP, model=_LLM_MODEL_7B, n_gpu_layers=-1),
    tts=TTSConfig(provider=Provider.KOKORO, model=_TTS_MODEL),
)

# Speech runs locally; the LLM is any OpenAI-compatible endpoint (hosted API, or
# vLLM / llama-server on another machine). Point it elsewhere with FUSION_LLM_URL.
HYBRID_CONFIG = PipelineConfig(
    stt=STTConfig(provider=Provider.FASTER_WHISPER, model="tiny.en"),
    llm=LLMConfig(provider=Provider.OPENAI, model="gpt-4o-mini", api_key_env="OPENAI_API_KEY", max_tokens=256),
    tts=TTSConfig(provider=Provider.KOKORO, model=_TTS_MODEL),
    allow_cloud_fallback=True,
)

PROFILES = {"development": DEVELOPMENT_CONFIG, "production": PRODUCTION_CONFIG, "hybrid": HYBRID_CONFIG}
# What each profile is for, said wherever one is named: "development" and "production" read as stages
# of a project, but the difference is the machine (a laptop's CPU, or an NVIDIA GPU).
PROFILE_FOR = {"development": "laptops, on the CPU", "production": "an NVIDIA GPU",
               "hybrid": "speech here, the LLM from a server"}


def profile_label(name: str) -> str:
    """e.g. "development profile (for laptops, on the CPU)"."""
    return f"{name} profile (for {PROFILE_FOR[name]})" if name in PROFILE_FOR else f"{name} profile"


def profile_choices() -> str:
    return ", ".join(f"{name} ({PROFILE_FOR[name]})" for name in PROFILES)

# Environment variables that point any profile's LLM at an OpenAI-compatible endpoint
LLM_URL_ENV, LLM_MODEL_ENV, LLM_KEY_ENV_ENV = "FUSION_LLM_URL", "FUSION_LLM_MODEL", "FUSION_LLM_API_KEY_ENV"
# ...and choose the turn detector and the pause before the agent speaks
TURN_DETECTOR_ENV, TURN_WAIT_ENV = "FUSION_TURN_DETECTOR", "FUSION_TURN_WAIT_MS"
# ...and how long the caller must talk over the agent before it stops
INTERRUPT_AFTER_ENV = "FUSION_INTERRUPT_AFTER_MS"

# Authentication. The two sides are deliberately not named alike: a server
# declares which keys it ACCEPTS, a client sends the one key it HAS, and on a
# development machine both live in the same .env.
ACCEPTED_KEYS_ENV = "FUSION_ACCEPTED_KEYS"  # server: keys it accepts
ACCEPTED_KEYS_FILE_ENV = "FUSION_ACCEPTED_KEYS_FILE"  # server: the same, from a file it can re-read
API_KEY_ENV = "FUSION_API_KEY"  # client: the key `frun talk` presents
AGENT_ENV = "FUSION_AGENT"  # the agent file to run, when no path is given on the command line
PUBLIC_URL_ENV = "FUSION_PUBLIC_URL"  # the address people (and phone providers) reach this server at
TOKEN_TTL_ENV = "FUSION_SESSION_TOKEN_TTL_S"  # how long a browser's session token lives
TRUSTED_PROXY_ENV = "FUSION_TRUSTED_PROXY"  # believe X-Forwarded-*; only true behind your own proxy


def with_env_overrides(config: PipelineConfig, environ=None) -> PipelineConfig:
    """Apply FUSION_LLM_URL / FUSION_LLM_MODEL / FUSION_LLM_API_KEY_ENV to a profile.

    FUSION_LLM_URL=http://localhost:8080/v1 frun up   → the LLM is served by that endpoint
    FUSION_LLM_API_KEY_ENV=GROQ_API_KEY               → the key is read from $GROQ_API_KEY
    """
    env = os.environ if environ is None else environ
    config = _with_turn_overrides(config, env)
    url = env.get(LLM_URL_ENV)
    if not url:
        if env.get(LLM_MODEL_ENV) or env.get(LLM_KEY_ENV_ENV):
            if config.llm.provider != Provider.OPENAI and not config.llm.runtime:
                raise ValueError(f"{LLM_MODEL_ENV} and {LLM_KEY_ENV_ENV} need {LLM_URL_ENV} (the endpoint to use)")
            updates = {}
            if env.get(LLM_MODEL_ENV):
                updates["model"] = env[LLM_MODEL_ENV]
            if env.get(LLM_KEY_ENV_ENV):
                updates["api_key_env"] = env[LLM_KEY_ENV_ENV]
            return config.model_copy(update={"llm": config.llm.model_copy(update=updates)})
        return config
    # Moving an endpoint (vLLM to another port, say) keeps the name the config already gives it
    model = env.get(LLM_MODEL_ENV) or _served_name(config.llm)
    if not model:
        raise ValueError(f"{LLM_URL_ENV} is set; also set {LLM_MODEL_ENV} to the model's name on that server")
    from fusion_runtime.runtimes.openai_http.llm import OPTIONS as ENDPOINT_OPTIONS

    llm = config.llm.model_copy(update={
        "provider": Provider.OPENAI, "runtime": None, "api_base": url, "model": model,
        "api_key_env": env.get(LLM_KEY_ENV_ENV) or None,
        # Settings for the runtime this replaces (flash_attn for llama.cpp, say) don't apply to an endpoint
        "options": {**_moved_server_defaults(config.llm),
                    **{k: v for k, v in config.llm.options.items() if k in ENDPOINT_OPTIONS}},
    })
    return config.model_copy(update={"llm": llm})


def _moved_server_defaults(llm: "LLMConfig") -> dict:
    """A vllm:/sglang: model moved elsewhere with FUSION_LLM_URL is still a model server: keep its warm-up."""
    from fusion_runtime.resolver import SERVED_RUNTIMES

    return {"warmup": True} if llm.runtime in SERVED_RUNTIMES else {}


def _served_name(llm: "LLMConfig") -> Optional[str]:
    """The model's name on a server, if the config already runs its LLM on one; None for a local model."""
    from fusion_runtime.resolver import SERVED_RUNTIMES, _served_model_name

    named = llm.options.get("model_name")
    if llm.runtime in SERVED_RUNTIMES:
        is_url = (llm.model or "").startswith(("http://", "https://"))
        return named or (None if is_url or not llm.model else _served_model_name(llm.model))
    if llm.runtime == "openai_http" or (llm.model or "").startswith(("http://", "https://")):
        return named
    if llm.runtime is None and llm.provider == Provider.OPENAI and llm.api_base:  # not a hosted API's default
        return llm.model
    return None


def _with_turn_overrides(config: PipelineConfig, env) -> PipelineConfig:
    updates = {}
    if env.get(TURN_DETECTOR_ENV):
        updates["runtime"] = env[TURN_DETECTOR_ENV]
    for variable, field_name in ((TURN_WAIT_ENV, "min_silence_ms"), (INTERRUPT_AFTER_ENV, "barge_in_min_speech_ms")):
        if env.get(variable):
            try:
                updates[field_name] = int(env[variable])
            except ValueError:
                raise ValueError(f"{variable} must be a whole number of milliseconds, got {env[variable]!r}") from None
            if updates[field_name] < 0:
                raise ValueError(f"{variable} can't be negative")
    if not updates:
        return config
    return config.model_copy(update={"turn_detection": config.turn_detection.model_copy(update=updates)})


def load_profile(name: str, environ=None) -> PipelineConfig:
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; choose one of: {profile_choices()}")
    return with_env_overrides(PROFILES[name], environ)
