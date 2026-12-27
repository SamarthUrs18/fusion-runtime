"""Speech services with an API of their own: Deepgram, ElevenLabs, Sarvam.

Named with the service in front, `deepgram:nova-3`, and paid for with a key in an environment
variable, never in code. Using one sends the call out of your server: audio to a speech-to-text
service, the agent's words to a text-to-speech one.

One adapter per service's protocol, for every model it has. Where a service calls something by
another name than fusion does (Sarvam's `speaker` is fusion's `voice`), both work.
"""
import difflib
import importlib
import os
from typing import Any, Dict, Mapping, NamedTuple, Optional, Tuple

from fusion_runtime_core.contract import AuthFailed, InvalidRequest, ModelSpec


class Service(NamedTuple):
    display: str
    key_env: str  # where its key is looked for, unless api_key_env says otherwise
    runtimes: Mapping[str, str]  # stage: "module:Class"
    example: Mapping[str, str]  # stage: a model
    names: Mapping[str, str] = {}  # its own names for settings fusion has


_HERE = "fusion_runtime_core.runtimes"
SERVICES: Dict[str, Service] = {
    "deepgram": Service("Deepgram", "DEEPGRAM_API_KEY", {"stt": f"{_HERE}.deepgram.stt:DeepgramSTT"},
                        {"stt": "deepgram:nova-3"}),
    "elevenlabs": Service("ElevenLabs", "ELEVENLABS_API_KEY", {"tts": f"{_HERE}.elevenlabs.tts:ElevenLabsTTS"},
                          {"tts": "elevenlabs:eleven_flash_v2_5"},
                          {"voice_id": "voice", "language_code": "language"}),
    "sarvam": Service("Sarvam", "SARVAM_API_KEY", {"stt": f"{_HERE}.sarvam.stt:SarvamSTT",
                                                   "tts": f"{_HERE}.sarvam.tts:SarvamTTS"},
                      {"stt": "sarvam:saaras:v4", "tts": "sarvam:bulbul:v4-flash"},
                      {"speaker": "voice", "pace": "speed", "language_code": "language"}),
}


def split_service(ref: str) -> Optional[Tuple[str, str]]:
    """("deepgram", "nova-3") for "deepgram:nova-3"; None when no service is named."""
    service, _, model = ref.partition(":")
    return (service, model) if service in SERVICES else None


def check_service(service: str, stage: str, model: str) -> None:
    known = SERVICES[service]
    if stage not in known.runtimes:
        does = " and ".join({"stt": "speech to text", "tts": "text to speech"}[s] for s in known.runtimes)
        raise InvalidRequest(f"fusion uses {known.display} for {does}, not for the {stage} stage")
    if not model.strip():
        raise InvalidRequest(f"which {known.display} model? For example {known.example[stage]!r}")


def own_names(service: str, options: Mapping[str, Any]) -> Dict[str, Any]:
    """Settings under fusion's names, whichever the caller used."""
    names, out = SERVICES[service].names, {}
    for name, value in options.items():
        ours = names.get(name, name)
        if ours in out:
            raise InvalidRequest(f"{name} and {ours} are the same setting on {SERVICES[service].display}: give one")
        out[ours] = value
    return out


def service_key(service: str, spec: ModelSpec) -> str:
    """The service's key, from the environment."""
    known = SERVICES[service]
    name = spec.options.get("api_key_env") or known.key_env
    key = (os.getenv(name) or "").strip()
    if not key:
        raise AuthFailed(f"the {known.display} API key is missing: set the environment variable {name}")
    return key


def open_service(stage: str, ref: str, **options: Any):
    """The runtime for a service's model, checked but not connected: `load()` does that."""
    found = split_service(ref)
    if found is None:
        raise InvalidRequest(f"{ref!r} names no speech service. They are: {', '.join(SERVICES)}")
    service, model = found
    check_service(service, stage, model)
    module, _, name = SERVICES[service].runtimes[stage].partition(":")
    source = importlib.import_module(module)
    options = own_names(service, {k: v for k, v in options.items() if v is not None})
    for given in options:
        if given not in source.OPTIONS:
            close = difflib.get_close_matches(given, source.OPTIONS, n=1)
            hint = f"Did you mean {close[0]!r}?" if close else f"It reads: {', '.join(sorted(source.OPTIONS))}."
            raise InvalidRequest(f"{service} has no setting {given!r}. {hint}")
    return getattr(source, name)(ModelSpec(stage, service, model, None, options))


def hosted_stt(ref: str, **options: Any):
    """Speech to text from a service, for Voice(stt=...): hosted_stt("deepgram:nova-3", keyterm=["Acme"])."""
    return open_service("stt", ref, **options)


def hosted_tts(ref: str, **options: Any):
    """Text to speech from a service, for Voice(tts=...): hosted_tts("elevenlabs:eleven_flash_v2_5", voice="...")."""
    return open_service("tts", ref, **options)


def base_language(language: Optional[str]) -> Optional[str]:
    """"en" for "en-US"."""
    return language.replace("_", "-").split("-")[0].lower() if language else None
