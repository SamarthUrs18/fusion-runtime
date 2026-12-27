"""Text to speech by ElevenLabs: `elevenlabs:eleven_flash_v2_5`, with a voice's id.

Each sentence goes to POST /v1/text-to-speech/{voice}/stream and comes back as raw audio while it's
made. The API is documented at elevenlabs.io/docs/api-reference/text-to-speech/stream.

Options:
    voice         the voice's id (required): elevenlabs.io → Voices → ⋮ → Copy voice ID. `voice_id` works too
    api_key_env   environment variable holding the key (default ELEVENLABS_API_KEY)
    speed         1.0 is the voice's own
    stability, similarity_boost, style, use_speaker_boost   how the voice sounds
    language      "hi": for a model that speaks several and can't tell from the text. `language_code` works too
    seed, apply_text_normalization, pronunciation_dictionary_locators   ElevenLabs' own
    enable_logging  False keeps nothing on their side (enterprise accounts)
    sample_rate   of the audio it sends (default 24000)
    extra_body    any other field of the request, as a dict
    url           another address, such as https://api.in.residency.elevenlabs.io
    timeout_s     default 30; verify=False skips the check while loading
"""
from typing import Dict
from urllib.parse import quote

from fusion_runtime_core.contract import InvalidRequest, TTSRequest
from fusion_runtime_core.runtimes.hosted import base_language
from fusion_runtime_core.runtimes.hosted_tts import HostedTTS, Post, error_status

VOICE_SETTINGS = ("stability", "similarity_boost", "style", "use_speaker_boost")
FIELDS = ("seed", "apply_text_normalization", "pronunciation_dictionary_locators")
OPTIONS = ("voice", "speed", "language", "api_key_env", "enable_logging", "sample_rate", "extra_body", "url",
           "timeout_s", "verify", "max_concurrency", *VOICE_SETTINGS, *FIELDS)


class ElevenLabsTTS(HostedTTS):
    service = "elevenlabs"
    url = "https://api.elevenlabs.io"
    rates = (8000, 16000, 22050, 24000, 32000, 44100, 48000)

    def headers(self, key: str) -> Dict[str, str]:
        return {"xi-api-key": key}

    async def load(self) -> None:
        if not self.spec.options.get("voice"):
            raise InvalidRequest("which ElevenLabs voice? Set voice= to its id "
                                 "(elevenlabs.io → Voices → ⋮ → Copy voice ID)")
        await super().load()

    async def check(self) -> None:
        response = await self.client.get(f"/v1/voices/{quote(str(self.spec.options['voice']), safe='')}")
        # A key can be limited to speech alone, and then may not look a voice up: that's fine
        if response.status_code in (400, 401, 403, 404, 422) and error_status(response) != "missing_permissions":
            raise self._refusal(response)

    def post(self, request: TTSRequest) -> Post:
        options = self.spec.options
        body = {**(options.get("extra_body") or {}), "text": request.text, "model_id": self.spec.model,
                **{name: options[name] for name in FIELDS if options.get(name) is not None}}
        settings = {name: options[name] for name in VOICE_SETTINGS if options.get(name) is not None}
        speed = request.speed if request.speed != 1.0 else float(options.get("speed") or 1.0)
        if speed != 1.0:
            settings["speed"] = speed
        if settings:
            body["voice_settings"] = {**(body.get("voice_settings") or {}), **settings}
        language = base_language(self.setting("language", request.language))
        if language and "multilingual_v2" not in self.spec.model:  # which tells by itself, and refuses to be told
            body["language_code"] = language
        params = {"output_format": f"pcm_{self.sample_rate}"}
        if options.get("enable_logging") is not None:
            params["enable_logging"] = str(bool(options["enable_logging"])).lower()
        return Post(f"/v1/text-to-speech/{quote(str(self.setting('voice', request.voice)), safe='')}/stream", body, params)
