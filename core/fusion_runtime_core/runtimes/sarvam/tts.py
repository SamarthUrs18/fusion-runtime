"""Text to speech by Sarvam: `sarvam:bulbul:v4-flash`. Ten Indian languages and Indian English.

Each sentence goes to POST /text-to-speech/stream and comes back as raw audio while it's made. The
API is documented at docs.sarvam.ai/api-reference/text-to-speech/convert-stream.

Options:
    voice         the speaker, such as "shubh" (bulbul:v3) or "simran_en_customer" (bulbul:v4-flash);
                  the model's default otherwise. Sarvam's own name for it, `speaker`, works too
    speed         1.0 is the voice's own, 0.5 to 2. `pace` works too
    language      "hi", "ta", "en"...: guides how numbers and dates are read (default "en"). Set it to what
                  the agent speaks. `language_code` works too
    api_key_env   environment variable holding the key (default SARVAM_API_KEY)
    pitch, loudness, temperature, enable_preprocessing, dict_id   Sarvam's own
    sample_rate   of the audio it sends: 8000, 16000, 22050 or 24000 (default)
    extra_body    any other field of the request, as a dict
    url           another address; timeout_s, default 30; verify=False skips the check while loading
"""
from typing import Dict

from fusion_runtime_core.contract import TTSRequest
from fusion_runtime_core.runtimes.hosted_tts import HostedTTS, Post
from fusion_runtime_core.runtimes.sarvam import language_code

FIELDS = ("pitch", "loudness", "temperature", "enable_preprocessing", "dict_id")
OPTIONS = ("voice", "speed", "language", "api_key_env", "sample_rate", "extra_body", "url", "timeout_s", "verify",
           "max_concurrency", *FIELDS)
PATH = "/text-to-speech/stream"


class SarvamTTS(HostedTTS):
    service = "sarvam"
    url = "https://api.sarvam.ai"
    rates = (8000, 16000, 22050, 24000)

    def headers(self, key: str) -> Dict[str, str]:
        return {"api-subscription-key": key}

    async def check(self) -> None:
        """An empty text makes no speech: a good key is told so (400 or 422), a bad one that it's bad (403)."""
        response = await self.client.post(PATH, json={"text": "", "model": self.spec.model})
        if response.status_code in (401, 402, 403):
            raise self._refusal(response)

    def post(self, request: TTSRequest) -> Post:
        options = self.spec.options
        body = {**(options.get("extra_body") or {}), "text": request.text, "model": self.spec.model,
                "language_code": language_code(self.setting("language", request.language), odia="od-IN") or "en-IN",
                "output_audio_codec": "linear16", "speech_sample_rate": self.sample_rate,
                **{name: options[name] for name in FIELDS if options.get(name) is not None}}
        voice = self.setting("voice", request.voice)
        if voice:
            body["speaker"] = voice
        speed = request.speed if request.speed != 1.0 else float(options.get("speed") or 1.0)
        if speed != 1.0:
            body["pace"] = speed
        return Post(PATH, body)
