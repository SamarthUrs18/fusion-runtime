"""Speech to text by Sarvam, live: `sarvam:saaras:v4`. 23 Indian languages, Indian English included.

Audio goes to wss://api.sarvam.ai/speech-to-text-realtime/ws as the person talks. fusion decides when
a turn is over ("manual" endpointing): it says when speech starts and when it pauses, and Sarvam
answers a pause with the final words. The protocol is Sarvam's, documented at docs.sarvam.ai; this is
our own implementation.

Options, beside `language` ("hi", "ta", "en"...; None: Sarvam detects it, per utterance):
    api_key_env   environment variable holding the key (default SARVAM_API_KEY)
    stream_type   "fast" (default) or "balanced": how soon the words come, against how right they are
    mode          transcribe (default), translate (to English), verbatim, translit or codemix
    prompt, keyterms   words to listen for: a hint, and a list of up to 50
    params        any other connection parameter, as a dict
    url           another address; timeout_s to connect (default 5); verify=False skips the check
                  while loading
"""
import json
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

from fusion_runtime_core.contract import AdapterError, AuthFailed, InvalidRequest, RuntimeFailure
from fusion_runtime_core.runtimes.live_stt import (
    SAMPLE_RATE,
    LiveStream,
    LiveSTT,
    Sent,
    query,
    refusal,
)
from fusion_runtime_core.runtimes.sarvam import language_code

OWN = ("stream_type", "mode", "prompt", "keyterms")
OPTIONS = ("language", "api_key_env", "params", "url", "timeout_s", "verify", "max_concurrency", *OWN)
URL = "wss://api.sarvam.ai"


class SarvamStream(LiveStream):
    keep_alive_s = 20.0  # it hangs up after 60 s
    key_env = "SARVAM_API_KEY"

    def __init__(self, socket) -> None:
        super().__init__(socket)
        self._speaking = False  # between our speech_start and speech_end
        self._settled_utterance = -1

    def audio_messages(self, pcm: bytes) -> List[Sent]:
        start: List[Sent] = [] if self._speaking else [json.dumps({"event": "speech_start"})]
        self._speaking = True
        return [*start, pcm]

    def finish_message(self) -> str:
        self._speaking = False
        return json.dumps({"event": "speech_end"})

    def keep_alive_message(self) -> str:
        return json.dumps({"event": "ping"})

    def goodbye_message(self) -> str:
        return json.dumps({"event": "end"})

    async def ready(self) -> None:
        """It accepts any connection, then says whether the key and the settings are good."""
        while True:
            message = json.loads(await self._socket.recv())
            if message.get("event") == "session.begin":
                return
            if message.get("event") == "error" and message.get("is_fatal", True):
                raise self._error(message)

    def heard(self, message: Dict[str, Any]) -> None:
        event, utterance = message.get("event"), message.get("utterance_idx")
        if event in ("transcript.partial", "transcript.final") and message.get("language"):
            self.language = str(message["language"]).split("-")[0]
        if event == "transcript.partial":
            if not isinstance(utterance, int) or utterance > self._settled_utterance:
                self.guess(message.get("text") or "")
        elif event == "transcript.final":
            if isinstance(utterance, int):
                self._settled_utterance = max(self._settled_utterance, utterance)
            self.settled(message.get("text") or "")
            self.all_settled()
        elif event == "error":
            if message.get("is_fatal", True):
                self.broken(self._error(message))
            else:
                from fusion_runtime_core.telemetry import telemetry

                telemetry.emit("stt.service_warning", level="warning", stage="stt", service="sarvam",
                               code=message.get("code"), detail=str(message.get("message"))[:200])

    def _error(self, message: Dict[str, Any]) -> AdapterError:
        code, detail = str(message.get("code") or ""), str(message.get("message") or message)[:300]
        if code == "invalid_subscription_key":
            return AuthFailed(f"Sarvam rejected the API key in {self.key_env}: {detail}")
        if code.startswith("invalid_"):
            return InvalidRequest(f"Sarvam refused the settings: {detail}")
        status = message.get("status_code")
        if isinstance(status, int):
            return refusal("Sarvam", status, detail, self.key_env)
        return RuntimeFailure(f"Sarvam reported an error: {detail}")


class SarvamSTT(LiveSTT):
    service = "sarvam"

    def address(self, language: Optional[str]) -> str:
        options = self.spec.options
        settings = {"model": self.spec.model, "language_code": language_code(language, odia="or-IN") or "auto",
                    "stream_type": "fast",
                    **{name: options[name] for name in OWN if options.get(name) is not None},
                    **(options.get("params") or {}),
                    # how fusion listens: not for changing
                    "encoding": "linear16", "sample_rate": SAMPLE_RATE, "endpointing": "manual"}
        if isinstance(settings.get("keyterms"), (list, tuple)):
            settings["keyterms"] = json.dumps(list(settings["keyterms"]), ensure_ascii=False)
        if settings["stream_type"] == "simulated":
            raise InvalidRequest('stream_type="simulated" sends no words until a pause, which a conversation needs: '
                                 'use "fast" or "balanced"')
        return f"{(options.get('url') or URL).rstrip('/')}/speech-to-text-realtime/ws?{urlencode(query(settings))}"

    def headers(self, key: str) -> Dict[str, str]:
        return {"api-subscription-key": key}

    def make_stream(self, socket) -> SarvamStream:
        stream = SarvamStream(socket)
        stream.key_env = self.spec.options.get("api_key_env") or SarvamStream.key_env
        return stream
