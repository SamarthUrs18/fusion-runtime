"""Speech to text by Deepgram, live: `deepgram:nova-3`.

Audio goes to wss://api.deepgram.com/v1/listen as the person talks, and the words come back while
they do. fusion decides when a turn is over, so Deepgram's own endpointing is off; at a pause it's
sent Finalize, and answers with the last words at once. The protocol is Deepgram's, documented at
developers.deepgram.com/reference/speech-to-text/listen-streaming; this is our own implementation.

Its Flux models are for apps that let Deepgram decide the turns, over another protocol: not these.

Options, beside `language` (None: Deepgram's multilingual mode):
    api_key_env   environment variable holding the key (default DEEPGRAM_API_KEY)
    keyterm       words to listen for: names, products (a list)
    smart_format, numerals, profanity_filter, redact, filler_words, dictation, keywords, replace,
    tag, version, mip_opt_out   Deepgram's own, as its docs describe them. mip_opt_out=True keeps the
                  audio out of its model training
    params        any other query parameter, as a dict
    url           another address, such as wss://api.eu.deepgram.com
    timeout_s     to connect (default 5); verify=False skips the check while loading
"""
import json
from typing import Any, Dict, Optional
from urllib.parse import urlencode

from fusion_runtime_core.contract import InvalidRequest, RuntimeFailure
from fusion_runtime_core.runtimes.live_stt import SAMPLE_RATE, LiveStream, LiveSTT, query

OWN = ("keyterm", "smart_format", "numerals", "profanity_filter", "redact", "filler_words", "dictation", "keywords",
       "replace", "tag", "version", "mip_opt_out")
OPTIONS = ("language", "api_key_env", "params", "url", "timeout_s", "verify", "max_concurrency", *OWN)
URL = "wss://api.deepgram.com"


class DeepgramStream(LiveStream):
    keep_alive_s = 4.0  # it hangs up after about 12 s without a message

    def finish_message(self) -> str:
        return json.dumps({"type": "Finalize"})

    def keep_alive_message(self) -> str:
        return json.dumps({"type": "KeepAlive"})

    def goodbye_message(self) -> str:
        return json.dumps({"type": "CloseStream"})

    def heard(self, message: Dict[str, Any]) -> None:
        kind = message.get("type")
        if kind == "Error":
            self.broken(RuntimeFailure(f"Deepgram reported an error: {message.get('description') or message}"[:300]))
        if kind != "Results":
            return
        best = ((message.get("channel") or {}).get("alternatives") or [{}])[0]
        languages = best.get("languages") or []
        if languages:
            self.language = languages[0]
        text = best.get("transcript") or ""
        if message.get("is_final"):
            self.settled(text)
        else:
            self.guess(text)
        if message.get("from_finalize"):
            self.all_settled()


class DeepgramSTT(LiveSTT):
    service = "deepgram"

    def address(self, language: Optional[str]) -> str:
        options, model = self.spec.options, self.spec.model
        if model.startswith("flux"):
            raise InvalidRequest(f"{model} decides the turns itself, which is fusion's job here: "
                                 "use a Nova model, such as deepgram:nova-3")
        settings = {"model": model, "language": language or "multi", "smart_format": True,
                    **{name: options[name] for name in OWN if options.get(name) is not None},
                    **(options.get("params") or {}),
                    # how fusion listens: not for changing
                    "encoding": "linear16", "sample_rate": SAMPLE_RATE, "channels": 1, "interim_results": True,
                    "endpointing": False}
        return f"{(options.get('url') or URL).rstrip('/')}/v1/listen?{urlencode(query(settings))}"

    def headers(self, key: str) -> Dict[str, str]:
        return {"Authorization": f"Token {key}"}

    def make_stream(self, socket) -> DeepgramStream:
        return DeepgramStream(socket)
