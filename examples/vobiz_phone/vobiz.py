"""Vobiz (India), as a phone company of your own: answer a Vobiz number with a fusion agent.

In the Vobiz console, set your application's answer URL to https://<your server>/v1/phone/vobiz
(POST), and give fusion the account's auth token: VOBIZ_AUTH_TOKEN, in the environment or in a
.env file next to the agent.

Written from Vobiz's documentation (vobiz.ai/docs/programmable-voice) and tested against a
simulated Vobiz, not yet on a real number. Any company that streams calls over a WebSocket can be
added the same way: this file is all that's different about it.
"""
import base64
import hashlib
import hmac
import os
from xml.sax.saxutils import escape

from fusion_runtime import PhoneCall, PhoneProvider


class Vobiz(PhoneProvider):
    name = "vobiz"
    audio, rate = "mulaw", 8000

    # ---- someone calls: Vobiz asks us what to do ----

    def check(self, request):
        """Vobiz signs each webhook with the account's auth token: V3 proves it's Vobiz, V1 covers
        the fields too, so the caller's number can be believed. It doesn't sign the stream, which
        carries fusion's single-use token instead."""
        if request.is_stream:
            return False
        secret = os.environ["VOBIZ_AUTH_TOKEN"].encode()
        address = request.url.partition("?")[0]
        nonce = request.headers.get("x-vobiz-signature-v3-nonce", "")
        fields = "&".join(f"{name}={request.fields[name]}" for name in sorted(request.fields))
        v3 = base64.b64encode(hmac.digest(secret, f"{address}.{nonce}".encode(), hashlib.sha256))
        v1 = base64.b64encode(hmac.digest(secret, f"{address}{fields}".encode(), hashlib.sha1))
        return (hmac.compare_digest(v3, request.headers.get("x-vobiz-signature-v3", "").encode())
                and hmac.compare_digest(v1, request.headers.get("x-vobiz-signature", "").encode()))

    def ringing(self, request):
        if request.fields.get("Event") == "Hangup":  # when the hangup URL points here too
            return None
        return PhoneCall(id=request.fields["CallUUID"], caller=request.fields.get("From"),
                         called=request.fields.get("To"))

    def answer(self, request, stream_url):
        return ('<Response><Stream bidirectional="true" keepCallAlive="true" '
                f'contentType="audio/x-mulaw;rate=8000">{escape(stream_url)}</Stream></Response>')

    def busy(self, request):
        return "<Response><Speak>Sorry, all our lines are busy. Please call again.</Speak><Hangup/></Response>"

    # ---- the call's audio, as JSON messages ----

    def started(self, message):
        if message.get("event") != "start":
            return None
        return PhoneCall(id=message["start"]["callId"], stream_id=message["start"]["streamId"])

    def heard(self, message):
        event = message.get("event")
        if event == "media":
            return "audio", message["media"]["payload"]
        if event == "playedStream":
            return "played", message["name"]
        if event == "dtmf":
            return "key", message["dtmf"]["digit"]
        return None

    def play(self, audio, call):
        return {"event": "playAudio", "streamId": call.stream_id,
                "media": {"contentType": "audio/x-mulaw", "sampleRate": 8000, "payload": audio}}

    def mark(self, name, call):
        return {"event": "checkpoint", "streamId": call.stream_id, "name": name}

    def clear(self, call):
        return {"event": "clearAudio", "streamId": call.stream_id}
