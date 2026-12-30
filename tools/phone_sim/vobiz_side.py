"""Vobiz's half of a phone call, for testing fusion without Vobiz or a number.

fusion doesn't know Vobiz: the agent brings it (examples/vobiz_phone). So this also tests adding a
phone company from outside fusion.

1. POST the number's answer URL (/v1/phone/vobiz) with the call's details, signed the way Vobiz
   signs its callbacks: V1 = base64(HMAC-SHA1 of the URL and the sorted fields), V3 =
   base64(HMAC-SHA256 of the URL, ".", and a nonce), both with the account's auth token
2. read the XML reply: a bidirectional <Stream> and its URL, token and all
3. open the stream (Vobiz doesn't sign it), then `start` and the caller as `media`; `playAudio` is
   played in order, each `checkpoint` answered with `playedStream` once the audio before it has
   played, `clearAudio` with `clearedAudio`. Hanging up closes the socket: Vobiz sends no `stop`.

Written from Vobiz's documentation (vobiz.ai/docs/programmable-voice), not the example's code. Its
stream is close to Plivo's, so the audio and playback are plivo_side's.
"""
import base64
import hashlib
import hmac
import json
import secrets
import uuid

from phone_call import Playback
from plivo_side import PlivoCall, media, parse_stream_xml  # noqa: F401 - part of this module's API


def sign(auth_token: str, url: str, fields: dict, nonce: str) -> dict:
    base = url.split("?")[0].split("#")[0]
    joined = base + "&".join(f"{k}={fields[k]}" for k in sorted(fields))

    def b64(message: str, algorithm) -> str:
        return base64.b64encode(hmac.new(auth_token.encode(), message.encode(), algorithm).digest()).decode()

    return {"X-Vobiz-Signature": b64(joined, hashlib.sha1),
            "X-Vobiz-Signature-V2": b64(base + nonce, hashlib.sha256), "X-Vobiz-Signature-V2-Nonce": nonce,
            "X-Vobiz-Signature-V3": b64(base + "." + nonce, hashlib.sha256), "X-Vobiz-Signature-V3-Nonce": nonce}


def call_fields(call_id: str, caller: str, called: str) -> dict:
    return {"Event": "StartApp", "CallUUID": call_id, "From": caller, "To": called, "Direction": "inbound",
            "CallStatus": "ringing"}


def start(stream_id: str, call_id: str) -> str:
    return json.dumps({"sequenceNumber": 0, "event": "start", "start": {
        "callId": call_id, "streamId": stream_id, "accountId": "500025", "tracks": ["inbound"],
        "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000}}, "extra_headers": "{}"})


class VobizCall(PlivoCall):
    provider = "vobiz"

    async def acknowledge(self, name: str) -> None:
        await self.ws.send(json.dumps({"event": "playedStream", "name": name}))  # no streamId, says Vobiz


async def place_call(base_url: str, auth_token: str, playback: Playback, caller: str = "+15550100001",
                     called: str = "+15550100999", **call_options):
    import httpx
    import websockets

    call_id, stream_id = str(uuid.uuid4()), str(uuid.uuid4())
    address, fields = base_url.rstrip("/") + "/v1/phone/vobiz", call_fields(call_id, caller, called)
    async with httpx.AsyncClient(timeout=10) as http:
        response = await http.post(address, data=fields,
                                   headers=sign(auth_token, address, fields, str(secrets.randbelow(10 ** 20)).zfill(20)))
    if response.status_code != 200:
        raise RuntimeError(f"the answer URL replied {response.status_code}: {response.text}")
    url, attributes, said = parse_stream_xml(response.text)
    if not url:
        raise RuntimeError(f"the call wasn't streamed; the caller heard: {' '.join(said) or response.text}")
    if attributes.get("bidirectional") != "true" or attributes.get("keepCallAlive") != "true":
        raise RuntimeError(f"Vobiz would hang up at once, or play nothing back: {attributes}")
    ws = await websockets.connect(url)
    await ws.send(start(stream_id, call_id))
    return VobizCall(ws, stream_id, call_id, playback, **call_options)
