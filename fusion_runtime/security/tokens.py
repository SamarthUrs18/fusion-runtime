"""Short-lived session tokens, for clients that can't hold a key.

A browser can do neither of the things a key needs: it can't keep a secret (the
page is public) and it can't set a header on a WebSocket handshake. So the page's
own backend — which does hold the key — asks for a token and hands that over:

    POST /v1/sessions   Authorization: Bearer <key>
      → {"token": "...", "expires_in": 60, "ws_url": "wss://…?token=..."}

The token is random, lives about a minute, and is destroyed the moment it is
used. That matters because a token ends up where a key never should: the address
bar, browser history, a screenshot, a proxy log. Single use plus a short life
means every one of those is already worthless by the time anyone reads it. A
reusable token would just be an API key with extra steps.

Tokens are held in memory, which is right for one process and wrong for several:
when the runtime is replicated behind a router, this becomes a shared store or a
signed token. Clients see no difference either way — they receive a string.
"""
import secrets
import time
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from fusion_runtime.security.keys import Principal

DEFAULT_TTL_S = 60
# The longest life a caller may ask for (POST /v1/sessions {"expires_in": ...}, `frun token
# --expires-in`): enough to send someone a link to open in the next while. Still single use.
MAX_REQUESTED_TTL_S = 3600
TOKEN_BYTES = 24


@dataclass(frozen=True)
class Minted:
    token: str
    expires_in: int


@dataclass
class _Entry:
    principal: Principal
    expires_at: float
    info: Mapping[str, Any]


class TokenStore:
    def __init__(self, ttl_s: int = DEFAULT_TTL_S, clock=time.monotonic):
        self.ttl_s = max(1, int(ttl_s))
        self._clock = clock
        self._tokens: Dict[str, _Entry] = {}

    def mint(self, principal: Principal, ttl_s: Optional[int] = None,
             info: Optional[Mapping[str, Any]] = None) -> Minted:
        """A new token. `ttl_s` asks for a lifetime other than the server's own, up to
        MAX_REQUESTED_TTL_S (or the server's, if that is longer). `info` is about the caller it's
        for, and stays here: the token itself says nothing."""
        self._purge()
        life = self.ttl_s if ttl_s is None else max(1, min(int(ttl_s), max(self.ttl_s, MAX_REQUESTED_TTL_S)))
        token = secrets.token_urlsafe(TOKEN_BYTES)
        self._tokens[token] = _Entry(principal=principal, expires_at=self._clock() + life, info=dict(info or {}))
        return Minted(token=token, expires_in=life)

    def redeem(self, token: Optional[str]) -> Optional[Principal]:
        """Spend a token. Returns who minted it, or None if it is unknown, expired
        or already used — the caller shouldn't be told which."""
        if not token:
            return None
        entry = self._tokens.pop(token, None)  # single use: gone whether or not it was valid
        if entry is None or entry.expires_at <= self._clock():
            return None
        return Principal(fingerprint=entry.principal.fingerprint, name=entry.principal.name, via="token", info=entry.info)

    def drop_for_key(self, fingerprint: str) -> int:
        """Forget every token a key minted. Called when that key is removed: a
        token inherits its key, so a revoked key must not keep working for
        another minute through tokens it already issued."""
        doomed = [t for t, e in self._tokens.items() if e.principal.fingerprint == fingerprint]
        for token in doomed:
            del self._tokens[token]
        return len(doomed)

    def _purge(self) -> None:
        now = self._clock()
        for token in [t for t, e in self._tokens.items() if e.expires_at <= now]:
            del self._tokens[token]

    def __len__(self) -> int:
        self._purge()
        return len(self._tokens)
