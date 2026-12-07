"""Small helpers shared by several `frun` commands. Must stay import-light."""
from enum import Enum
from pathlib import Path


class Profile(str, Enum):
    development = "development"
    production = "production"
    hybrid = "hybrid"  # local speech, LLM from an OpenAI-compatible endpoint


def profile_config(profile: Profile, apply_env: bool = True):
    """The profile's config; with FUSION_LLM_* overrides applied unless apply_env is False."""
    from fusion_runtime.config import PROFILES, load_profile

    return load_profile(profile.value) if apply_env else PROFILES[profile.value]


VOICE_PATH = "/v1/voice/ws"


def voice_socket_url(url: str) -> str:
    """The voice WebSocket for a server address, however it was written.

    `frun token --url` takes http://, `frun talk` and `frun bench` take ws://; people paste either
    into either. http(s):// becomes ws(s)://, and an address with no path gets /v1/voice/ws.
    """
    url = url.strip()
    for plain, socket in (("http://", "ws://"), ("https://", "wss://")):
        if url.startswith(plain):
            url = socket + url[len(plain):]
    if "://" not in url:
        url = "ws://" + url
    scheme, rest = url.split("://", 1)
    host, _, path = rest.partition("/")
    if not path.strip("/"):
        return f"{scheme}://{host}{VOICE_PATH}"
    return url


def short_path(path: Path) -> str:
    home = str(Path.home())
    return "~" + str(path)[len(home):] if str(path).startswith(home) else str(path)
