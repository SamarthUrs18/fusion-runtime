"""`frun talk`: talk to a running server with your microphone."""
import os
import sys
from typing import Dict, List, Optional

import typer

from fusion_runtime.cli._common import VAR_HELP, read_variables

# 127.0.0.1, not localhost: on macOS "localhost" resolves to IPv6 (::1) first, so a
# stray IPv6 server on the same port answers instead of `frun up` (which binds IPv4).
DEFAULT_URL = "ws://127.0.0.1:8000/v1/voice/ws"


def _audio_available() -> bool:
    try:
        import sounddevice  # noqa: F401
    except ImportError:
        typer.echo("Error: `frun talk` needs the audio extra. Run: pip install 'fusion-runtime[talk]'", err=True)
        return False
    except OSError as e:  # sounddevice installed, but the PortAudio system library isn't
        hint = "sudo apt install libportaudio2" if sys.platform.startswith("linux") else "install PortAudio"
        typer.echo(f"Error: can't load the audio library ({e}). Fix: {hint}", err=True)
        return False
    return True


def _url_with_variables(url: str, key: Optional[str], variables: Dict[str, str]) -> str:
    """The voice WebSocket for a caller with these variables: they're left with the server, for a token."""
    import httpx

    address = "http" + url[len("ws"):]  # ws -> http, wss -> https
    host = "/".join(address.split("/", 3)[:3])
    response = httpx.post(f"{host}/v1/sessions", json={"variables": variables}, timeout=10,
                          headers={"Authorization": f"Bearer {key}"} if key else {})
    if response.status_code != 200:
        typer.echo(f"Error: the server didn't take the variables (HTTP {response.status_code}): {response.text}", err=True)
        raise typer.Exit(1)
    return f"{url}{'&' if '?' in url else '?'}token={response.json()['token']}"


def talk(
    url: str = typer.Option(DEFAULT_URL, "--url",
                            help="The server: ws://host:port/v1/voice/ws, or just http://host:port."),
    no_aec: bool = typer.Option(
        False, "--no-aec",
        help="Turn off echo cancellation. The mic is then muted while the bot talks, so you can't interrupt.",
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Print each turn's full timeline, not just the one-line summary.",
    ),
    key: str = typer.Option(
        None, "--key", help="The API key to present, when the server has authentication on. "
                            "Also: FUSION_API_KEY.",
    ),
    var: List[str] = typer.Option(None, "--var", metavar="NAME=VALUE", help=VAR_HELP),
) -> None:
    """Talk to the server with your microphone and speakers. You can interrupt the bot."""
    variables = read_variables(var)
    if not _audio_available():
        raise typer.Exit(1)

    import asyncio

    import websockets

    from fusion_runtime.cli import _talk_client
    from fusion_runtime.cli._common import voice_socket_url

    url = voice_socket_url(url)  # http:// or a bare host:port work too
    echo_cancellation = not no_aec and os.environ.get("FUSION_AEC", "1") not in ("0", "false", "False")
    typer.echo(f"Connecting to {url}")
    if sys.platform == "darwin":
        typer.echo("If the mic bar never moves: System Settings → Privacy & Security → Microphone → allow your terminal.")

    from fusion_runtime.security import client_key

    key, uri = key or client_key(url), url
    if variables:
        import httpx

        try:
            uri, key = _url_with_variables(url, key, variables), None  # the token stands for the key from here
        except httpx.HTTPError as e:
            typer.echo(f"\nError: can't reach {url} ({e}).\n"
                       "Is the server running? Start it in another terminal with: frun up", err=True)
            raise typer.Exit(1)
    client = _talk_client.VoiceChatClient(uri=uri, echo_cancellation=echo_cancellation, verbose=verbose, key=key)
    try:
        asyncio.run(client.run())
    except KeyboardInterrupt:
        typer.echo("\nStopped.")
    except (ConnectionRefusedError, OSError) as e:
        typer.echo(
            f"\nError: can't reach {url} ({e.strerror or e}).\n"
            "Is the server running? Start it in another terminal with: frun up",
            err=True,
        )
        raise typer.Exit(1)
    except websockets.exceptions.InvalidURI:
        typer.echo(f"Error: {url} isn't a valid WebSocket URL (expected ws://host:port/v1/voice/ws).", err=True)
        raise typer.Exit(1)
    except websockets.exceptions.InvalidMessage as e:
        typer.echo(
            f"\nError: something is answering on {url}, but it isn't fusion-runtime ({e}).\n"
            "Another program is probably using that port. Check with: lsof -nP -iTCP:8000 -sTCP:LISTEN\n"
            "Then stop it, or start the server on another port: frun up --port 8001",
            err=True,
        )
        raise typer.Exit(1)
    except websockets.exceptions.InvalidStatus as e:
        typer.echo(
            f"Error: the server refused the connection (HTTP {e.response.status_code}). "
            "Check the URL ends in /v1/voice/ws.",
            err=True,
        )
        raise typer.Exit(1)
    except websockets.exceptions.ConnectionClosed:
        typer.echo("\nThe server closed the connection.", err=True)
        raise typer.Exit(1)
