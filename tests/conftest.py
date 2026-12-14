"""Test-wide setup.

The one thing here matters: `frun` reads a `.env` from the directory it runs in,
which during a test run is this repository. A developer with their own `.env` —
a key they generated while trying the auth flow, say — would otherwise change
what the tests see, and the failure looks like a bug in the code rather than a
file on one machine. CI, with no `.env`, would disagree with the laptop.
"""
import pytest

# Blanked rather than deleted: env.py only fills in what isn't already set, so an
# empty value is what stops a real .env being read on top. A test that wants one
# of these sets it as usual, and that wins.
# Not FUSION_CONFIG: an empty profile name is an error, not "no profile", so
# blanking it would break every test that starts a server.
FROM_A_DEVELOPERS_ENV_FILE = (
    "FUSION_ACCEPTED_KEYS", "FUSION_ACCEPTED_KEYS_FILE", "FUSION_API_KEY", "FUSION_ALLOWED_ORIGINS",
    "FUSION_TRUSTED_PROXY", "FUSION_AGENT",
)


@pytest.fixture(autouse=True)
def _ignore_the_developers_env_file(monkeypatch):
    for name in FROM_A_DEVELOPERS_ENV_FILE:
        monkeypatch.setenv(name, "")


# ---- no test reaches outside this machine -----------------------------------------------------
# fusion is for data that stays put, and its tests prove that by running offline. A test that
# opened a connection to the internet (one asked Hugging Face for a model's size on every run,
# found on a pod on 15 Dec) fails here, naming where it tried to go.

def _local(addr) -> bool:
    if not isinstance(addr, tuple):
        return True  # a Unix socket: a file on this machine
    host = str(addr[0])
    return host in ("localhost", "::1", "0.0.0.0", "::") or host.startswith(("127.", "::ffff:127."))


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    import socket

    reached = []
    connect, connect_ex = socket.socket.connect, socket.socket.connect_ex

    def guarded(method):
        def call(sock, addr):
            if not _local(addr):
                reached.append(addr)
                raise ConnectionRefusedError(f"a test tried to reach {addr} outside this machine")
            return method(sock, addr)
        return call

    monkeypatch.setattr(socket.socket, "connect", guarded(connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guarded(connect_ex))
    yield
    if reached:  # also when the code under test caught the error and carried on
        pytest.fail(f"this test tried to reach outside the machine: {reached}")
