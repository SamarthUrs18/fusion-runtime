"""Test-wide setup for the core package."""
import pytest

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
