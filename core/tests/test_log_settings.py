"""An app that uses the core alone sets its logs with the same variables as `frun up`."""
import pytest

from fusion_runtime_core.telemetry import hub
from fusion_runtime_core.telemetry.hub import Telemetry


@pytest.fixture(autouse=True)
def this_tests_stderr(monkeypatch):
    monkeypatch.setattr(hub, "_stderr_copy", None)  # kept for the whole process otherwise


@pytest.mark.parametrize("value, shown", [(None, "pretty"), ("json", "json"), ("off", "nothing"), ("loud", "pretty")])
def test_an_app_sets_its_logs_from_the_environment(monkeypatch, capfd, value, shown):
    for name in ("FUSION_LOG_FORMAT", "FUSION_LOG_LEVEL", "FUSION_LOG_CONTENT"):
        monkeypatch.delenv(name, raising=False)
    if value is not None:
        monkeypatch.setenv("FUSION_LOG_FORMAT", value)
    Telemetry().emit("turn.done", stage="turn")  # nothing was configured: the first event does it
    err = capfd.readouterr().err
    assert ("turn.done" in err) is (shown != "nothing")
    assert err.strip().startswith("{") is (shown == "json")


def test_an_app_can_ask_for_problems_only(monkeypatch, capfd):
    monkeypatch.delenv("FUSION_LOG_FORMAT", raising=False)
    monkeypatch.setenv("FUSION_LOG_LEVEL", "warning")
    logs = Telemetry()
    logs.emit("turn.done")
    logs.emit("tool.failed", level="warning")
    err = capfd.readouterr().err
    assert "tool.failed" in err and "turn.done" not in err
