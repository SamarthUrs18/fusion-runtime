"""Telemetry: structured events, per-turn timelines, Prometheus metrics, and error context.

    from fusion_runtime.telemetry import telemetry
    telemetry.emit("llm.first_token", stage="llm", duration_ms=115, model="...")

Conversation text stays out of logs unless `log_content` is enabled
(`frun up --log-content`); secrets are always redacted.

The hub, events and traces live in fusion-runtime-core (`fusion_runtime_core.telemetry`), shared
with this package; this package adds the Prometheus metrics (`metrics.py`) to the same hub.
"""
from fusion_runtime.telemetry.metrics import TelemetryMetrics
from fusion_runtime_core.telemetry.errors import describe_error, tag_stage
from fusion_runtime_core.telemetry.events import ErrorInfo, Event
from fusion_runtime_core.telemetry.hub import (
    Sink,
    Telemetry,
    current_session_id,
    session_scope,
    telemetry,
)
from fusion_runtime_core.telemetry.loop_monitor import LoopMonitor
from fusion_runtime_core.telemetry.sinks import ConsoleSink, JsonSink, ListSink
from fusion_runtime_core.telemetry.trace import SessionTrace, TurnTrace

# Every hub gets Prometheus metrics, the shared one included (core may have made it first).
Telemetry.metrics_factory = TelemetryMetrics
if telemetry.metrics is None:
    telemetry.metrics = TelemetryMetrics()

__all__ = [
    "describe_error", "tag_stage", "ErrorInfo", "Event", "Sink", "Telemetry", "current_session_id",
    "session_scope", "telemetry", "LoopMonitor", "ConsoleSink", "JsonSink", "ListSink",
    "SessionTrace", "TurnTrace", "TelemetryMetrics",
]
