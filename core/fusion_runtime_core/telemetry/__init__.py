"""Telemetry: structured events, per-turn timelines and error context.

    from fusion_runtime_core.telemetry import telemetry
    telemetry.emit("llm.first_token", stage="llm", duration_ms=115, model="...")

Conversation text stays out of logs unless `log_content` is enabled; secrets are
always redacted. The full fusion-runtime package adds Prometheus metrics.
"""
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
