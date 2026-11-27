"""Silero voice-activity detection.

The model is not loaded here. Silero carries context from one frame into the
next, so two audio streams must never share a stream's state — the model runs
on onnxruntime (`fusion_runtime_core.vad.silero_onnx`), loaded once and shared, and
handing each stream its own state is the orchestrator's job
(`PipelineOrchestrator._load_vad_frame_model`). What's left in this class is the
configuration those streams are driven with, and the per-stream reset hook.

An earlier version of this file also implemented segment-level streaming
detection. Nothing ever called it, and it ran the model and discarded the
result; it was removed rather than left to mislead the next reader.
"""
from fusion_runtime_core.vad.base import VADBase


class SileroVAD(VADBase):
    """Frame-level Silero detection: thresholds and sample rate live here."""

    def __init__(self, config):
        super().__init__(config)
        self._state = None

    async def reset(self):
        self._state = None
