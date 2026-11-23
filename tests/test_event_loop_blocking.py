"""Nothing heavy may run on the event loop: it freezes audio input and barge-in for every conversation.

Each test here pins one blocking call that telemetry's event-loop monitor caught in a real
session (a 192 ms stall from Whisper decoding, 50-80 ms from Silero loads and inference).
"""
import asyncio
import threading

import numpy as np
from fusion_runtime.config import PipelineConfig
from fusion_runtime.contract import ModelSpec, STTRequest, Transcript
from fusion_runtime.engine import PipelineOrchestrator
from fusion_runtime.runtimes.ctranslate2.stt import CTranslate2STT
from fusion_runtime.telemetry import ListSink, telemetry

MAIN = threading.main_thread()


class _Segment:
    def __init__(self, text):
        self.text = text


class _Info:
    language = "en"
    language_probability = 1.0


class LazyWhisperModel:
    """Like faster-whisper: transcribe() is cheap, iterating the segments does the decoding."""

    def __init__(self):
        self.decode_threads = []

    def transcribe(self, audio, **options):
        def segments():
            self.decode_threads.append(threading.current_thread())
            yield _Segment(" hello")
            yield _Segment(" there")
        return segments(), _Info()


async def test_whisper_decoding_happens_off_the_event_loop():
    stt = CTranslate2STT(ModelSpec(stage="stt", runtime="ctranslate2", model="whisper"))
    stt.model = LazyWhisperModel()

    results = await stt.transcribe([STTRequest(audio=b"\x00\x00" * 16000)])
    assert isinstance(results[0], Transcript) and results[0].text == " hello  there"
    assert stt.model.decode_threads, "segments were never decoded"
    assert MAIN not in stt.model.decode_threads, "Whisper segments were decoded on the event loop thread"


def _orchestrator_with_fake_vad(model):
    orch = PipelineOrchestrator.__new__(PipelineOrchestrator)
    orch.config = PipelineConfig()
    vad = type("FakeVAD", (), {})()
    vad.config = type("C", (), {"threshold": 0.5})()
    vad.sample_rate = 16000
    vad._frame_model = model
    orch.vad = vad
    return orch


async def test_vad_inference_runs_off_the_event_loop():
    threads = []

    def fake_silero(audio, sr):
        threads.append(threading.current_thread())
        return float(np.abs(audio).mean() > 0.1)

    orch = _orchestrator_with_fake_vad(fake_silero)

    async def audio():
        for _ in range(20):
            yield np.full(512, 10000, dtype=np.int16).tobytes()

    kept = [frame async for frame in orch._apply_vad(audio())]
    assert len(kept) == 20
    assert threads and MAIN not in threads, "Silero ran on the event loop thread"
    orch.__dict__.pop("_vad_pool").shutdown(wait=True)


class SharedModel:
    loads = 0

    def __init__(self):
        SharedModel.loads += 1
        self.streams = []

    def stream(self):
        stream = object()
        self.streams.append(stream)
        return stream


async def test_each_stream_gets_its_own_state_from_one_loaded_model(monkeypatch):
    orch = _orchestrator_with_fake_vad(None)
    SharedModel.loads = 0

    async def load_template():
        return SharedModel()

    monkeypatch.setattr(orch, "_load_vad_template", load_template)
    first, second = await asyncio.gather(orch._load_vad_frame_model(), orch._load_vad_frame_model())
    assert first is not second, "two streams must never share state"
    assert SharedModel.loads == 1, "the model must be loaded once, not per stream"


async def test_failed_vad_load_is_reported_not_silent(monkeypatch):
    from fusion_runtime_core.vad import silero_onnx

    def broken_load(*args, **kwargs):
        raise RuntimeError("onnxruntime: failed to load the model")

    monkeypatch.setattr(silero_onnx, "SileroOnnx", broken_load)
    sink = ListSink()
    telemetry.add_sink(sink)
    try:
        orch = _orchestrator_with_fake_vad(None)
        assert await orch._load_vad_frame_model() is None
    finally:
        telemetry.remove_sink(sink)
    failed = sink.named("model.load_failed")
    assert failed and failed[0].stage == "vad" and failed[0].level == "warning"
    assert "interruptions don't work" in failed[0].attrs["impact"]
