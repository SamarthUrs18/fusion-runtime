"""Silero voice-activity detection on onnxruntime, with no torch.

The ONNX graph keeps no state of its own: each call takes the stream's state in and hands the new
state back. So one loaded model serves every audio stream at once, and a stream is only a few
small arrays. (The TorchScript model kept its state inside, so every stream needed its own deep
copy of the whole model.)

Feeding matches Silero's own ONNX wrapper (`silero_vad.utils_vad.OnnxWrapper`, v6.3): each
frame is 512 samples at 16 kHz (256 at 8 kHz), sent with the last 64 (32) samples of the frame
before it as context.

The model file is Silero VAD v6.3 (MIT licence, Copyright (c) 2020-present Silero Team), shipped
in the package so nothing is downloaded at run time. sha256:
f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

MODEL_PATH = Path(__file__).with_name("silero_vad.onnx")
FRAME_SAMPLES = {16000: 512, 8000: 256}
CONTEXT_SAMPLES = {16000: 64, 8000: 32}


class SileroOnnx:
    """The loaded model. Thread-safe: onnxruntime allows concurrent `run` calls on one session."""

    def __init__(self, path: Optional[Path] = None):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        # Frames are tiny (~0.1 ms of work each): more threads only add contention, and the
        # engine already runs streams in parallel on its own pool.
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            str(path or MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"])

    def stream(self) -> "SileroStream":
        """Fresh state for one audio stream."""
        return SileroStream(self)


class SileroStream:
    """One audio stream's detector. Never share one between two streams: each frame's result
    depends on the frames before it."""

    def __init__(self, model: SileroOnnx):
        self._session = model.session
        self.reset_states()

    def reset_states(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context: Optional[np.ndarray] = None
        self._sample_rate = 0

    def __call__(self, audio: np.ndarray, sample_rate: int) -> float:
        """Speech probability (0..1) for one frame: float32 samples in -1..1, shape (n,) or (1, n)."""
        x = np.asarray(audio, dtype=np.float32).reshape(1, -1)
        if sample_rate != 16000 and sample_rate % 16000 == 0:
            x = x[:, :: sample_rate // 16000]  # 32 / 48 kHz: keep every 2nd / 3rd sample, as Silero does
            sample_rate = 16000
        if sample_rate not in FRAME_SAMPLES:
            raise ValueError(f"Silero takes 8000 or 16000 Hz (or a multiple of 16000), not {sample_rate}")
        if x.shape[1] != FRAME_SAMPLES[sample_rate]:
            raise ValueError(
                f"Silero takes {FRAME_SAMPLES[sample_rate]} samples per frame at {sample_rate} Hz, "
                f"not {x.shape[1]}")
        if sample_rate != self._sample_rate:
            self.reset_states()
            self._sample_rate = sample_rate
        if self._context is None:
            self._context = np.zeros((1, CONTEXT_SAMPLES[sample_rate]), dtype=np.float32)
        x = np.concatenate([self._context, x], axis=1)
        out, self._state = self._session.run(
            None, {"input": x, "state": self._state, "sr": np.array(sample_rate, dtype=np.int64)})
        self._context = x[:, -CONTEXT_SAMPLES[sample_rate]:]
        return float(out[0, 0])
