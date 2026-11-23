"""Silero VAD on onnxruntime: the bundled model, fed the way Silero's own wrapper feeds it."""
import hashlib
import wave
from pathlib import Path

import numpy as np
import pytest

from fusion_runtime_core.vad.silero_onnx import MODEL_PATH, SileroOnnx

FIXTURES = Path(__file__).parent / "fixtures"
MODEL_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"


def _wav(name):
    with wave.open(str(FIXTURES / name)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def _frames(audio, n=512):
    return [audio[i:i + n] for i in range(0, len(audio) - n + 1, n)]


@pytest.fixture(scope="module")
def model():
    return SileroOnnx()


def test_the_bundled_model_is_the_one_credited_in_notice():
    assert hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() == MODEL_SHA256


def test_speech_scores_high_and_silence_low(model):
    stream = model.stream()
    probs = [stream(f, 16000) for f in _frames(_wav("hello.wav"))]
    assert max(probs) > 0.9
    silent = model.stream()
    assert max(silent(np.zeros(512, dtype=np.float32), 16000) for _ in range(20)) < 0.1


def test_streams_sharing_one_model_stay_independent(model):
    """Interleaving two streams on one model gives each the result it gets alone."""
    speech = _frames(_wav("hello.wav"))
    alone = model.stream()
    expected = [alone(f, 16000) for f in speech]

    a, b = model.stream(), model.stream()
    got = []
    for f in speech:
        got.append(a(f, 16000))
        b(np.random.default_rng(0).uniform(-0.5, 0.5, 512).astype(np.float32), 16000)
    assert got == expected


def test_reset_states_starts_over(model):
    speech = _frames(_wav("hello.wav"))
    stream = model.stream()
    first = [stream(f, 16000) for f in speech]
    stream.reset_states()
    assert [stream(f, 16000) for f in speech] == first


def test_48k_is_downsampled_like_silero_does(model):
    speech = _frames(_wav("hello.wav"))
    at_16k = model.stream()
    at_48k = model.stream()
    for f in speech[:10]:
        upsampled = np.repeat(f, 3)  # every 3rd sample of this is the 16 kHz frame again
        assert at_48k(upsampled, 48000) == at_16k(f, 16000)


def test_wrong_frame_size_or_rate_is_refused(model):
    stream = model.stream()
    with pytest.raises(ValueError, match="512 samples"):
        stream(np.zeros(480, dtype=np.float32), 16000)
    with pytest.raises(ValueError, match="22050"):
        stream(np.zeros(512, dtype=np.float32), 22050)


def test_gives_silero_reference_probabilities(model):
    """Frame probabilities for hello.wav, taken from Silero's own TorchScript v6.3 model (which the
    ONNX file matched to 4e-7 on every frame of both fixtures). Catches a wrong model file or a
    change in how frames are fed (context, state, sample rate) that still "detects speech"."""
    stream = model.stream()
    probs = [stream(f, 16000) for f in _frames(_wav("hello.wav"))]
    reference = {0: 0.0675, 10: 0.9779, 20: 0.5289, 30: 0.9995, 40: 0.9998, 50: 1.0}
    for frame, expected in reference.items():
        assert probs[frame] == pytest.approx(expected, abs=1e-3), f"frame {frame}"
