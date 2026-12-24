"""Built-in runtimes: error handling without models, and conformance with real models when downloaded."""
import wave
from pathlib import Path

import pytest
from fusion_runtime.config import DEVELOPMENT_CONFIG, PipelineConfig
from fusion_runtime.contract import (
    ModelNotFound,
    ModelSpec,
    STTRequest,
    UnsupportedModel,
)
from fusion_runtime.engine import PipelineOrchestrator
from fusion_runtime.engine.orchestrator import _resample_pcm16
from fusion_runtime.registry import create_runtime
from fusion_runtime.resolver import ResolvedModel, resolve_stage_config
from fusion_runtime.runtimes.onnx.tts import OnnxTTS
from fusion_runtime.telemetry import ListSink, telemetry
from fusion_runtime.testing.conformance import assert_conforms, check_runtime
from fusion_runtime.testing.fakes import fake_spec

FIXTURE = Path(__file__).parent / "fixtures" / "hello.wav"


def test_onnx_rejects_an_unknown_family():
    with pytest.raises(UnsupportedModel, match="known families: kokoro"):
        OnnxTTS(ModelSpec(stage="tts", runtime="onnx", model="x.onnx", family="nope"))


async def test_kokoro_missing_files_say_how_to_get_them(tmp_path):
    runtime = OnnxTTS(ModelSpec(stage="tts", runtime="onnx", model=str(tmp_path / "model.onnx"), family="kokoro"))
    with pytest.raises(ModelNotFound, match="frun models pull"):
        await runtime.load()


async def test_llama_cpp_missing_file(tmp_path):
    runtime = create_runtime(ModelSpec(stage="llm", runtime="llama_cpp", model=str(tmp_path / "none.gguf")))
    with pytest.raises(ModelNotFound):
        await runtime.load()


def test_resampling_changes_rate_and_keeps_duration():
    pcm = b"\x00\x10" * 24000
    out = _resample_pcm16(pcm, 24000, 16000)
    assert len(out) == 2 * 16000
    assert _resample_pcm16(pcm, 24000, 24000) is pcm


async def test_initialize_loads_resolved_runtimes_and_sizes_queues(monkeypatch):
    specs = {
        "stt": fake_spec("stt", max_concurrency=3),
        "llm": fake_spec("llm", max_concurrency=2),
        "tts": fake_spec("tts"),
    }
    targets = {
        "stt": "fusion_runtime.testing.fakes:FakeSTTRuntime",
        "llm": "fusion_runtime.testing.fakes:FakeLLMRuntime",
        "tts": "fusion_runtime.testing.fakes:FakeTTSRuntime",
    }

    def fake_resolve(stage, stage_config, **_):
        spec = specs[stage]
        spec = ModelSpec(stage=stage, runtime=targets[stage], model="fake", options=spec.options)
        return ResolvedModel(spec, "plugin", None)

    monkeypatch.setattr("fusion_runtime.resolver.resolve_stage_config", fake_resolve)
    orch = PipelineOrchestrator(PipelineConfig())

    async def no_vad():
        return None

    monkeypatch.setattr(orch, "_load_vad_frame_model", no_vad)
    sink = ListSink()
    telemetry.add_sink(sink)
    try:
        await orch.initialize()
    finally:
        telemetry.remove_sink(sink)
    assert orch.ready and orch.llm.loaded and orch.stt.loaded and orch.tts.loaded
    assert orch.scheduler("stt").max_concurrency == 3 and orch.scheduler("llm").max_concurrency == 2
    loaded = {e.stage: e.attrs for e in sink.named("model.loaded")}
    assert loaded["llm"]["runtime"].endswith("FakeLLMRuntime")
    await orch.shutdown()
    assert orch.llm.closed and not orch.ready


async def test_a_model_that_doesnt_resolve_fails_startup_with_a_fix(monkeypatch, tmp_path):
    monkeypatch.setenv("FUSION_MODEL_DIR", str(tmp_path))
    orch = PipelineOrchestrator(PipelineConfig())
    sink = ListSink()
    telemetry.add_sink(sink)
    try:
        with pytest.raises(ModelNotFound):
            await orch._load_runtime("llm")
    finally:
        telemetry.remove_sink(sink)
    failure = sink.named("model.load_failed")[0]
    assert failure.error.code == "model_not_found" and "frun models pull" in failure.error.message


# ---- real models (skipped when not downloaded) ----------------------------------------------

def _resolved_or_skip(stage):
    try:
        return resolve_stage_config(stage, getattr(DEVELOPMENT_CONFIG, stage))
    except ModelNotFound as e:
        pytest.skip(f"{stage} model not downloaded: {e}")


@pytest.mark.integration
@pytest.mark.parametrize("stage", ["stt", "llm", "tts"])
async def test_real_runtime_conforms(stage):
    resolved = _resolved_or_skip(stage)
    runtime = create_runtime(resolved.spec)
    kwargs = {}
    if stage == "stt":
        with wave.open(str(FIXTURE), "rb") as wav:
            kwargs["stt_audio"] = wav.readframes(wav.getnframes())
    assert_conforms(await check_runtime(runtime, **kwargs))


async def test_fake_turn_detector_conforms():
    from fusion_runtime.testing.fakes import FakeTurnDetector

    assert_conforms(await check_runtime(FakeTurnDetector(fake_spec("turn", uses_audio=True, uses_history=True))))


async def test_silence_detector_conforms():
    from fusion_runtime.turns.silence import SilenceTurnDetector

    assert_conforms(await check_runtime(SilenceTurnDetector(ModelSpec(stage="turn", runtime="silence", model=""))))


async def test_a_broken_turn_detector_plugin_fails_startup_with_a_reason(monkeypatch):
    orch = PipelineOrchestrator(PipelineConfig())
    orch.config.turn_detection.runtime = "no_such_package.turns:Detector"
    sink = ListSink()
    telemetry.add_sink(sink)
    try:
        with pytest.raises(Exception, match="PYTHONPATH"):
            await orch._load_turn_detector()
    finally:
        telemetry.remove_sink(sink)
    assert sink.named("model.load_failed")[0].stage == "turn"


class _Segment:
    def __init__(self, text, no_speech_prob):
        self.text, self.no_speech_prob = text, no_speech_prob


class _Info:
    language, language_probability = "en", 1.0


class _WhisperWithGuesses:
    """faster-whisper reports how sure it is that a segment isn't speech."""

    def __init__(self, segments):
        self.segments = segments

    def transcribe(self, audio, **options):
        self.options = options
        return iter(self.segments), _Info()


async def test_whisper_gets_room_for_what_could_have_been_said_and_one_retry():
    """On words cut in half it can repeat itself until it runs out of room: 20 s for 3 s of speech."""
    from fusion_runtime.runtimes.ctranslate2.stt import CTranslate2STT

    async def options_for(seconds, language=None, **options):
        stt = CTranslate2STT(ModelSpec(stage="stt", runtime="ctranslate2", model="whisper", options=options))
        stt.model = _WhisperWithGuesses([_Segment(" Hello.", 0.01)])
        await stt.transcribe([STTRequest(audio=b"\x01\x00" * int(16000 * seconds), language=language)])
        return stt.model.options

    short = await options_for(3)
    assert short["max_new_tokens"] == 122 and short["temperature"] == [0.0, 0.4]
    assert (await options_for(3, "hi-IN"))["max_new_tokens"] == 122
    # Whisper writes some scripts almost byte by byte: Burmese takes 70 tokens a second spoken fast
    assert (await options_for(1.5, "my"))["max_new_tokens"] > 1.5 * 70
    assert (await options_for(4.3, "my"))["max_new_tokens"] is None
    assert (await options_for(20))["max_new_tokens"] is None  # Whisper's own limit is tighter
    assert (await options_for(3, temperatures=[0.0]))["temperature"] == [0.0]


async def test_a_dense_language_whisper_detects_itself_gets_the_room_it_needs():
    """With no language set, it's known only after the first pass, which was cut short."""
    from fusion_runtime.runtimes.ctranslate2.stt import CTranslate2STT

    calls = []

    class Whisper:
        def transcribe(self, audio, **options):
            calls.append((options["language"], options["max_new_tokens"]))
            info = type("Info", (), {"language": "gu", "language_probability": 0.9})()
            whole = options["max_new_tokens"] is None
            segment = _Segment(" whole" if whole else " who", 0.01)
            segment.tokens = list(range(150 if whole else options["max_new_tokens"]))
            return iter([segment]), info

    stt = CTranslate2STT(ModelSpec(stage="stt", runtime="ctranslate2", model="whisper", options={}))
    stt.model = Whisper()
    [result] = await stt.transcribe([STTRequest(audio=b"\x01\x00" * 16000 * 3)])
    assert result.text.strip() == "whole" and result.language == "gu"
    assert calls == [(None, 122), ("gu", None)]


async def _transcribe(segments, **options):
    from fusion_runtime.runtimes.ctranslate2.stt import CTranslate2STT

    stt = CTranslate2STT(ModelSpec(stage="stt", runtime="ctranslate2", model="whisper", options=options))
    stt.model = _WhisperWithGuesses(segments)
    results = await stt.transcribe([STTRequest(audio=b"\x00\x00" * 16000)])
    return results[0]


async def test_invented_speech_is_dropped_but_real_speech_is_kept():
    """Whisper invents phrases from its training videos when it hears almost nothing
    ("Thank you for watching"); it scores those as probably-not-speech."""
    sink = ListSink()
    telemetry.add_sink(sink)
    try:
        real = await _transcribe([_Segment(" Hello, how are you?", 0.011)])
        invented = await _transcribe([_Segment(" Thank you for watching.", 0.68)])
        mixed = await _transcribe([_Segment(" I want a refund.", 0.05), _Segment(" We'll see you guys.", 0.7)])
    finally:
        telemetry.remove_sink(sink)
    assert real.text == " Hello, how are you?"
    assert invented.text == ""
    assert mixed.text == " I want a refund."
    dropped = sink.named("stt.invented_speech_dropped")
    assert len(dropped) == 2 and dropped[0].attrs["no_speech_prob"] == 0.68


async def test_the_threshold_is_a_setting():
    quiet = [_Segment(" maybe words", 0.65)]
    assert (await _transcribe(quiet, no_speech_threshold=0.9)).text == " maybe words"
    assert (await _transcribe(quiet, no_speech_threshold=None)).text == " maybe words"  # off
    assert (await _transcribe(quiet)).text == ""


def test_onnxruntime_trouble_is_named_with_its_fix():
    """Pod test, 25 Sep: the CPU build of onnxruntime overwrote the GPU one, and Kokoro ran on the CPU silently."""
    from fusion_runtime.runtimes.onnx.kokoro import provider_warnings

    cuda = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert provider_warnings(cuda, cuda, ["onnxruntime-gpu"]) == []  # all well
    assert provider_warnings(["CPUExecutionProvider"], ["CPUExecutionProvider"], ["onnxruntime"]) == []  # a Mac
    clash = provider_warnings(["CPUExecutionProvider"], ["CPUExecutionProvider"], ["onnxruntime", "onnxruntime-gpu"])
    assert "both onnxruntime and onnxruntime-gpu" in clash[0][0] and "pip uninstall -y onnxruntime" in clash[0][1]
    assert "has no CUDA provider" in clash[1][0]
    fell_back = provider_warnings(cuda, ["CPUExecutionProvider"], ["onnxruntime-gpu"])
    assert fell_back[0][0] == "text-to-speech is running on the CPU: CUDAExecutionProvider didn't load"
    # Every fix keeps the CUDA 12 build: an uncapped reinstall gets PyPI's CUDA 13 one and falls back
    # to the CPU again (pod test, 15 Dec: the start-up warning said exactly that)
    for _, fix in clash + fell_back:
        assert '"onnxruntime-gpu>=1.18,<1.27"' in fix
    assert "1.30" not in fell_back[0][1] and "CUDA 13" in fell_back[0][1]


def test_tts_on_the_cpu_by_choice_isnt_a_warning():
    """ONNX_PROVIDER=CPUExecutionProvider on a GPU machine leaves the GPU to the LLM; that's not a broken install."""
    from fusion_runtime.runtimes.onnx.kokoro import provider_warnings

    cpu = ["CPUExecutionProvider"]
    assert provider_warnings(cpu, cpu, ["onnxruntime-gpu"], cpu_on_purpose=True) == []
    assert "has no CUDA provider" in provider_warnings(cpu, cpu, ["onnxruntime-gpu"])[0][0]  # not chosen: said


# ---- Whisper batches ----------------------------------------------------------------------------

def _batching_stt(outs=None, crash=None):
    from fusion_runtime.runtimes.ctranslate2.stt import CTranslate2STT

    stt = CTranslate2STT(ModelSpec(stage="stt", runtime="ctranslate2", model="whisper"))
    stt.model, stt._max_batch, stt.calls = object(), 4, []

    def batch_sync(items):
        stt.calls.append(len(items))
        if crash:
            raise RuntimeError(crash)
        return [(f" window {i}", "en", 1.0, []) for i in range(len(items))] if outs is None else outs

    stt._transcribe_batch_sync = batch_sync
    return stt


async def test_a_bad_request_fails_alone_and_the_rest_share_one_call():
    from fusion_runtime.contract import InvalidRequest, Transcript

    stt = _batching_stt()
    good = b"\x01\x00" * 1600
    results = await stt.transcribe([STTRequest(audio=good), STTRequest(audio=b"\x01"), STTRequest(audio=good)])
    assert stt.calls == [2]  # the odd-length one never reached the model
    assert isinstance(results[1], InvalidRequest)
    assert [r.text for r in (results[0], results[2])] == [" window 0", " window 1"]
    assert isinstance(results[0], Transcript) and results[0].duration_s == 0.1


async def test_a_crashed_batch_is_a_failure_for_each_of_its_requests():
    from fusion_runtime.contract import RuntimeFailure

    stt = _batching_stt(crash="CUDA out of memory")
    results = await stt.transcribe([STTRequest(audio=b"\x01\x00" * 1600) for _ in range(3)])
    assert all(isinstance(r, RuntimeFailure) and "3 in one batch" in str(r) for r in results)


async def test_invented_speech_dropped_in_a_batch_is_reported():
    sink = ListSink()
    telemetry.add_sink(sink)
    try:
        stt = _batching_stt(outs=[(" Hello.", "en", 1.0, []), ("", "en", 1.0, [(" Thanks for watching.", 0.8)])])
        results = await stt.transcribe([STTRequest(audio=b"\x01\x00" * 1600) for _ in range(2)])
    finally:
        telemetry.remove_sink(sink)
    assert [r.text for r in results] == [" Hello.", ""]
    assert sink.named("stt.invented_speech_dropped")[0].attrs["no_speech_prob"] == 0.8


def test_batch_size_defaults_to_one_on_the_cpu_and_eight_on_a_gpu():
    from fusion_runtime.contract import InvalidRequest
    from fusion_runtime.runtimes.ctranslate2.stt import CTranslate2STT

    def sized(device, **options):
        stt = CTranslate2STT(ModelSpec(stage="stt", runtime="ctranslate2", model="whisper", options=options))
        stt.model = type("M", (), {"model": type("CT2", (), {"device": device})()})()
        return stt._batch_size()

    assert sized("cpu") == 1 and sized("cuda") == 8
    assert sized("cpu", max_batch=4) == 4
    with pytest.raises(InvalidRequest):
        sized("cuda", max_batch=0)


@pytest.mark.integration
async def test_real_whisper_gives_the_same_words_batched():
    resolved = _resolved_or_skip("stt")
    resolved.spec.options["max_batch"] = 4
    stt = create_runtime(resolved.spec)
    await stt.load()
    with wave.open(str(FIXTURE), "rb") as wav:
        hello = wav.readframes(wav.getnframes())
    with wave.open(str(FIXTURE.with_name("order_1042.wav")), "rb") as wav:
        order = wav.readframes(wav.getnframes())
    solo = (await stt.transcribe([STTRequest(audio=hello)]))[0]
    batched = await stt.transcribe([STTRequest(audio=hello), STTRequest(audio=order), STTRequest(audio=hello)])
    assert batched[0].text == batched[2].text == solo.text
    assert "order" in batched[1].text.lower() and batched[1].language == "en"

@pytest.mark.integration
def test_kokoro_never_reads_the_voice_file_after_loading():
    """4090 pod, 19 Nov: with max_concurrency above 1, sentences read the lazily loaded voice pack
    (a zip) at the same time and failed with "Overlapped entries ... possible zip bomb". The packs
    are read into memory once at load, so a sentence never touches the file."""
    from concurrent.futures import ThreadPoolExecutor

    from fusion_runtime.runtimes.onnx.kokoro import KokoroFamily

    resolved = _resolved_or_skip("tts")
    family = KokoroFamily(Path(resolved.spec.model), resolved.spec.options)
    family.load()
    voice = family.voices[0]

    class Untouchable(dict):
        def __getitem__(self, name):
            raise AssertionError(f"read {name} from the voice file during synthesis")

    family._kokoro.voices = Untouchable()
    texts = [f"Order {n} shipped on Thursday." for n in range(1040, 1046)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        audio = list(pool.map(lambda t: family.synthesize(t, voice, 1.0, None), texts))
    assert all(len(pcm) > 24000 for pcm in audio)  # every sentence came back as real speech (> 0.5 s)


def test_kokoro_runs_four_sentences_at_once_on_a_gpu_and_one_on_the_cpu():
    from fusion_runtime.runtimes.onnx.tts import OnnxTTS

    def concurrency(on_gpu, **options):
        tts = OnnxTTS(ModelSpec(stage="tts", runtime="onnx", model="model.onnx", family="kokoro", options=options))
        tts.family._kokoro = type("K", (), {"sess": type("S", (), {"get_providers": lambda self: (
            ["CUDAExecutionProvider", "CPUExecutionProvider"] if on_gpu else ["CPUExecutionProvider"])})()})()
        return tts.capabilities.max_concurrency

    assert concurrency(True) == 4 and concurrency(False) == 1
    assert concurrency(True, max_concurrency=2) == 2 and concurrency(False, max_concurrency=3) == 3
