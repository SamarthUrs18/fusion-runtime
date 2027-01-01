"""The voice conversation loop: audio → VAD → STT → turn detection → LLM → TTS → audio.

`VoiceEngine` runs it with whatever speech-to-text, brain (an LLM runtime, or your own agent
through `fusion_runtime_core.brain.BrainLLM`) and text-to-speech it is given. fusion-runtime's
`PipelineOrchestrator` is this engine plus loading those models from a config.
"""
import asyncio
import contextlib
import difflib
import itertools
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import AsyncIterator, Dict, List, Optional, Sequence, Tuple

from fusion_runtime_core.call import KEEPS_FAILING, Call
from fusion_runtime_core.config import EngineSettings
from fusion_runtime_core.contract import (
    Cancelled,
    LLMRequest,
    LLMRuntime,
    Message,
    ModelSpec,
    STTRequest,
    STTRuntime,
    TranscribePace,
    TTSRequest,
    TTSRuntime,
    TurnDetector,
    TurnRequest,
    WaitRule,
)
from fusion_runtime_core.contract.turn import check_wait, check_wait_rules
from fusion_runtime_core.engine.barge_in import BargeInState
from fusion_runtime_core.engine.conversation import Conversation
from fusion_runtime_core.engine.scheduler import ModelScheduler
from fusion_runtime_core.engine.streaming import (
    LiveTranscriber,
    PartialTranscript,
    TurnTranscriber,
    raise_if_error,
)
from fusion_runtime_core.engine.text import END_OF_REPLY, REPLY_CUT_OFF, speakable_segments, words
from fusion_runtime_core.telemetry import SessionTrace, describe_error, tag_stage, telemetry
from fusion_runtime_core.telemetry.errors import STAGE_ATTR
from fusion_runtime_core.tools import Tool, ToolResult, hang_up
from fusion_runtime_core.turns.numbers import default_wait_rules
from fusion_runtime_core.vad import TurnState, VADBase
from fusion_runtime_core.vad.silero import SileroVAD

# Voice detection and speech to text work on 16 kHz audio; other microphone rates are resampled.
SPEECH_RATE = 16_000

# Silence after which the user's last words are transcribed, ahead of the turn ending
FINALIZE_AFTER_SILENCE_MS = 150


# A lookup cut in on gets this long more to finish, so its result informs the next answer
INTERRUPTED_TOOL_GRACE_S = 2.0

# Ending a call: how long after the agent's last words should have been played the call closes (audio
# reaches a client a little late), and how long a client that says it's still playing them is waited for
PLAYED_MARGIN_S = 0.3
STILL_PLAYING_LIMIT_S = 10.0
# And how long a sound that began as they ended is waited out, to see whether it's words
STILL_SPEAKING_LIMIT_S = 10.0


class VoiceEngine:
    """The real-time conversation loop, given its models.

        engine = VoiceEngine(stt=my_stt, llm=BrainLLM(my_agent), tts=my_tts)
        await engine.initialize()
        async for audio in engine.run_pipeline(mic_chunks(), system_prompt="..."):
            play(audio)

    One engine serves any number of conversations at once (each `run_pipeline` call is one);
    the models are shared, and every conversation gets its own voice detection state.
    `config` is an EngineSettings, or anything with the same `vad` and `turn_detection`
    fields (fusion-runtime's PipelineConfig).
    """

    def __init__(self, config=None, *, stt: Optional[STTRuntime] = None, llm: Optional[LLMRuntime] = None,
                 tts: Optional[TTSRuntime] = None, turn_detector: Optional[TurnDetector] = None,
                 wait_rules: Optional[Sequence[WaitRule]] = None,
                 transcribe_pace: Optional[TranscribePace] = None):
        self.config = config if config is not None else EngineSettings()
        # Model runtimes, shared by every conversation. Loaded by initialize().
        self.stt: Optional[STTRuntime] = stt
        self.llm: Optional[LLMRuntime] = llm
        self.tts: Optional[TTSRuntime] = tts
        self.ready = False
        self.vad: VADBase = SileroVAD(self.config.vad)
        self.turn_detector: Optional[TurnDetector] = turn_detector  # None: silence only, set up by initialize()
        # Rules for longer waits (and acknowledgements) after some words, numbers read out in pieces
        # by default (see fusion_runtime_core.contract.turn.WaitRule). None: the defaults; [] none.
        self.wait_rules: Optional[List[WaitRule]] = check_wait_rules(wait_rules)
        # How often a turn is transcribed while the person is still talking (see
        # fusion_runtime_core.turns.pace). None: every second, less often when the model is slow.
        self.transcribe_pace: Optional[TranscribePace] = transcribe_pace
        # What each stage's model resolved to, when something resolved them (fusion-runtime does)
        self.resolved_models: dict = {}

    def _turn_detector_name(self) -> str:
        turn_config = getattr(getattr(self, "config", None), "turn_detection", None)
        if turn_config is None:
            return "silence"
        return turn_config.runtime or getattr(getattr(turn_config, "provider", None), "value", None) or "silence"

    def scheduler(self, stage: str) -> ModelScheduler:
        """The queue in front of a stage's shared model, created on first use.

        Its concurrency comes from the loaded runtime's capabilities (the
        in-process llama.cpp model decodes one reply at a time; an HTTP
        endpoint takes many).
        """
        schedulers = self.__dict__.setdefault("_schedulers", {})
        if stage not in schedulers:
            runtime = getattr(self, stage, None)
            capabilities = getattr(runtime, "capabilities", None)
            resolved = self.__dict__.get("resolved_models", {}).get(stage)
            stage_config = getattr(getattr(self, "config", None), stage, None)
            model = _model_label(resolved) if resolved else getattr(stage_config, "model", "")
            schedulers[stage] = ModelScheduler(
                stage, model=str(model or ""), max_concurrency=getattr(capabilities, "max_concurrency", 1) or 1)
        return schedulers[stage]

    async def _load_runtime(self, stage: str):
        """Load and warm the runtime this engine was given for a stage."""
        runtime = getattr(self, stage)
        if runtime is None:
            raise ValueError(f"VoiceEngine has no {stage} runtime: pass {stage}=... when creating it")
        labels = {"runtime": getattr(getattr(runtime, "spec", None), "runtime", type(runtime).__name__),
                  "model": getattr(getattr(runtime, "spec", None), "model", None) or None}
        t0 = time.perf_counter()
        try:
            await runtime.load()
        except Exception as e:
            tag_stage(e, stage)
            telemetry.emit("model.load_failed", level="error", stage=stage, error=describe_error(e, stage), **labels)
            raise
        telemetry.emit("model.loaded", stage=stage, duration_ms=(time.perf_counter() - t0) * 1000, **labels)

    async def _load_turn_detector(self) -> None:
        """The detector this engine was given, or the built-in one: the turn ends after a pause."""
        if self.turn_detector is None:
            from fusion_runtime_core.turns.silence import SilenceTurnDetector

            self.turn_detector = SilenceTurnDetector(ModelSpec(stage="turn", runtime="silence", model=""))
        detector = self.turn_detector
        t0 = time.perf_counter()
        try:
            await detector.load()
        except Exception as e:
            tag_stage(e, "turn")
            telemetry.emit("model.load_failed", level="error", stage="turn", error=describe_error(e, "turn"),
                           runtime=getattr(detector.spec, "runtime", None))
            raise
        telemetry.emit("model.loaded", stage="turn", duration_ms=(time.perf_counter() - t0) * 1000,
                       uses_audio=detector.uses_audio, uses_history=detector.uses_history,
                       runtime=getattr(detector.spec, "runtime", None), model=getattr(detector.spec, "model", None) or None)

    def _mic_rate(self) -> int:
        """Sample rate of the microphone audio given to run_pipeline (EngineSettings.sample_rate)."""
        return int(getattr(self.config, "sample_rate", SPEECH_RATE) or SPEECH_RATE)

    async def initialize(self):
        """Load and warm up all models, reporting each one's load time."""
        rate = getattr(self.config, "sample_rate", SPEECH_RATE)
        if not isinstance(rate, int) or isinstance(rate, bool) or not 8_000 <= rate <= 192_000:
            raise ValueError(f"sample_rate is the microphone's rate in Hz (8000 to 192000), not {rate!r}")
        started = time.perf_counter()
        telemetry.emit("models.loading", stage="server")
        await asyncio.gather(self._load_runtime("stt"), self._load_runtime("llm"), self._load_runtime("tts"),
                             self._load_turn_detector())
        self.__dict__.pop("_schedulers", None)  # size queues from the loaded runtimes' capabilities
        self.ready = True
        # Load Silero once now, so sessions only add their own state (see _load_vad_frame_model).
        await self._load_vad_frame_model()
        telemetry.emit("models.ready", stage="server", duration_ms=(time.perf_counter() - started) * 1000)
        degraded = self.degraded()
        if degraded:
            # Said once here, and again on every session.start and in /health, so a server running
            # below strength stays visible hours later (the VAD was once broken for sessions unnoticed)
            telemetry.emit("server.degraded", level="warning", stage="server", components=sorted(degraded),
                           **{f"{name}_reason": reason for name, reason in degraded.items()})

    def degraded(self) -> Dict[str, str]:
        """Parts running below strength: {component: why}. Empty when everything is as configured."""
        found = dict(self.__dict__.get("_degraded", {}))
        for stage in ("stt", "llm", "tts"):
            runtime = self.__dict__.get(stage)
            health = getattr(runtime, "health", None)
            if callable(health):
                with contextlib.suppress(Exception):
                    state = health()
                    if getattr(state, "status", None) == "degraded":
                        found[stage] = state.detail or "degraded"
        return found

    async def shutdown(self):
        pool = self.__dict__.pop("_vad_pool", None)
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        self.ready = False
        for stage in ("stt", "llm", "tts", "turn_detector"):
            runtime = self.__dict__.get(stage)
            if runtime is not None:
                with contextlib.suppress(Exception):
                    await runtime.close()

    async def run_pipeline(
        self,
        audio_stream: AsyncIterator[bytes],
        system_prompt: str = "You are a helpful voice assistant.",
        on_event=None,
        barge_in: Optional["BargeInState"] = None,
        trace: Optional[SessionTrace] = None,
        tools: Sequence[Tool] = (),
        greeting: Optional[str] = None,
        greeting_interruptible: bool = True,
        call: Optional[Call] = None,
        if_reply_fails: Optional[str] = None,
        if_replies_keep_failing: Optional[str] = None,
    ) -> AsyncIterator[bytes]:
        """
        Main pipeline: Audio → STT → LLM → TTS → Audio
        Yields audio chunks for playback.

        tools — functions the model may call mid-reply (fusion_runtime.tools);
        the LLM runtime must support tool calling (see check_tools).

        greeting — said as soon as the pipeline starts, before the caller speaks.
        greeting_interruptible — False: talking over the greeting doesn't stop it.

        call — who is calling, for tools and the brain (fusion_runtime_core.call); one is made if not
        given. `call.end()` ends the conversation, once what the agent is saying has been heard.

        if_reply_fails — said when a turn fails, so the caller isn't left in silence: "Sorry, I didn't
        catch that. Could you say it again?". prerender() it, and it can be said with the speech
        service down. When the agent had already said goodbye, the call ends instead. None: say nothing.
        if_replies_keep_failing — said, in full, before too many failures in a row end the
        conversation (fusion_runtime_core.call.KEEPS_FAILING if not given; only with if_reply_fails).

        audio_stream — the microphone: 16-bit mono PCM at the configured sample_rate (16 kHz
        by default; anything else is resampled to 16 kHz).

        barge_in — how the engine knows the agent is still audible. Generating a reply counts by
        itself; audio still playing after that only counts if the app reports it with
        `barge_in.set_playing(True / False)`. Without that, talking over the end of a reply
        doesn't interrupt it.

        on_event(dict) — optional callback receiving live events:
          {"type": "transcript", "text": ..., "is_final": bool}
          {"type": "response", "text": <chunk so far>}
          {"type": "interrupted", "turn_id": ..., "heard": <what of the reply they heard>} — the
            user talked over the agent: stop playing the audio already given to you, now (what
            comes next is the answer to them). The history keeps only the words heard
          {"type": "turn_resumed", "replaces": <turn id>} — the user carried on after a pause;
            the reply to that turn was withdrawn and its words join the new turn
          {"type": "error", "turn_id": ..., "conversation_continues": True, "code": ...,
            "message": ..., "fix": ..., "retryable": ...} — one turn failed (the brain or the
            model raised, or the caller's words couldn't be transcribed or the reply said): the
            rest of its answer isn't said, and the conversation keeps listening. After
            `max_failed_turns` failures in a row (TurnSettings, 3 by default) run_pipeline
            raises the last one instead, with the failed turn's id as `fusion_turn_id`.
            `if_reply_fails`, when it's said, comes as {"type": "response", "apology": True, ...}
          {"type": "ended"} — the agent ended the call (`call.end()`), its last words have been
            heard, and run_pipeline is about to finish
          {"type": "turn.trace", "turn_id": ..., "summary": {...}, "timeline": [...]}

        `trace` collects the per-turn timeline and telemetry for this
        conversation; one is created if not given.
        """
        pipeline_start = time.perf_counter()

        def emit(event: dict):
            if on_event is not None:
                try:
                    on_event(event)
                except Exception:
                    pass

        trace = trace if trace is not None else SessionTrace()
        if trace.on_turn_trace is None:
            trace.on_turn_trace = lambda turn_trace: emit({"type": "turn.trace", **turn_trace})
        call = call if call is not None else Call()
        call._start(trace.session_id)

        # Reset state
        await self.vad.reset()
        turn_state = TurnState()
        stt_reset = asyncio.Event()
        # Callers can pass their own so they can trigger interruption from
        # outside the pipeline — e.g. the websocket layer, when a client
        # reports the user talking over the bot. The client is better placed
        # to detect that than we are: it can compare its mic level against
        # the audio it's currently playing, which we never see.
        barge_in = barge_in if barge_in is not None else BargeInState()

        # Fan the raw audio out to two independent consumers: the normal
        # STT/VAD chain below, and a barge-in watcher that keeps scanning
        # for real user speech even while that chain is blocked generating
        # a reply (it has to be a separate tap — the main chain doesn't
        # pull any further audio until the current turn's LLM/TTS call
        # returns, so it can't itself notice an interruption arriving).
        main_q: asyncio.Queue = asyncio.Queue()
        watch_q: asyncio.Queue = asyncio.Queue()
        mic_rate = self._mic_rate()
        if mic_rate != SPEECH_RATE:  # everything below works at 16 kHz
            audio_stream = _resampled(audio_stream, mic_rate)
        tee_task = asyncio.create_task(self._tee_audio(audio_stream, [main_q, watch_q], trace))
        watcher_task = asyncio.create_task(
            self._barge_in_watcher(self._drain(watch_q), barge_in, emit, trace)
        )

        stt_stream = llm_stream = tts_stream = None
        try:
            # Stage 1: VAD + STT Streaming
            stt_stream = self._stt_stage(
                self._drain(main_q), emit, turn_state, stt_reset, trace
            )

            # Stage 2: LLM Streaming (consumes STT partials)
            llm_stream = self._llm_stage(
                stt_stream, system_prompt, emit, turn_state, stt_reset, barge_in, trace, tools=tools,
                greeting=greeting, greeting_interruptible=greeting_interruptible, call=call,
                if_reply_fails=if_reply_fails, if_replies_keep_failing=if_replies_keep_failing,
            )

            # Stage 3: TTS Streaming (consumes LLM tokens)
            tts_stream = self._tts_stage(llm_stream, trace, barge_in)

            # Yield audio chunks
            async for audio_chunk in tts_stream:
                turn = trace.responding
                if turn is not None and "audio_first_sent" not in turn.marks:
                    turn.mark("audio_first_sent")
                    trace.event(
                        "audio.first_sent", turn=turn, stage="audio",
                        response_ms=turn.between_ms("turn_end_detected", "audio_first_sent"),
                        ttfa_ms=turn.between_ms("speech_end", "audio_first_sent") if trace.realtime_audio else None,
                    )
                yield audio_chunk
        except Exception as e:
            info = describe_error(e)
            turn = trace.responding or trace.listening
            if turn is not None:
                turn.add("errors")
            trace.event("pipeline.error", turn=turn, level="error", stage=info.stage or "pipeline", error=info)
            with contextlib.suppress(Exception):
                e.fusion_reported = True  # callers shouldn't log (or count) it again
            raise
        finally:
            # Last stage first. Closed now rather than when garbage collected, so a brain's own
            # cleanup runs the moment the app hangs up.
            for stage in (tts_stream, llm_stream, stt_stream):
                if stage is not None:
                    with contextlib.suppress(Exception):
                        await stage.aclose()
            tee_task.cancel()
            watcher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await tee_task
            with contextlib.suppress(asyncio.CancelledError):
                await watcher_task
            trace.finish()

        trace.event("pipeline.done", level="debug", stage="pipeline",
                    duration_ms=(time.perf_counter() - pipeline_start) * 1000,
                    turns=trace.turn_count)

    @staticmethod
    async def _tee_audio(source: AsyncIterator[bytes], queues: List[asyncio.Queue],
                         trace: Optional[SessionTrace] = None):
        """Fan one audio stream out to several queues so it can have more
        than one independent consumer (see `run_pipeline`). Also feeds the
        trace's audio clock with each chunk's arrival time."""
        try:
            async for chunk in source:
                if trace is not None:
                    trace.audio_received(len(chunk))
                for q in queues:
                    q.put_nowait(chunk)
        finally:
            for q in queues:
                q.put_nowait(None)  # sentinel: source ended

    @staticmethod
    async def _drain(q: asyncio.Queue) -> AsyncIterator[bytes]:
        while True:
            item = await q.get()
            if item is None:
                return
            yield item

    @staticmethod
    def _normalize_words(text: str) -> List[str]:
        """Lowercase, strip punctuation, split on whitespace — puts STT
        output and our own known LLM text on equal footing for comparison
        (STT never emits punctuation the same way twice; we don't want a
        stray comma to break an otherwise-exact word match)."""
        return words(text)

    @classmethod
    def _looks_like_self_echo(cls, candidate: str, bot_text: str, config) -> bool:
        """True if `candidate` (a freshly transcribed 'user' turn) is
        actually the bot's own recent speech bleeding back through the mic,
        rather than something the user said.

        Deliberately text-only, not audio-domain: we don't need to model an
        acoustic echo path at all, because we already know exactly what the
        bot said, with zero noise — unlike a real reference-signal problem,
        there's no delay estimation or adaptive filtering involved, just a
        string comparison. See TurnDetectionConfig.echo_min_match_words for
        why a short/coincidental overlap doesn't trip this.
        """
        if not candidate or not bot_text:
            return False
        cand_words = cls._normalize_words(candidate)
        bot_words = cls._normalize_words(bot_text)
        if not cand_words or not bot_words:
            return False
        match = difflib.SequenceMatcher(None, cand_words, bot_words, autojunk=False).find_longest_match(
            0, len(cand_words), 0, len(bot_words)
        )
        if match.size < config.echo_min_match_words:
            return False
        return (match.size / len(cand_words)) >= config.echo_containment_ratio

    @staticmethod
    def _audio_clock(trace: Optional[SessionTrace], sample_index: int) -> Optional[float]:
        """When the audio at `sample_index` arrived (time.monotonic), if audio arrives in real time.

        Measures what the caller did, unlike the time a stage got round to checking the audio,
        which lags behind whenever speech recognition is busy. None for audio sent faster than
        it plays (a file, a test), where arrival times say nothing about the speaker."""
        if trace is None or not trace.realtime_audio:
            return None
        return trace.arrival_time(sample_index)

    async def _vad_probabilities(self, model, frames: List[bytes], sample_rate: int) -> List[float]:
        """Speech probability per 32 ms frame, computed off the event loop.

        Silero runs well under a millisecond per frame on CPU, for
        every frame of every stream, twice (VAD filter and barge-in watcher).
        On the event loop that added up to stalls that froze audio input and
        interruptions for every conversation. A small dedicated pool keeps it
        from queueing behind STT, LLM and TTS work in the default executor.
        Frames of one stream go through in order, one awaited call at a time,
        so each stream's state is never used concurrently.
        """
        pool = self.__dict__.get("_vad_pool")
        if pool is None:
            pool = self.__dict__["_vad_pool"] = ThreadPoolExecutor(max_workers=4, thread_name_prefix="fusion-vad")

        def infer() -> List[float]:
            import numpy as np
            probs = []
            for frame in frames:
                audio_np = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
                probs.append(float(model(audio_np[None, :], sample_rate)))
            return probs

        return await asyncio.get_running_loop().run_in_executor(pool, infer)

    async def _load_vad_frame_model(self):
        """A frame-level Silero VAD model for ONE audio stream.

        Silero carries context from each frame into the next, so two streams
        must never share an instance. `_apply_vad` and `_barge_in_watcher`
        used to share one, and each then saw the other's frames as context —
        the STT side routinely lags the watcher while Whisper runs. Measured
        on the hello.wav fixture with a 40-frame lag, the longest detected
        speech run fell from 1152 ms to 704 ms: enough to miss the
        sustained-speech bar for a real interruption. So every caller gets
        its own stream. A model injected on `self.vad._frame_model` that
        keeps no per-stream state (tests inject plain functions) is returned
        as-is.

        The model itself is loaded once and shared: the ONNX graph takes each
        stream's state in and hands it back, so a stream is only a few small
        arrays and costs nothing to create (see fusion_runtime_core.vad.silero_onnx).
        """
        injected = getattr(self.vad, "_frame_model", None)
        if injected is not None and not hasattr(injected, "reset_states"):
            return injected

        template = self.__dict__.get("_vad_template")
        if template is None:
            lock = self.__dict__.setdefault("_vad_template_lock", asyncio.Lock())
            async with lock:
                template = self.__dict__.get("_vad_template")
                if template is None:
                    template = await self._load_vad_template()
                    if template is None:
                        return None
                    self.__dict__["_vad_template"] = template
        return template.stream()

    async def _load_vad_template(self):
        def load():
            import numpy as np

            from fusion_runtime_core.vad.silero_onnx import SileroOnnx

            model = SileroOnnx()
            warm = model.stream()
            for _ in range(3):  # the first calls are slow; pay for them once, here
                warm(np.zeros((1, 512), dtype=np.float32), 16000)
            return model

        t0 = time.perf_counter()
        try:
            model = await asyncio.get_running_loop().run_in_executor(None, load)
        except Exception as e:
            telemetry.emit(
                "model.load_failed", level="warning", stage="vad", error=describe_error(e, "vad"),
                runtime="silero", model="silero-vad",
                impact="no speech detection: turns end on a timer and interruptions don't work",
                hint="the voice detector ships inside fusion-runtime-core: reinstall it",
            )
            self.__dict__.setdefault("_degraded", {})["vad"] = (
                "not loaded: turns end on a timer and interruptions don't work (reinstall fusion-runtime-core)")
            return None
        telemetry.emit("model.loaded", stage="vad", duration_ms=(time.perf_counter() - t0) * 1000,
                       runtime="silero", model="silero-vad")
        return model

    async def _barge_in_watcher(
        self,
        audio_stream: AsyncIterator[bytes],
        barge_in: BargeInState,
        emit=None,
        trace: Optional[SessionTrace] = None,
    ):
        """Watches raw mic audio for genuine interruption, independent of
        whatever the main STT/LLM/TTS chain is doing.

        This is the piece that chain structurally can't do itself: once a
        turn starts generating, `_llm_stage` blocks inside the LLM/TTS call
        and doesn't pull the next STT result until that returns, so it
        can't notice new speech arriving mid-reply. This watcher taps the
        raw audio independently and, while `barge_in.speaking` is true,
        requires a sustained run of speech-probability frames (not a single
        blip) before declaring a real interruption — since our mic audio
        isn't guaranteed echo-free, a one-frame threshold would trigger on
        residual echo of the bot's own voice as readily as on a real user.
        """

        if not getattr(self.config.turn_detection, "interruptible", True):
            return  # Turns(interruptible=False): the agent always finishes; the caller is answered after
        model = await self._load_vad_frame_model()
        if model is None:
            return  # no VAD available — can't detect barge-in at all

        threshold = getattr(self.vad.config, "threshold", 0.5)
        sample_rate = getattr(self.vad, "sample_rate", 16000)
        chunk_samples = 512
        bytes_per_frame = chunk_samples * 2
        frame_ms = chunk_samples / sample_rate * 1000
        min_speech_ms = getattr(self.config.turn_detection, "barge_in_min_speech_ms", 300)

        buffer = bytearray()
        speech_run_ms = 0.0
        run_start_sample = 0
        samples_seen = 0
        async for chunk in audio_stream:
            buffer.extend(chunk)
            frames = []  # (frame, first sample index) that need a speech check
            while len(buffer) >= bytes_per_frame:
                frame = bytes(buffer[:bytes_per_frame])
                buffer = buffer[bytes_per_frame:]
                frames.append((frame, samples_seen))
                samples_seen += chunk_samples
            if not frames:
                continue

            if not barge_in.can_interrupt:
                speech_run_ms = 0.0
                continue  # nothing to interrupt right now (or it's protected: a greeting heard in full)
            watched = []
            for frame, frame_start_sample in frames:
                arrived = trace.arrival_time(frame_start_sample) if trace is not None else None
                if arrived is not None and barge_in.speaking_since is not None and arrived < barge_in.speaking_since:
                    speech_run_ms = 0.0  # backlog from before the bot spoke: the user's own turn, not an interruption
                    continue
                watched.append((frame, frame_start_sample))
            if not watched:
                continue
            probs = await self._vad_probabilities(model, [frame for frame, _ in watched], sample_rate)

            for prob, (_, frame_start_sample) in zip(probs, watched, strict=True):
                if not barge_in.can_interrupt:
                    break  # fired (or the reply ended) while these frames were being checked

                if prob >= threshold:
                    if speech_run_ms == 0.0:
                        run_start_sample = frame_start_sample
                    speech_run_ms += frame_ms
                    if speech_run_ms >= min_speech_ms:
                        # also stops re-firing until the next reply starts
                        barge_in.fire(speech_started_at=self._audio_clock(trace, run_start_sample))
                        if trace is not None:
                            turn = trace.responding
                            if turn is not None:
                                turn.mark("barge_in_fired")
                                turn.info["barge_in_speech_ms"] = speech_run_ms
                            trace.event("barge_in.fired", turn=turn, stage="barge_in",
                                        speech_over_bot_ms=round(speech_run_ms), needed_ms=min_speech_ms)
                        speech_run_ms = 0.0
                        if emit:
                            turn = trace.responding if trace is not None else None
                            emit({"type": "interrupted",
                                  "turn_id": turn.turn_id if turn is not None else barge_in.reply.turn_id,
                                  **({"heard": barge_in.reply.heard(barge_in.fired_at)} if barge_in.audio_tracked else {})})
                else:
                    if speech_run_ms >= min_speech_ms / 2 and trace is not None:
                        # Logged so a missed interruption leaves evidence: speech
                        # was heard over the bot, but broke off before the bar.
                        trace.event("barge_in.heard", turn=trace.responding, stage="barge_in",
                                    speech_over_bot_ms=round(speech_run_ms), needed_ms=min_speech_ms,
                                    hint="speech over the bot stopped before it counted as an interruption")
                    speech_run_ms = 0.0

    async def _stt_stage(
        self,
        audio_stream: AsyncIterator[bytes],
        emit=None,
        turn_state: Optional[TurnState] = None,
        stt_reset: Optional[asyncio.Event] = None,
        trace: Optional[SessionTrace] = None,
    ) -> AsyncIterator[PartialTranscript]:
        """VAD + STT with streaming partial results."""
        stt_config = getattr(self.config, "stt", None)
        stt_scheduler = self.scheduler("stt")
        session_id = trace.session_id if trace is not None else None

        # Callers' windows that arrive while the model is busy share its next call (see scheduler.batch)
        max_batch = getattr(getattr(self.stt, "capabilities", None), "max_batch", 1) or 1

        async def transcribe(pcm: bytes):
            request = STTRequest(audio=pcm, language=getattr(stt_config, "language", None), session_id=session_id)
            return raise_if_error(await stt_scheduler.batch(request, self.stt.transcribe, max_batch))

        # Apply VAD filter, then keep digital silence away from the recogniser whatever the VAD did
        vad_filtered = self._drop_digital_silence(self._apply_vad(audio_stream, turn_state, trace), trace)
        detector = self.__dict__.get("turn_detector")
        if turn_state is not None and getattr(detector, "uses_audio", False):
            vad_filtered = self._keep_turn_audio(vad_filtered, turn_state)

        def note(result: PartialTranscript) -> None:
            if turn_state is not None:
                turn_state.transcript_error = None  # it covers the whole turn, so nothing is missing now
            if result.text and trace is not None:
                turn = trace.listening_turn()
                turn.add("stt_windows")
                turn.add("stt_transcribe_ms", result.latency_ms or 0.0)
                if "stt_first_partial" not in turn.marks:
                    turn.mark("stt_first_partial")
                    trace.event("stt.first_partial", turn=turn, stage="stt", duration_ms=result.latency_ms,
                                **telemetry.content(result.text))
                else:
                    trace.event("stt.partial", turn=turn, level="debug", stage="stt", duration_ms=result.latency_ms,
                                **telemetry.content(result.text))
                turn.mark("stt_last_partial", overwrite=True)
            if result.text:
                if emit:
                    # Always partial: the one "is_final" transcript event for a turn is sent by
                    # _llm_stage once turn detection has decided the turn is over.
                    emit({"type": "transcript", "text": result.text, "is_final": False})

        def request_failed(e: Exception) -> None:
            """One failed request isn't the end of the call: the turn's audio is kept, and transcribed
            again on the next pass. Whether its words were lost is decided when the turn ends."""
            e = tag_stage(e, "stt")
            if turn_state is None:
                raise e  # nothing decides turns, so there's nobody to tell
            turn_state.transcript_error = e
            if trace is not None:
                trace.event("stt.request_failed", turn=trace.listening_turn(), level="warning", stage="stt",
                            error=describe_error(e, "stt"),
                            hint="the audio is kept, and transcribed again on the next pass")

        # Re-transcribe the turn so far as speech arrives (see engine/streaming.py). Turn
        # detection reaches the transcriber through turn_state, to transcribe the last
        # words during a pause and to start the next turn.
        if getattr(getattr(self.stt, "capabilities", None), "streaming_input", False):
            # The model listens as they talk: each piece of audio goes to it once
            language = getattr(stt_config, "language", None)
            transcriber = LiveTranscriber(lambda: self.stt.open_stream(language=language, session_id=session_id))
        else:
            transcriber = TurnTranscriber(transcribe, pace=self.__dict__.get("transcribe_pace"))
        if turn_state is not None:
            async def finalize():
                try:
                    result = await transcriber.finalize()
                except Exception as e:
                    request_failed(e)
                    raise
                if result is not None:
                    note(result)
                return result

            turn_state.finalize_transcript = finalize
            turn_state.start_next_turn = transcriber.reset
            turn_state.next_transcript_s = transcriber.due_s
        stream = transcriber.stream(vad_filtered, reset_signal=stt_reset, on_failure=request_failed)
        async with contextlib.aclosing(stream):  # a live connection ends with the call
            while True:
                try:
                    result = await stream.__anext__()
                except StopAsyncIteration:
                    break
                except Exception as e:
                    raise tag_stage(e, "stt")
                note(result)
                yield result

    @staticmethod
    async def _drop_digital_silence(chunks: AsyncIterator[bytes], trace: Optional[SessionTrace] = None
                                    ) -> AsyncIterator[bytes]:
        """Never hand speech-to-text audio that is exactly zero.

        A muted mic or a dead connection sends digital silence, and recognisers can write fluent
        sentences from it: in Asif Ali's vendor benchmark one did on 15 of 15 probes, and on 0 of 4 of
        real room tone. The VAD normally keeps zeros away, but when it fails to load every chunk passes
        through. Room tone, however quiet, isn't exactly zero, so this drops nothing a person said.
        """
        dropped = 0
        async for chunk in chunks:
            if chunk and chunk.count(0) == len(chunk):  # every byte zero: every sample is 0
                dropped += 1
                if trace is not None:
                    turn = trace.listening_turn() if trace.listening is not None else None
                    if turn is not None:
                        turn.add("stt_zero_chunks_dropped")
                    if dropped == 1:
                        trace.event("stt.digital_silence_dropped", turn=turn, level="debug", stage="stt",
                                    bytes=len(chunk),
                                    hint="exact-zero audio (a muted mic or dead connection) isn't transcribed")
                continue
            yield chunk

    async def _keep_turn_audio(self, chunks: AsyncIterator[bytes], turn_state: TurnState) -> AsyncIterator[bytes]:
        """Keep the latest seconds of this turn's speech for a turn detector that uses audio."""
        limit = int(self.config.turn_detection.detector_audio_s * 16000) * 2
        async for chunk in chunks:
            turn_state.speech_audio.extend(chunk)
            if len(turn_state.speech_audio) > limit:
                del turn_state.speech_audio[:len(turn_state.speech_audio) - limit]
            yield chunk

    async def _apply_vad(
        self,
        audio_stream: AsyncIterator[bytes],
        turn_state: Optional[TurnState] = None,
        trace: Optional[SessionTrace] = None,
    ) -> AsyncIterator[bytes]:
        """Filter audio through VAD, only forward speech.

        Uses frame-level Silero VAD (512-sample chunks = 32ms) to decide
        per-frame speech probability; speech frames pass through, silence
        is dropped. Keeps STT from wasting cycles on non-speech.

        Also accumulates real trailing-silence duration into `turn_state`
        (when provided) so turn detection can require an actual pause
        instead of trusting the STT's own per-window punctuation alone.
        """

        model = await self._load_vad_frame_model()
        if model is None:
            # VAD unavailable → pass everything through. Leave
            # turn_state.vad_active False so turn detection knows not
            # to gate on silence it has no way of measuring.
            async for chunk in audio_stream:
                yield chunk
            return

        threshold = getattr(self.vad.config, "threshold", 0.5)
        sample_rate = getattr(self.vad, "sample_rate", 16000)
        if trace is not None:
            trace.detector_running()
        chunk_samples = 512  # Silero's expected frame size at 16kHz
        bytes_per_frame = chunk_samples * 2
        frame_ms = chunk_samples / sample_rate * 1000

        # Speech segment tracking for the timeline, on the audio clock (sample
        # position), so queueing behind STT doesn't distort when speech happened.
        vad_config = getattr(self.config, "vad", None)
        segment_end_silence_ms = getattr(vad_config, "min_silence_ms", 100)
        samples_seen = 0
        speaking = False
        segment_start_sample = 0
        silence_start_sample = 0

        # The frames just before speech starts, sent ahead of it (VADConfig.pre_roll_ms). Only
        # frames since the last speech frame, so what's sent is the audio right before the onset
        pre_roll_frames = int(getattr(vad_config, "pre_roll_ms", 0) // frame_ms) if vad_config is not None else 0
        before_speech: deque = deque(maxlen=max(pre_roll_frames, 1))

        buffer = bytearray()
        async for chunk in audio_stream:
            buffer.extend(chunk)
            frames = []
            while len(buffer) >= bytes_per_frame:
                frames.append(bytes(buffer[:bytes_per_frame]))
                buffer = buffer[bytes_per_frame:]
            if not frames:
                continue
            probs = await self._vad_probabilities(model, frames, sample_rate)

            for frame, prob in zip(frames, probs, strict=True):
                frame_start_sample = samples_seen
                samples_seen += chunk_samples
                if trace is not None:
                    if prob >= threshold:
                        if not speaking:
                            speaking = True
                            segment_start_sample = frame_start_sample
                            turn = trace.listening_turn()
                            turn.add("speech_segments")
                            first = "speech_start" not in turn.marks
                            turn.mark("speech_start", at_mono=trace.arrival_time(frame_start_sample))
                            trace.event("vad.speech_start", turn=turn, stage="vad",
                                        level="info" if first else "debug", probability=round(prob, 2),
                                        audio_offset_ms=round(frame_start_sample / sample_rate * 1000))
                        silence_start_sample = samples_seen
                    elif speaking and (samples_seen - silence_start_sample) / sample_rate * 1000 >= segment_end_silence_ms:
                        speaking = False
                        turn = trace.listening_turn()
                        turn.mark("speech_end", at_mono=trace.arrival_time(silence_start_sample), overwrite=True)
                        turn.add("speech_audio_ms", (silence_start_sample - segment_start_sample) / sample_rate * 1000)
                        trace.event("vad.speech_end", turn=turn, stage="vad", level="debug",
                                    segment_ms=round((silence_start_sample - segment_start_sample) / sample_rate * 1000),
                                    audio_offset_ms=round(silence_start_sample / sample_rate * 1000))

                if turn_state is not None:
                    turn_state.vad_active = True
                    if prob >= threshold:
                        turn_state.silence_ms = 0.0
                        turn_state.heard_speech = True
                        turn_state.speech_ms += frame_ms
                        turn_state.speech_ended_at = self._audio_clock(trace, samples_seen)
                    else:
                        turn_state.silence_ms += frame_ms

                if prob >= threshold:
                    if trace is not None:
                        trace.speech_heard(chunk_samples / sample_rate,
                                           at_mono=trace.arrival_time(frame_start_sample))
                    while before_speech:
                        yield before_speech.popleft()
                    yield frame
                elif pre_roll_frames:
                    before_speech.append(frame)

        if trace is not None and speaking:
            # Audio ended mid-speech (a file, or the client hung up while talking): close the segment.
            turn = trace.listening_turn()
            turn.mark("speech_end", at_mono=trace.arrival_time(samples_seen), overwrite=True)
            turn.add("speech_audio_ms", (samples_seen - segment_start_sample) / sample_rate * 1000)
            trace.event("vad.speech_end", turn=turn, stage="vad", level="debug", reason="audio_ended",
                        segment_ms=round((samples_seen - segment_start_sample) / sample_rate * 1000))

    async def _llm_stage(
        self,
        stt_stream: AsyncIterator[PartialTranscript],
        system_prompt: str,
        emit=None,
        turn_state: Optional[TurnState] = None,
        stt_reset: Optional[asyncio.Event] = None,
        barge_in: Optional[BargeInState] = None,
        trace: Optional[SessionTrace] = None,
        conversation: Optional[Conversation] = None,
        tools: Sequence[Tool] = (),
        greeting: Optional[str] = None,
        greeting_interruptible: bool = True,
        call: Optional[Call] = None,
        if_reply_fails: Optional[str] = None,
        if_replies_keep_failing: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """LLM streaming, gated by real (forward-measured) silence rather
        than reacting only when new STT text happens to arrive.

        Turn-completion used to be decided the instant a new STT result
        showed up: check accumulated silence *right then*. But STT only
        emits a new result once new speech has accumulated — VAD drops
        silence before it ever reaches STT — so that silence reading was
        always "the pause *before* this new speech started", never "the
        pause *after* the user actually stopped talking". Any ordinary
        mid-sentence breath satisfied it just as well as a real pause,
        cutting turns off before they were finished.

        Fix: an independent watcher polls `turn_state.silence_ms`
        continuously (not just when stt_stream happens to produce
        something) and fires the instant *forward* silence crosses the
        threshold, against whatever's been transcribed so far. A second,
        lightweight task keeps that transcript current by draining
        `stt_stream` concurrently, so consuming one never blocks the other
        the way a single sequential loop would.
        """
        if conversation is None:
            llm_config = getattr(self.config, "llm", None)
            conversation = Conversation.for_context(
                system_prompt, getattr(llm_config, "n_ctx", None), getattr(llm_config, "max_tokens", None))
        if call is None:
            call = Call()
            call._start(trace.session_id if trace is not None else None)
        if call._earlier is not None:
            conversation.carry_on(call._earlier, greeting)
        call._conversation = conversation
        llm_scheduler = self.scheduler("llm")
        tool_specs = tuple(t.spec for t in tools)
        tools_by_name = {t.name: t for t in tools}
        first_token = True
        response_buffer = ""
        # The bot's own most recently spoken text (partial, if it was cut
        # off mid-reply) — kept around purely so a fresh "user" transcript
        # can be checked against it before we act on it. See
        # `_looks_like_self_echo` and TurnDetectionConfig.echo_min_match_words.
        last_bot_text = ""
        pending_transcript = ""
        turn_ready = asyncio.Event()
        acknowledge_ready = asyncio.Event()  # a wait rule's acknowledgement is ready to be said
        turn_config = self.config.turn_detection
        detector = self.__dict__.get("turn_detector")
        detector_name = self._turn_detector_name()
        ask_detector = detector is not None and getattr(detector, "refines_wait", True)
        # The detector's latest answer, and the transcript (plus audio length) it was about
        prediction = {"key": None, "p": None, "ms": None}
        predict_task: Optional[asyncio.Task] = None
        detector_failed = False
        last_stt_activity = time.monotonic()
        last_turn_started: Optional[float] = None
        last_turn_id: Optional[str] = None  # the turn the latest reply was for
        last_turn_speech_end: Optional[float] = None  # when the caller stopped speaking in that turn
        last_turn_wait_s = 0.0  # how much of their pause after it had passed when the turn ended
        failed_turns = 0  # in a row: one failed turn doesn't end the conversation, a run of them does
        just_failed = False  # a turn failed, and the caller hasn't been told (see after_failure)
        giving_up: Optional[Exception] = None  # the failure that ends the conversation, once that's been said
        said_goodbye = False  # the agent's last reply ended the call, but the caller spoke, so it went on
        # The last reply recorded whole, with its audio record: if the user cuts in while it's still
        # playing, the history keeps only what they heard of it (revised when the next turn starts)
        recorded_reply = None
        # The exchange the latest turn stored (None if it stored nothing): what a resumed turn
        # takes back. Not just the newest one: a reply nobody heard leaves no turn behind, and the
        # newest is then an older exchange the user didn't carry on from.
        last_stored_turn = None
        round_text_now = ""  # the current tool round's words, for heard_so_far without a speech stage
        turn_numbers = itertools.count(1)  # turn ids when there is no trace to number them

        heard_language: Optional[str] = None  # what STT detected most recently (when not fixed in config)

        def turn_language() -> Optional[str]:
            return getattr(getattr(self.config, "stt", None), "language", None) or heard_language

        pending_audio_bytes = 0  # how much of the turn's audio pending_transcript covers

        def take_transcript(result) -> None:
            """Use a transcript unless one covering more of the turn is already in hand."""
            nonlocal pending_transcript, pending_audio_bytes, last_stt_activity
            covers = getattr(result, "audio_bytes", 0)
            if result.text and (covers >= pending_audio_bytes or not covers):
                pending_transcript = result.text
                pending_audio_bytes = covers
                last_stt_activity = time.monotonic()

        async def accumulate_stt():
            nonlocal pending_transcript, last_stt_activity, heard_language
            async for stt_result in stt_stream:
                if stt_result.language:
                    heard_language = stt_result.language
                if stt_result.text and getattr(stt_result, "audio_bytes", 0):
                    take_transcript(stt_result)
                elif stt_result.text:
                    # Replace, don't append — each STTResult restates the
                    # whole turn so far (see STTResult's docstring), so
                    # appending would stack overlapping re-transcriptions
                    # of the same speech on top of each other.
                    pending_transcript = stt_result.text
                    last_stt_activity = time.monotonic()

        def prediction_key(text: str):
            audio_len = len(turn_state.speech_audio) if turn_state is not None and detector.uses_audio else 0
            return (text, audio_len)

        async def predict(text: str, key) -> None:
            nonlocal detector_failed
            history = ([m for m in conversation.messages_for("")[1:-1] if m.role in ("user", "assistant") and m.content]
                       if detector.uses_history else ())
            request = TurnRequest(
                transcript=text,
                history=tuple(history[-turn_config.detector_history_messages:]) if history else (),
                audio=bytes(turn_state.speech_audio) if detector.uses_audio and turn_state is not None else None,
                silence_ms=turn_state.silence_ms if turn_state is not None else 0.0,
                session_id=trace.session_id if trace is not None else None,
                language=turn_language(),
            )
            started = time.perf_counter()
            try:
                async with self.scheduler("turn").slot(request):
                    result = await detector.predict(request)
                p = min(1.0, max(0.0, float(result.end_of_turn)))
                prediction.update(key=key, p=p, ms=(time.perf_counter() - started) * 1000)
            except (asyncio.CancelledError, Cancelled):
                raise
            except Exception as e:
                prediction.update(key=key, p=None, ms=None)
                if not detector_failed:  # once per call: the default wait keeps working meanwhile
                    detector_failed = True
                    telemetry.emit("turn.detector_failed", level="warning", stage="turn",
                                   error=describe_error(e, "turn"), detector=detector_name,
                                   impact=f"turns end after the default {turn_config.min_silence_ms} ms pause")

        rules = self.__dict__.get("wait_rules")
        if rules is None:
            rules = default_wait_rules(turn_config)
        rule_answer = {"key": None, "answer": None}
        failed_rules: set = set()
        # This turn's acknowledgements: the words they were for, the one waiting to be said, whether
        # one is being said, and when the last one finished playing (time.monotonic)
        ack = {"for": "", "pending": None, "speaking": False, "ended_at": None}

        def rule_wait(text: str):
            """(Wait, rule name) from the wait rules for these words, or None. The longest wait wins."""
            key = (text, ack["for"])
            if rule_answer["key"] == key:
                return rule_answer["answer"]
            best = None
            for rule in rules:
                name = getattr(rule, "name", None) or type(rule).__name__
                try:
                    answer = check_wait(rule.wait(text, acknowledged=ack["for"], language=turn_language()))
                except Exception as e:
                    if name not in failed_rules:  # once per call: the other waits keep working
                        failed_rules.add(name)
                        telemetry.emit("turn.wait_rule_failed", level="warning", stage="turn", rule=name,
                                       error=describe_error(e, "turn"),
                                       impact="this rule is skipped; the usual wait applies")
                    continue
                if answer is not None and (best is None or answer.ms > best[0].ms):
                    best = (answer, name)
            rule_answer.update(key=key, answer=best)
            return best

        def wait_ms(text: str):
            """How much silence ends the turn: (ms, the detector's probability, the wait rule's answer
            and name). A turn detector's answer comes first; then the wait rules; then the default."""
            p = prediction["p"] if ask_detector and prediction["key"] is not None and prediction["key"][0] == text else None
            if p is None:
                ruled = rule_wait(text) if rules else None
                if ruled is not None:
                    # Rules only lengthen the wait: with Turns(wait_ms=1500), a number still gets 1.5 s
                    return max(ruled[0].ms, turn_config.min_silence_ms), None, ruled[0], ruled[1]
                return turn_config.min_silence_ms, None, None, None
            if p >= turn_config.likely_threshold:
                return turn_config.min_confident_silence_ms, p, None, None
            if p < turn_config.unlikely_threshold:
                return turn_config.max_silence_ms, p, None, None
            return turn_config.min_silence_ms, p, None, None

        def caller_pause_ms(measured_ms: float) -> float:
            """A pause, counted from when the last acknowledgement finished playing, if that's later."""
            if ack["speaking"] or ack["pending"] is not None:
                return 0.0  # the caller is listening to it
            if ack["ended_at"] is not None:
                return min(measured_ms, max(0.0, (time.monotonic() - ack["ended_at"]) * 1000))
            return measured_ms

        def record_turn_end(reason: str, threshold_ms: float, text: str, p=None, rule=None, **measured) -> None:
            if trace is None:
                return
            turn = trace.listening_turn()
            if not turn.awaiting_turn_end():
                return
            turn.mark("turn_end_detected", overwrite=True)
            turn.info["turn_end_reason"] = reason
            if p is not None:
                turn.info["end_of_turn_probability"] = round(p, 3)
            trace.event(
                "turn.end_detected", turn=turn, stage="turn", reason=reason, detector=detector_name,
                end_of_turn_probability=round(p, 3) if p is not None else None,
                prediction_ms=round(prediction["ms"], 1) if p is not None and prediction["ms"] is not None else None,
                threshold_ms=threshold_ms, wait_rule=rule,
                wait_ms=turn.between_ms("speech_end", "turn_end_detected") if trace.realtime_audio else None,
                speech_ms=turn.between_ms("speech_start", "speech_end"),
                **{k: round(v) for k, v in measured.items()},
            )

        finalize_task: Optional[asyncio.Task] = None
        words_failed: Optional[Exception] = None  # the turn is over, but its words couldn't be transcribed
        paused_for_ms: Optional[float] = None  # the caller's pause when it ended the turn (None: it hasn't)

        async def last_words_transcribed() -> None:
            """Wait for the words said since the last partial transcript, if any are being transcribed."""
            nonlocal finalize_task
            finalize = getattr(turn_state, "finalize_transcript", None)
            if finalize is None:
                return
            if finalize_task is None:
                finalize_task = asyncio.create_task(finalize())
            try:
                result = await asyncio.shield(finalize_task)
            except Exception:
                finalize_task = None
                raise
            finalize_task = None
            if result is not None:
                take_transcript(result)

        async def last_words_error() -> Optional[Exception]:
            """last_words_transcribed(), with a failure returned: raised here, it would end this watcher,
            and no turn would ever end again."""
            try:
                await last_words_transcribed()
            except Exception as e:
                return e
            return None

        async def watch_for_turn_end():
            nonlocal predict_task, finalize_task, words_failed, paused_for_ms
            finalized_this_pause = False
            try:
                while True:
                    await asyncio.sleep(0.05)
                    paused_ms = turn_state.silence_ms if turn_state is not None and turn_state.vad_active else 0.0
                    if paused_ms == 0:
                        finalized_this_pause = False
                        paused_for_ms = None
                        if words_failed is not None and turn_state.vad_active:
                            # They carried on before it was reported: it's transcribed again at the next pause
                            words_failed = None
                            turn_ready.clear()
                    if words_failed is not None:
                        continue  # reported once the reply being said lets go
                    if finalize_task is not None and finalize_task.done():
                        await last_words_error()  # collect it; one that failed is tried again to end the turn
                    elif (finalize_task is None and not finalized_this_pause and paused_ms >= FINALIZE_AFTER_SILENCE_MS
                          and getattr(turn_state, "finalize_transcript", None) is not None):
                        finalized_this_pause = True
                        # The user paused: transcribe their last words now, so the transcript is
                        # complete by the time the pause is long enough to end the turn.
                        finalize_task = asyncio.create_task(turn_state.finalize_transcript())
                    text = pending_transcript.strip()
                    if not text:
                        # With no way to transcribe the last words on demand, words still on their
                        # way from the STT would look like none: give them the fallback's grace too
                        can_finalize = getattr(turn_state, "finalize_transcript", None) is not None
                        drop_after = turn_config.min_silence_ms + (0 if can_finalize else 1500)
                        if (paused_ms >= drop_after and getattr(turn_state, "heard_speech", False)
                                and finalize_task is None):
                            error = await last_words_error()
                            if turn_state.silence_ms >= drop_after:
                                if error is not None:
                                    words_failed = error
                                    turn_ready.set()
                                elif not pending_transcript.strip():
                                    drop_wordless_turn(turn_state.silence_ms)
                        elif turn_state is not None and not turn_state.vad_active:
                            # No voice detector, so no pause to wait for: say so now, or it's never said
                            words_failed = getattr(turn_state, "transcript_error", None)
                            if words_failed is not None:
                                turn_ready.set()
                        continue

                    if ask_detector:
                        # Ask again when the words change; audio-based detectors also
                        # when the user pauses with more speech than last time.
                        key, last = prediction_key(text), prediction["key"]
                        if last is None or last[0] != text:
                            stale = True
                        else:
                            paused = turn_state is not None and turn_state.silence_ms > 0
                            stale = detector.uses_audio and paused and key[1] > last[1]
                        if stale and (predict_task is None or predict_task.done()):
                            predict_task = asyncio.create_task(predict(text, key))

                    threshold, p, ruled, rule_name = wait_ms(text)
                    vad_ok = turn_state is not None and turn_state.vad_active
                    if (vad_ok and ruled is not None and ruled.acknowledge and ack["for"] != text
                            and ack["pending"] is None and not ack["speaking"]
                            and caller_pause_ms(turn_state.silence_ms) >= ruled.acknowledge_after_ms):
                        # Said while the turn stays open ("Mm-hm.", or the digits read back)
                        ack.update(pending=(ruled.acknowledge, rule_name), **{"for": text})
                        acknowledge_ready.set()
                        continue
                    if vad_ok and caller_pause_ms(turn_state.silence_ms) >= threshold:
                        if paused_for_ms is None:
                            paused_for_ms = turn_state.silence_ms
                        error = await last_words_error()
                        if caller_pause_ms(turn_state.silence_ms) < threshold:
                            continue  # they started talking again while the last words were transcribed
                        if error is not None:
                            words_failed = error
                            turn_ready.set()
                            continue
                        text = pending_transcript.strip()
                        record_turn_end("silence", threshold, text, p, rule_name,
                                        silence_ms=caller_pause_ms(turn_state.silence_ms))
                        turn_ready.set()
                        continue

                    # Fallback: elapsed wall-clock time since the last newly
                    # recognized word, independent of VAD. Without this, VAD
                    # being unavailable (e.g. failing to load — this exact
                    # failure mode silently broke a prior session's turn
                    # detection entirely) or just never reporting true silence
                    # in a noisy room would wait on a threshold that can never
                    # be reached and hang forever. When VAD *is* active this
                    # only acts as a distant safety net (extra grace period on
                    # top of the normal threshold), since VAD is the fast,
                    # accurate signal in that case.
                    idle_ms = caller_pause_ms((time.monotonic() - last_stt_activity) * 1000)
                    idle_ceiling = threshold if not vad_ok else threshold + 1500
                    due = getattr(turn_state, "next_transcript_s", None)
                    if due is not None:  # a slow model's next words are further apart: that isn't silence
                        idle_ceiling += max(0.0, due() * 1000 - 1500)
                    if idle_ms >= idle_ceiling:
                        words_failed = await last_words_error()
                        if words_failed is not None:
                            turn_ready.set()
                            continue
                        if pending_transcript.strip() != text:
                            continue  # there were new words after all: they're still talking
                        record_turn_end("no_new_words" if vad_ok else "no_vad_idle", threshold,
                                        pending_transcript.strip(), p, rule_name, idle_ms=idle_ms)
                        turn_ready.set()
            finally:
                for task in (predict_task, finalize_task):
                    if task is not None and not task.done():
                        task.cancel()
                    elif task is not None and not task.cancelled():
                        task.exception()  # retrieved, so it isn't reported as never retrieved

        def start_next_turn() -> None:
            """This turn's words are taken: anything heard from now on belongs to the next turn."""
            nonlocal pending_audio_bytes
            pending_audio_bytes = 0
            ack.update(pending=None, ended_at=None, **{"for": ""})
            acknowledge_ready.clear()
            if turn_state is not None:
                turn_state.speech_audio.clear()
                turn_state.heard_speech = False
                turn_state.speech_ms = 0.0
                turn_state.transcript_error = None
                if turn_state.start_next_turn is not None:
                    turn_state.start_next_turn()

        def drop_wordless_turn(paused_ms: float) -> None:
            """The voice detector heard something (a cough, a door, a TV), the caller paused, and
            no words came of it. Left open, that turn swallowed every later sound: the call's
            turn limit counted all of it as one turn of speech and ended the call after 60 s
            of noise (pod, 3 Nov), and the noise stayed in what was sent to be transcribed."""
            if trace is not None:
                turn = trace.listening_turn()
                trace.event("turn.no_words", turn=turn, level="debug", stage="turn", paused_ms=round(paused_ms),
                            speech_ms=round(turn.counts.get("speech_audio_ms", 0)),
                            hint="sound without words, so nothing to answer; the next sound starts a new turn")
                trace.end_turn(turn, "no_words")
            if stt_reset is not None:
                stt_reset.set()
            start_next_turn()

        def resume_previous_turn() -> Optional[str]:
            """If the user cut off the last reply right after their turn ended, they weren't done:
            fold that turn into this one instead of answering it separately. Returns the turn id
            it replaces: the brain was already asked about it, and may have acted on it.

            "Right after" is the caller's own pause: from when they stopped speaking to when they
            started again, both on the audio's arrival clock, less the part of it that ended the
            turn. Until then the agent was still waiting, so with a long wait (1.5 s, or a number
            being read out) that part alone used the whole window up. It used to be measured from when the
            agent started on the reply to when the cut-in counted, which adds the wait before
            answering, the speech it takes to count as a cut-in and any lag in checking it: on
            13 Dec a 0.75 s pause in "one zero ... four three" measured 1.5 s, and the order number
            was answered in two halves. That measure is still used when the audio clock is unknown."""
            window_s = turn_config.resume_window_ms / 1000
            fired_at = getattr(barge_in, "fired_at", None)
            if not window_s or last_turn_started is None or fired_at is None or fired_at < last_turn_started:
                return None
            gap_s = fired_at - last_turn_started
            started_again = getattr(barge_in, "speech_started_at", None)
            pause_s = (max(0.0, started_again - last_turn_speech_end - last_turn_wait_s)
                       if started_again is not None and last_turn_speech_end is not None else None)
            if (pause_s if pause_s is not None else gap_s) > window_s:
                return None
            retracted = conversation.retract_turn(last_stored_turn)
            if retracted is None and not conversation.has_carried_text:
                return None
            if trace is not None:
                trace.event("turn.resumed", turn=trace.listening_turn(), stage="turn", gap_ms=round(gap_s * 1000),
                            pause_ms=round(pause_s * 1000) if pause_s is not None else None,
                            window_ms=turn_config.resume_window_ms,
                            hint="the user kept talking right after a pause, so both parts are answered as one turn")
            if emit:
                emit({"type": "turn_resumed", "replaces": last_turn_id})
            return last_turn_id

        def heard_so_far(round: Optional[int] = None) -> str:
            """What the user heard of the reply being said now, by the moment they cut in.

            Without a speech stage recording the audio, all that was written (the last round's
            words after tool calls), as there's no knowing."""
            if barge_in is None or not barge_in.audio_tracked:
                return (round_text_now if round is not None else response_buffer).strip()
            return barge_in.reply.heard(barge_in.fired_at if barge_in.fired else None, round)

        def revise_cut_off_reply() -> None:
            """A reply recorded whole, then talked over while it still played: keep what was heard."""
            nonlocal recorded_reply
            if recorded_reply is None:
                return
            stored, spoken = recorded_reply
            recorded_reply = None
            if barge_in is not None and barge_in.audio_tracked and barge_in.reply is spoken and barge_in.fired:
                conversation.revise_reply(stored, spoken.heard(barge_in.fired_at, spoken.round if spoken.round else None))

        async def process_turn(transcript: str) -> AsyncIterator[str]:
            nonlocal first_token, response_buffer, last_bot_text, last_turn_started, last_turn_id, recorded_reply
            nonlocal round_text_now, last_stored_turn, last_turn_speech_end, last_turn_wait_s
            revise_cut_off_reply()
            replaces = resume_previous_turn()
            # When the caller stopped speaking this turn: the next turn's pause is measured from it
            last_turn_speech_end = turn_state.speech_ended_at if turn_state is not None else None
            last_turn_wait_s = (paused_for_ms or 0.0) / 1000
            last_stored_turn = None
            if replaces is None and conversation.has_carried_text:
                # The last turn was cut off before the brain said anything (it was thinking), so
                # its words join this one: that turn is replaced too, however long ago it was.
                replaces = last_turn_id
            last_turn_started = time.monotonic()
            turn = None
            if trace is not None:
                record_turn_end("audio_ended", 0, transcript)  # only if no turn end was recorded since speech
                turn = trace.start_responding()
                turn.info["language"] = turn_language()
                trace.event("stt.final", turn=turn, stage="stt", language=turn_language(), **telemetry.content(transcript))
            if emit:
                # The one authoritative "is_final" transcript event for
                # this turn — every event out of _stt_stage was a partial.
                emit({"type": "transcript", "text": transcript, "is_final": True})
            if stt_reset is not None:
                # Drop the STT's rolling window now that this turn is
                # done, so the next turn's transcript doesn't re-include
                # (and duplicate) speech we've already acted on.
                stt_reset.set()
            start_next_turn()
            turn_id = turn.turn_id if turn is not None else f"t{next(turn_numbers)}"
            last_turn_id = turn_id

            messages = conversation.messages_for(transcript)

            if barge_in is not None:
                barge_in.mark_speaking()
                barge_in.reply.turn_id = turn_id
            spoken_reply = barge_in.reply if barge_in is not None else None

            def check_speech() -> None:
                """The speech stage couldn't say this reply: the turn fails, as when the brain does."""
                if spoken_reply is not None and spoken_reply.failed is not None and not barge_in.fired:
                    raise spoken_reply.failed

            llm_config = getattr(self.config, "llm", None)
            resolved = self.__dict__.get("resolved_models", {}).get("llm")
            llm_labels = {
                # Resolved by fusion-runtime, else what the runtime itself says it is (a BrainLLM is
                # "brain"), else the config's provider
                "runtime": resolved.spec.runtime if resolved else (
                    getattr(getattr(self.llm, "spec", None), "runtime", None)
                    or getattr(getattr(llm_config, "provider", None), "value", None)),
                "model": _model_label(resolved) if resolved else getattr(llm_config, "model", None),
            }
            if turn is not None:
                turn.mark("llm_request")
                server_state = self.__dict__.get("llm_server_state")  # set when the LLM is on vLLM/SGLang
                trace.event("llm.request", turn=turn, stage="llm", messages=len(messages),
                            history_turns=conversation.turns, **llm_labels,
                            **(server_state() if server_state else {}), **telemetry.content(transcript, "prompt"))
            finish_reason = None
            # tokens/s is only meaningful when the model decodes while we wait (see Capabilities)
            measure_decode = getattr(getattr(self.llm, "capabilities", None), "decodes_on_demand", True)
            max_tool_rounds = max(0, int(getattr(llm_config, "max_tool_rounds", 4)))
            steps: List[Message] = []  # tool calls this turn with their results, kept in the history
            answer_dropped = False  # cut in on after a lookup finished: no answer was spoken
            round_text = ""
            final_sent = False  # one final "response" event per turn, even when it's cut off afterwards

            # One round per model reply. A reply that asks for tools gets them run and the results
            # sent back, and the model answers again; the last round is offered no tools, so the
            # caller always hears an answer instead of a loop of calls.
            try:
                for tool_round in range(max_tool_rounds + 1):
                    # Once a tool has ended the call, only the goodbye is left to say
                    offered = tool_specs if tool_round < max_tool_rounds and not call.ending else ()
                    round_text = round_text_now = ""
                    tool_calls: tuple = ()
                    # A new turn has nothing buffered to play, so it's due now. Playback-aware
                    # scheduling will move this deadline as the call's unplayed audio changes.
                    request = LLMRequest(
                        messages=messages,
                        max_tokens=getattr(llm_config, "max_tokens", 512),
                        temperature=getattr(llm_config, "temperature", 0.7),
                        top_p=getattr(llm_config, "top_p", 0.9),
                        session_id=trace.session_id if trace is not None else None,
                        deadline=time.monotonic(),
                        language=turn_language(),
                        tools=offered,
                        turn_id=turn_id,
                        replaces_turn=replaces,
                        call=call,
                    )
                    async with llm_scheduler.slot(request) as slot:
                        if turn is not None:
                            turn.add("llm_queue_ms", slot.wait_ms)
                            if slot.queued_ahead:
                                trace.event("llm.queued", turn=turn, stage="llm", duration_ms=slot.wait_ms,
                                            queued_ahead=slot.queued_ahead)
                        # The reply is read by one task of its own, a piece at a time as this loop
                        # asks: so an interruption can stop a brain that is thinking (or running a
                        # tool) without waiting for its next word, while everything the brain holds
                        # across its pieces (a time limit, a task group) stays in that one task.
                        stream = _Reader(self.llm.generate(request))
                        stop_wait = (asyncio.ensure_future(barge_in.interrupted.wait())
                                     if barge_in is not None else None)
                        try:
                            while True:
                                waited_from = time.monotonic()
                                llm_result = None
                                try:
                                    piece = stream.next()
                                    waits = {piece} if stop_wait is None else {piece, stop_wait}
                                    await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
                                    if piece.done():
                                        llm_result = piece.result()
                                        if llm_result is _END_OF_STREAM:
                                            break
                                    else:  # interrupted while waiting: stop the request now
                                        request.cancel.cancel("interrupted")
                                        await stream.stop()
                                except Exception as e:
                                    raise tag_stage(e, "llm")
                                if llm_result is not None and turn is not None and not first_token and measure_decode:
                                    # Time actually spent waiting on the model for this token. Wall-clock
                                    # time would also count TTS synthesis, since the LLM only decodes
                                    # when the pipeline asks for the next token.
                                    turn.add("llm_decode_ms", (time.monotonic() - waited_from) * 1000)
                                if barge_in is not None and barge_in.interrupted.is_set():
                                    # The watcher caught real user speech starting while we
                                    # were mid-reply — stop forwarding further tokens for
                                    # this turn right away. The "interrupted" emit already
                                    # went out from the watcher itself, not from here, so
                                    # the client hears about it as early as possible.
                                    barge_in.interrupted.clear()
                                    finish_reason = "interrupted"
                                    if turn is not None:
                                        turn.mark("llm_stopped")
                                        trace.event("llm.stopped", turn=turn, stage="llm", reason="barge_in",
                                                    stop_ms=turn.between_ms("barge_in_fired", "llm_stopped"))
                                    await stream.aclose()
                                    if emit and not final_sent:
                                        # A normal reply only gets printed client-side on
                                        # its is_final event — without this, a cut-off
                                        # reply would vanish from the transcript entirely
                                        # (its audio played partially, but nothing shown).
                                        # Its text is what the user heard, not all that was written.
                                        final_sent = True
                                        emit({
                                            "type": "response",
                                            "text": heard_so_far(),
                                            "is_final": True,
                                            "interrupted": True,
                                        })
                                    yield REPLY_CUT_OFF  # drop words already generated but not yet spoken
                                    break

                                if first_token:
                                    first_token = False
                                    if turn is not None:
                                        turn.mark("llm_first_token")
                                        trace.event("llm.first_token", turn=turn, stage="llm",
                                                    duration_ms=turn.between_ms("llm_request", "llm_first_token"), **llm_labels)

                                if llm_result.tool_calls:
                                    tool_calls = tuple(llm_result.tool_calls)
                                # Asking for tools ends this round, not the reply: the answer comes after them
                                is_final = llm_result.finish_reason is not None and not (offered and tool_calls)
                                if llm_result.finish_reason is not None:
                                    finish_reason = llm_result.finish_reason

                                if llm_result.text:
                                    round_text += llm_result.text
                                    round_text_now = round_text
                                    response_buffer += llm_result.text
                                    if turn is not None:
                                        turn.add("llm_tokens")

                                # The terminal chunk from most providers carries no text
                                # (text="", is_final=True) — it must still be emitted, or
                                # the client's "is_final" completion event never arrives
                                # and nothing ever gets printed even though TTS already
                                # spoke the reply.
                                if emit and (llm_result.text or is_final) and not final_sent:
                                    final_sent = final_sent or is_final
                                    emit({
                                        "type": "response",
                                        "text": response_buffer,
                                        "is_final": is_final,
                                    })

                                if llm_result.text:
                                    yield llm_result.text
                                    check_speech()
                                if llm_result.finish_reason is not None:
                                    # Lets TTS speak the last sentence now, while this turn is still open,
                                    # instead of waiting for a token after the final full stop that never comes.
                                    # Before a tool call, that's the "Let me check" the caller hears while it runs.
                                    yield END_OF_REPLY
                                    check_speech()
                        finally:
                            if stop_wait is not None:
                                stop_wait.cancel()
                            # Closed here, not whenever it's garbage collected: a brain's own cleanup
                            # (its `finally`) runs as soon as the reply ends, is cut off or the call does.
                            await stream.aclose()

                    if (finish_reason != "interrupted" and barge_in is not None
                            and barge_in.interrupted.is_set()):
                        # The caller cut in after the model's last word but before all of it was
                        # spoken (a short reply still being turned into audio): an interruption all
                        # the same, so only what they heard is kept, and no tools are run.
                        barge_in.interrupted.clear()
                        finish_reason = "interrupted"
                        yield REPLY_CUT_OFF
                    if finish_reason == "interrupted" or not (offered and tool_calls):
                        break
                    if response_buffer and not response_buffer.endswith((" ", "\n")):
                        response_buffer += " "  # the reply continues after the tools, as a new sentence
                    asked = Message(role="assistant", content=round_text, tool_calls=tool_calls)
                    messages = [*messages, asked]
                    results, cut_off = await self._run_tools(tool_calls, tools_by_name, barge_in, trace, turn, call)
                    if (call.ending and not cut_off and round_text.strip()
                            and all(tools_by_name.get(asked_for.name) is hang_up for asked_for in tool_calls)):
                        # "Goodbye!" came with the hang up: nothing is left to say, so the model isn't
                        # asked again (it would say goodbye twice)
                        if emit and not final_sent:
                            final_sent = True
                            emit({"type": "response", "text": response_buffer.strip(), "is_final": True})
                        finish_reason = "stop"
                        break
                    if barge_in is not None:
                        barge_in.reply.next_round()  # what's said next is the answer after the tools
                    if results is not None:
                        answered = [Message(role="tool", content=result.content, name=call.name, tool_call_id=call.id)
                                    for call, result in zip(tool_calls, results, strict=True)]
                        messages = [*messages, *answered]
                        steps += [asked, *answered]
                    if cut_off:
                        # The caller talked over the wait: drop the answer that was coming. A lookup that
                        # finished stays in the conversation, so their next question is answered with it
                        # instead of a guess; one that didn't is gone, as if never asked.
                        finish_reason = "interrupted"
                        answer_dropped = results is not None  # the lookup's words already sit in `asked`
                        if emit and not final_sent:
                            final_sent = True
                            emit({"type": "response", "text": heard_so_far(), "is_final": True,
                                  "interrupted": True})
                        yield REPLY_CUT_OFF
                        break
                    finish_reason = None
            except Exception:
                # The turn failed (maybe_process_turn reports it). Tools that already ran stay in
                # the history, as they do when the caller cuts in: otherwise the model sees no
                # record of them when the caller asks again, and a booking is made twice.
                # When it's the speech that failed, so does what was said of the reply before it did.
                said = ""
                if spoken_reply is not None and spoken_reply.failed is not None:
                    said = spoken_reply.heard(math.inf, spoken_reply.round or None)
                if steps or said:
                    last_stored_turn = conversation.add_turn(transcript, said, interrupted=bool(said), steps=steps)
                    if said:
                        recorded_reply = (last_stored_turn, spoken_reply)  # they may still cut in on it
                raise
            response_buffer = response_buffer.strip()
            if barge_in is not None:
                barge_in.mark_idle()
            if turn is not None:
                turn.mark("llm_done")
                turn.info["llm_finish"] = finish_reason or "stop"
                tokens = int(turn.counts.get("llm_tokens", 0))
                decode_ms = turn.counts.get("llm_decode_ms")
                trace.event(
                    "llm.done", turn=turn, stage="llm", duration_ms=turn.between_ms("llm_request", "llm_done"),
                    tokens=tokens, finish=turn.info["llm_finish"],
                    tokens_per_second=round((tokens - 1) / (decode_ms / 1000), 1) if decode_ms and tokens > 1 else None,
                    **telemetry.content(response_buffer, "reply"),
                )
                trace.end_turn(turn, "interrupted" if finish_reason == "interrupted" else "completed")
            # Recorded whether this reply finished naturally or was cut
            # off — either way it's what actually got spoken, and it's
            # what the next candidate "user" turn gets checked against.
            last_bot_text = response_buffer
            # A call cut off before its results came back isn't kept: its words ("Let me check.")
            # are the last round's text, stored as the reply.
            interrupted = finish_reason == "interrupted"
            if interrupted and call.ending:
                call_goes_on()
            if answer_dropped:
                reply_text = ""
            elif interrupted:
                # Only what the user heard: the rest was written but never said, and the model would
                # otherwise go on as if it had told them (a cut-off "Our return policy is simple."
                # was stored with the thirty days, the refund time and "Shipping" after it).
                # After tool calls, the reply is the last round's words.
                reply_text = heard_so_far(barge_in.reply.round if steps and barge_in is not None else None)
            else:
                reply_text = round_text if steps else response_buffer
            stored = last_stored_turn = conversation.add_turn(transcript, reply_text, interrupted=interrupted,
                                                              steps=steps)
            # Recorded whole; if the user cuts in while it's still playing, revised at the next turn
            recorded_reply = (stored, barge_in.reply) if stored is not None and not interrupted and barge_in else None
            response_buffer = ""
            first_token = True

        def call_goes_on() -> None:
            """They spoke over the agent's last words, or as they ended: they have more to say, so it
            doesn't hang up."""
            nonlocal said_goodbye
            said_goodbye = call.transferring_to is None
            call._go_on()
            if trace is not None:
                trace.event("call.goes_on", stage="turn",
                            hint="the caller spoke over the agent's last words or as they ended, so the call wasn't ended")

        async def last_words_heard() -> bool:
            """Wait until what the agent was saying has been played. False if they have more to say:
            they talked over it, or began to speak as it ended."""
            while barge_in is not None and not accumulate_task.done():  # done: they've already left
                if barge_in.fired_at is not None and barge_in.fired_at >= call._asked_at:
                    return False
                over = (barge_in.reply.plays_until or 0.0) if not barge_in.fired else 0.0
                if has_played(over):
                    # Only after last words: an app that ends a call while nothing is being said means now
                    return over <= call._asked_at or not await began_to_speak()
                await asyncio.sleep(0.02)
            return True

        def has_played(until: float) -> bool:
            late_s = time.monotonic() - until - PLAYED_MARGIN_S
            # A client that says it's still playing is believed, for a while: it may have gone silent
            return late_s >= 0 and (not barge_in.playing or late_s >= STILL_PLAYING_LIMIT_S)

        async def began_to_speak() -> bool:
            """Someone is speaking just as the agent's last words end, too late to have talked over them
            ("wait, one more"): hear them out, and say whether it was words. A cough, a noise or the
            agent's own voice coming back isn't, so those don't keep the call open."""
            give_up_at = time.monotonic() + STILL_SPEAKING_LIMIT_S
            while (turn_state is not None and turn_state.vad_active and turn_state.heard_speech
                   and not accumulate_task.done()):
                settled = turn_ready.is_set()  # their turn is over, or its words couldn't be transcribed
                if settled or time.monotonic() >= give_up_at:
                    if words_failed is not None:
                        return True
                    words = pending_transcript.strip()
                    return (bool(words) and turn_state.speech_ms >= min_speech_ms
                            and not self._looks_like_self_echo(words, last_bot_text, self.config.turn_detection))
                await asyncio.sleep(0.02)
            return False  # no sound, or it was dropped as wordless

        def turn_cleared() -> None:
            """Ready for the next turn after one that ended without a reply."""
            nonlocal first_token, response_buffer
            if barge_in is not None:
                barge_in.mark_idle()
            first_token = True
            response_buffer = ""

        def turn_failed(e: Exception, unheard: bool = False, asked: bool = True) -> None:
            """One failed turn (the brain, or a speech request): report it and keep listening. Its
            words aren't carried into the next turn: the user just asks again. Tools that already
            ran are kept, with the words that asked for them (process_turn stores them).
            `unheard`: the caller's words couldn't be transcribed, so the turn is still the one listened to.
            `asked`: False for the greeting, which answers nobody, so there's nothing to ask them to repeat.

            The last of `max_failed_turns` in a row ends the conversation instead: the turn is
            still recorded as failed, and the exception carries its turn id (`fusion_turn_id`) for
            whoever reports the end, since the error is raised here rather than emitted. With
            `if_reply_fails`, the caller is told first (after_failure), and it's raised after that."""
            nonlocal failed_turns, just_failed, giving_up
            failed_turns += 1
            limit = getattr(turn_config, "max_failed_turns", 3)
            ends_conversation = bool(limit) and failed_turns >= limit
            turn_cleared()
            conversation.forget_carried()
            info = describe_error(e, getattr(e, STAGE_ATTR, None) or "llm")
            turn = None
            if trace is not None:
                turn = trace.listening_turn() if unheard else trace.responding
            turn_id = turn.turn_id if turn is not None else None if unheard else last_turn_id
            if trace is not None:
                trace.event("turn.failed", turn=turn, level="error", stage=info.stage or "llm", error=info,
                            failed_in_a_row=failed_turns,
                            hint=f"{failed_turns} turns failed in a row, so the conversation ends" if ends_conversation
                            else "the conversation keeps listening; the user can ask again")
                if turn is not None:
                    trace.end_turn(turn, "error")
            if ends_conversation:
                with contextlib.suppress(Exception):
                    e.fusion_turn_id = turn_id
                if not if_reply_fails:
                    raise e  # a run of failures: the agent can't answer
                giving_up = e
                return
            just_failed = asked and bool(if_reply_fails)
            if emit:
                emit({"type": "error", "turn_id": turn_id, "conversation_continues": True, **info.for_client()})

        def words_lost(e: Exception) -> None:
            """The caller finished their turn, but it couldn't be transcribed: a failed turn. What there
            is of it isn't answered: with its last words missing, "order 10" isn't order 104."""
            if stt_reset is not None:
                stt_reset.set()
            turn_failed(e, unheard=True)
            start_next_turn()

        async def after_failure() -> AsyncIterator[str]:
            """Tell the caller a reply failed: silence sounds like a dead line (1 Jan: a hosted model
            refused a request for its daily limit, and the caller waited 16 s and hung up)."""
            nonlocal just_failed, last_bot_text
            just_failed = False
            if giving_up is None:
                if await began_to_speak():
                    return  # they've gone on speaking: that's answered next
                if said_goodbye:
                    if trace is not None:
                        trace.event("call.ends_after_failure", stage="turn",
                                    hint="the agent had already said goodbye, and the reply to what came after it failed")
                    call.end()
                    return
            text = (if_reply_fails if giving_up is None else if_replies_keep_failing or KEEPS_FAILING).strip()
            revise_cut_off_reply()  # settle what was heard of the last reply before recording this
            last_bot_text = text
            if barge_in is not None:
                before = None if barge_in.fired else barge_in.reply.plays_until  # a part of the reply may still be playing
                barge_in.mark_speaking()
                barge_in.reply.plays_until = before
                if giving_up is not None:
                    barge_in.protect()  # the call is over either way, so they hear why
            if trace is not None:
                trace.event("apology.spoken", stage="tts", ends_call=giving_up is not None, **telemetry.content(text, "reply"))
            if emit:
                emit({"type": "response", "text": text, "is_final": True, "apology": True})
            for sentence in _sentences(text):
                if barge_in is not None and barge_in.interrupted.is_set():
                    yield REPLY_CUT_OFF
                    break
                yield sentence
            else:
                yield END_OF_REPLY
            if barge_in is not None:
                barge_in.mark_idle()
                if barge_in.reply.failed is not None and trace is not None:  # not ready-made, and speech is down too
                    trace.event("apology.failed", level="warning", stage="tts", error=describe_error(barge_in.reply.failed, "tts"))

        async def speak_greeting(text: str) -> AsyncIterator[str]:
            """The agent's first words, before the caller says anything.

            Spoken like a reply: a sentence at a time, so talking over it stops it, and
            remembered as the agent's last words, so its echo isn't taken for the caller.
            """
            nonlocal last_bot_text
            conversation.greeting = text
            last_bot_text = text
            if barge_in is not None:
                barge_in.mark_speaking()
                if not greeting_interruptible:
                    barge_in.protect()
            if trace is not None:
                trace.event("greeting.spoken", stage="tts", chars=len(text), interruptible=greeting_interruptible,
                            **telemetry.content(text, "reply"))
            if emit:
                emit({"type": "response", "text": text, "is_final": True, "greeting": True})
            for sentence in _sentences(text):
                if barge_in is not None and barge_in.interrupted.is_set():
                    if trace is not None:
                        trace.event("greeting.interrupted", stage="barge_in")
                    yield REPLY_CUT_OFF
                    break
                yield sentence
            else:
                yield END_OF_REPLY
            if barge_in is not None:
                barge_in.mark_idle()
                if barge_in.reply.failed is not None:
                    conversation.greeting = barge_in.reply.heard(math.inf)  # the brain knows what was said
                    turn_failed(barge_in.reply.failed, asked=False)

        min_speech_ms = getattr(getattr(self.config, "vad", None), "min_speech_ms", 0) or 0

        def too_short(candidate: str) -> bool:
            """Drop the turn if the voice detector heard too little speech for it to be words."""
            if not min_speech_ms or turn_state is None or not turn_state.vad_active:
                return False  # without the detector there's no measure, so every turn counts
            speech_ms = turn_state.speech_ms
            if speech_ms >= min_speech_ms:
                return False
            if trace is not None:
                short_turn = trace.listening_turn()
                trace.event("turn.too_short", turn=short_turn, stage="turn", speech_ms=round(speech_ms),
                            needed_ms=min_speech_ms,
                            hint="too little speech to be words (a click, a cough, the line connecting), "
                                 "so it wasn't answered; VAD(min_speech_ms=...) sets the bar",
                            **telemetry.content(candidate))
                trace.end_turn(short_turn, "too_short")
            if stt_reset is not None:
                stt_reset.set()
            start_next_turn()
            return True

        async def speak_acknowledgement() -> AsyncIterator[str]:
            """A wait rule's acknowledgement, said while the turn stays open: not a reply, so the brain
            isn't asked and it isn't kept in the conversation."""
            pending = ack["pending"]
            if pending is None:
                return
            text, rule_name = pending
            ack.update(pending=None, speaking=True)
            try:
                revise_cut_off_reply()  # settle what was heard of the last reply before recording this
                if barge_in is not None:
                    barge_in.mark_acknowledging()
                if trace is not None:
                    trace.event("turn.acknowledged", turn=trace.listening_turn(), stage="turn", rule=rule_name,
                                hint="said while the caller's turn stays open; the reply waits for the rest",
                                **telemetry.content(text, "reply"))
                if emit:
                    emit({"type": "response", "text": text, "is_final": True, "acknowledgement": True})
                yield text
                yield END_OF_REPLY
                if barge_in is not None and barge_in.reply.failed is not None and trace is not None:
                    # Only a courtesy, so the turn goes on without it
                    trace.event("turn.acknowledgement_failed", turn=trace.listening_turn(), level="warning",
                                stage="tts", rule=rule_name, error=describe_error(barge_in.reply.failed, "tts"))
            finally:
                # The caller's time to carry on starts when it has played, not when it was sent
                ended = time.monotonic()
                if barge_in is not None and barge_in.audio_tracked:
                    spoken = barge_in.reply
                    start = spoken.playback_started_at or spoken.first_audio_at
                    if start is not None:
                        ended = max(ended, start + sum(sentence.audio_s for sentence in spoken.sentences))
                ack.update(speaking=False, ended_at=ended)

        async def maybe_process_turn(candidate: str) -> AsyncIterator[str]:
            """Guards process_turn with the self-echo check. A candidate
            that's really just the bot's own last utterance bleeding back
            through the mic (see _looks_like_self_echo) never reaches the
            LLM at all — it's discarded here, before it can turn into a
            reply to itself.

            A turn with less speech in it than VAD min_speech_ms isn't answered either: a sound
            that short is a click, a cough or the line connecting, and Whisper still writes words
            for it. On the 15 Dec phone calls a 160 ms sound as the call connected came out as
            "Thank you." and was answered right after the greeting. Short real words measure
            380-600 ms (a caller's "Okay" was 480 ms), so the 250 ms default sits between."""
            if too_short(candidate):
                return
            if self._looks_like_self_echo(candidate, last_bot_text, self.config.turn_detection):
                if trace is not None:
                    echo_turn = trace.listening_turn()
                    trace.event("echo.discarded", turn=echo_turn, level="warning", stage="turn",
                                hint="transcript matched the bot's own last reply, so it wasn't answered",
                                **telemetry.content(candidate))
                    trace.end_turn(echo_turn, "echo_discarded")
                if emit:
                    emit({"type": "echo_discarded", "text": candidate})
                if stt_reset is not None:
                    # process_turn() normally does this; since we're not
                    # calling it, do it ourselves so the STT's rolling
                    # buffer still gets flushed instead of dragging this
                    # echoed audio into whatever the user says next.
                    stt_reset.set()
                start_next_turn()
                return
            nonlocal failed_turns, said_goodbye
            after_goodbye, said_goodbye = said_goodbye, False
            try:
                async with contextlib.aclosing(process_turn(candidate)) as tokens:  # closed on hang-up too
                    async for token in tokens:
                        yield token
            except Cancelled:
                # The request was stopped (the user cut in): an interrupted turn, not a failed one.
                turn_cleared()
                said_goodbye = after_goodbye
                if call.ending:
                    call_goes_on()
                yield REPLY_CUT_OFF
                return
            except Exception as e:
                said_goodbye = after_goodbye
                turn_failed(e)
                yield REPLY_CUT_OFF  # nothing half-said is left to be spoken
                return
            failed_turns = 0

        accumulate_task = asyncio.create_task(accumulate_stt())
        watcher_task = asyncio.create_task(watch_for_turn_end())
        ready_wait: Optional[asyncio.Task] = None
        acknowledge_wait: Optional[asyncio.Task] = None
        end_wait: Optional[asyncio.Task] = None
        try:
            if greeting and greeting.strip():
                async with contextlib.aclosing(speak_greeting(greeting.strip())) as tokens:
                    async for token in tokens:
                        yield token
            while True:
                if just_failed or giving_up is not None:
                    async with contextlib.aclosing(after_failure()) as tokens:
                        async for token in tokens:
                            yield token
                    if giving_up is not None:
                        while (barge_in is not None and not accumulate_task.done()
                               and not has_played(barge_in.reply.plays_until or 0.0)):
                            await asyncio.sleep(0.02)
                        raise giving_up
                    continue
                if call.ending:
                    if not await last_words_heard():
                        call_goes_on()
                        continue
                    call._ended = True
                    if trace is not None:
                        trace.event("call.ended_by_agent", stage="turn")
                    if emit:
                        emit({"type": "ended"})
                    return
                ready_wait = asyncio.create_task(turn_ready.wait())
                acknowledge_wait = asyncio.create_task(acknowledge_ready.wait())
                end_wait = asyncio.create_task(call._wake.wait())
                done, _ = await asyncio.wait(
                    {ready_wait, accumulate_task, acknowledge_wait, end_wait, watcher_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for waiting in (acknowledge_wait, end_wait):
                    waiting.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await waiting

                if watcher_task.done():
                    await watcher_task  # it runs as long as the call, so this raises what stopped it

                if call.ending and not accumulate_task.done():
                    ready_wait.cancel()  # a turn that's ready is still there if the call goes on
                    with contextlib.suppress(asyncio.CancelledError):
                        await ready_wait
                    continue

                if acknowledge_wait in done and ready_wait not in done and not accumulate_task.done():
                    acknowledge_ready.clear()
                    ready_wait.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await ready_wait
                    async with contextlib.aclosing(speak_acknowledgement()) as tokens:
                        async for token in tokens:
                            yield token
                    continue

                if ready_wait in done:
                    turn_ready.clear()
                    if turn_state is not None:
                        turn_state.silence_ms = 0.0
                    transcript = pending_transcript.strip()
                    pending_transcript = ""
                    error, words_failed = words_failed, None
                    if error is not None:
                        words_lost(error)
                    elif transcript:
                        async with contextlib.aclosing(maybe_process_turn(transcript)) as tokens:  # closed on hang-up too
                            async for token in tokens:
                                yield token
                    continue

                # accumulate_stt() finished — the audio source ended (e.g.
                # a finite test fixture, or the connection closing). Flush
                # whatever's left as one final turn, then stop.
                ready_wait.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await ready_wait
                transcript = pending_transcript.strip()
                pending_transcript = ""
                error = getattr(turn_state, "transcript_error", None)
                if error is not None:
                    words_lost(error)
                elif transcript:
                    async with contextlib.aclosing(maybe_process_turn(transcript)) as tokens:  # closed on hang-up too
                        async for token in tokens:
                            yield token
                if giving_up is not None:
                    raise giving_up  # they've left, so there's nobody to tell
                return
        finally:
            accumulate_task.cancel()
            watcher_task.cancel()
            # A caller who hangs up stops this while it waits for the next turn: left pending,
            # that wait was collected later and printed "Task was destroyed but it is pending!"
            # in the middle of the next call (pod, 2 and 3 Nov)
            for waiting in (ready_wait, acknowledge_wait, end_wait):
                if waiting is not None:
                    waiting.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await accumulate_task
            with contextlib.suppress(asyncio.CancelledError):
                await watcher_task
            for waiting in (ready_wait, acknowledge_wait, end_wait):
                if waiting is not None:
                    with contextlib.suppress(asyncio.CancelledError):
                        await waiting

    def check_tools(self, tools: Sequence[Tool]) -> None:
        """Refuse tools the loaded LLM can't call, at startup rather than on the first call."""
        if not tools or getattr(getattr(self.llm, "capabilities", None), "tools", False):
            return
        resolved = self.__dict__.get("resolved_models", {}).get("llm")
        runtime = resolved.spec.runtime if resolved else type(self.llm).__name__
        raise ValueError(
            f"the agent has tools, but the {runtime} runtime can't call them. Serve the model with vLLM, "
            "SGLang or llama-server (--jinja) and point the agent at it: "
            'LLM("http://localhost:8000/v1", model_name="...")'
        )

    async def _run_tools(self, calls, tools_by_name: Dict[str, Tool], barge_in: Optional[BargeInState],
                         trace: Optional[SessionTrace], turn,
                         conversation_call: Optional[Call] = None) -> Tuple[Optional[List[ToolResult]], bool]:
        """Run the calls the model asked for, together: (their results, whether the caller cut in).

        Talking over the wait stops the answer, but the lookups get INTERRUPTED_TOOL_GRACE_S more to
        finish, and a finished lookup's result is returned and kept. Results are None only for
        lookups cancelled because they were still running.

        A tool that fails, times out or doesn't exist gives the model an error to read, never
        an exception here: one broken lookup shouldn't hang up on the caller.
        """
        async def one(call) -> ToolResult:
            tool = tools_by_name.get(call.name)
            if trace is not None:
                trace.event("tool.call", turn=turn, stage="tool", tool=call.name,
                            **telemetry.content(call.arguments, "arguments"))
            if tool is None:
                known = ", ".join(sorted(tools_by_name)) or "none"
                result = ToolResult(f"error: there is no tool named {call.name!r}; the tools are: {known}",
                                    ok=False, error="unknown_tool")
            else:
                result = await tool.run(call.arguments, conversation_call)
            if turn is not None:
                turn.add("tool_calls")
                turn.add("tool_ms", result.duration_ms)
            if trace is not None:
                trace.event("tool.done", turn=turn, level="info" if result.ok else "warning", stage="tool",
                            tool=call.name, duration_ms=round(result.duration_ms, 1), ok=result.ok,
                            # `problem`, not `error`: that field takes an ErrorInfo, and a plain code there
                            # broke every log writer, so a failed tool never showed in the log (15 Dec)
                            problem=result.error, **telemetry.content(result.content, "result"))
            return result

        running = asyncio.ensure_future(asyncio.gather(*(one(call) for call in calls)))
        if barge_in is None:
            return await running, False
        interrupted = asyncio.ensure_future(barge_in.interrupted.wait())
        try:
            await asyncio.wait({running, interrupted}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            interrupted.cancel()
        if running.done():
            return running.result(), False
        barge_in.interrupted.clear()
        # Cut in on: stop the answer now, but let a nearly finished lookup land, so its result can
        # inform the reply to whatever the caller just said (a cough or an echo shouldn't cost the data)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(running), INTERRUPTED_TOOL_GRACE_S)
        if running.done() and not running.cancelled() and running.exception() is None:
            if trace is not None and turn is not None:
                turn.mark("llm_stopped")
                trace.event("tool.kept", turn=turn, stage="tool", reason="barge_in",
                            tools=[call.name for call in calls],
                            hint="the caller cut in during the lookup; its result is kept for the next answer")
            return running.result(), True
        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running
        if trace is not None and turn is not None:
            turn.mark("llm_stopped")
            trace.event("tool.cancelled", turn=turn, stage="tool", reason="barge_in",
                        tools=[call.name for call in calls])
        return None, True

    def _output_rate(self) -> int:
        """Sample rate of the audio run_pipeline yields: fusion-runtime's tts.sample_rate, or
        EngineSettings.output_sample_rate. Speech is resampled to it whatever the TTS makes."""
        tts_config = getattr(self.config, "tts", None)
        return getattr(tts_config, "sample_rate", None) or getattr(self.config, "output_sample_rate", 24000)

    def _tts_request(self, text: str, session_id: Optional[str] = None) -> TTSRequest:
        tts_config = getattr(self.config, "tts", None)
        return TTSRequest(text=text, language=getattr(tts_config, "language", None),
                          voice=getattr(tts_config, "voice", None), speed=getattr(tts_config, "speed", 1.0),
                          session_id=session_id)

    def _tts_key(self, text: str) -> tuple:
        tts_config = getattr(self.config, "tts", None)
        return (text, getattr(tts_config, "voice", None), getattr(tts_config, "speed", 1.0),
                getattr(tts_config, "language", None))

    async def prerender(self, text: str) -> float:
        """Synthesize what every call opens with (the greeting) once, now, so saying it is instant.

        Split the way a reply is spoken, so each sentence is found again when the greeting is said,
        and interrupting it still stops between sentences. Returns the seconds of audio made.
        """
        output_rate = self._output_rate()

        async def sentences():
            for sentence in _sentences(text):
                yield sentence
            yield END_OF_REPLY

        made: Dict[tuple, List[bytes]] = {}
        async for segment in speakable_segments(sentences()):
            if not segment.strip():
                continue
            stream = self.tts.synthesize(self._tts_request(segment))
            try:
                made[self._tts_key(segment)] = [_resample_pcm16(chunk.pcm, chunk.sample_rate, output_rate)
                                                async for chunk in stream]
            finally:
                await stream.aclose()
        self.__dict__.setdefault("_prerendered", {}).update(made)
        return sum(len(pcm) for chunks in made.values() for pcm in chunks) / 2 / output_rate

    async def _tts_stage(
        self,
        llm_stream: AsyncIterator[str],
        trace: Optional[SessionTrace] = None,
        barge_in: Optional[BargeInState] = None,
    ) -> AsyncIterator[bytes]:
        """Speak the reply sentence by sentence as the LLM streams it.

        Once the user has talked over a reply, nothing more of it is spoken: not the sentence
        being synthesized when they cut in (on a CPU that takes a second or two, and it used to
        go out after the "interrupted" event, so the caller heard the old answer anyway), and not
        the sentences after it. The next reply resets `barge_in.fired`.
        """
        first_chunk = True
        output_rate = self._output_rate()
        tts_scheduler = self.scheduler("tts")
        if barge_in is not None:
            barge_in.audio_tracked = True  # replies' audio is recorded here, so cut-offs are kept as heard
        session_id = trace.session_id if trace is not None else None

        def cut_off() -> bool:
            if barge_in is None or not barge_in.fired:
                return False
            turn = trace.responding if trace is not None else None
            if turn is not None and "tts_cut_off" not in turn.marks:
                turn.mark("tts_cut_off")
                trace.event("tts.cut_off", turn=turn, level="debug", stage="tts",
                            hint="the user talked over this reply, so the rest of it isn't spoken")
            return True

        prerendered = self.__dict__.get("_prerendered", {})
        async for segment in speakable_segments(llm_stream):
            if not segment.strip() or cut_off() or (barge_in is not None and barge_in.reply.failed is not None):
                continue
            # Which words went out as audio, and when: a reply cut off is recorded as heard
            spoken = barge_in.reply if barge_in is not None else None
            index = spoken.start_sentence(segment) if spoken is not None else 0
            ready = prerendered.get(self._tts_key(segment))
            if ready is not None:  # said before the call started (the greeting): no synthesis, no wait
                for pcm in ready:
                    if cut_off():
                        break
                    if spoken is not None:
                        spoken.add_audio(index, len(pcm) / 2 / output_rate)
                    yield pcm
                else:
                    if spoken is not None:
                        spoken.finish_sentence(index)
                continue
            request = self._tts_request(segment, session_id)
            stream = self.tts.synthesize(request)
            try:
                while True:
                    # A slot per chunk, never held while the audio goes downstream
                    started = time.perf_counter()
                    async with tts_scheduler.slot(request):
                        try:
                            chunk = await stream.__anext__()
                        except StopAsyncIteration:
                            if spoken is not None:
                                spoken.finish_sentence(index)  # all of its audio went out
                            break
                    synth_ms = (time.perf_counter() - started) * 1000
                    pcm = _resample_pcm16(chunk.pcm, chunk.sample_rate, output_rate)
                    if trace is not None and trace.responding is not None and pcm:
                        turn = trace.responding
                        audio_s = len(pcm) / 2 / output_rate
                        turn.add("tts_chunks")
                        turn.add("tts_audio_s", audio_s)
                        turn.add("tts_synth_ms", synth_ms)
                        if "tts_first_chunk" not in turn.marks:
                            turn.mark("tts_first_chunk")
                            trace.event("tts.first_chunk", turn=turn, stage="tts", duration_ms=synth_ms,
                                        audio_ms=round(audio_s * 1000),
                                        since_first_token_ms=turn.between_ms("llm_first_token", "tts_first_chunk"))
                        else:
                            trace.event("tts.chunk", turn=turn, level="debug", stage="tts", duration_ms=synth_ms,
                                        audio_ms=round(audio_s * 1000))
                    if cut_off():  # finished after the user cut in: theirs is the floor now
                        break
                    if first_chunk:
                        first_chunk = False
                    if spoken is not None:
                        spoken.add_audio(index, len(pcm) / 2 / output_rate)
                    yield pcm
            except Exception as e:
                tag_stage(e, "tts")
                if spoken is None:
                    raise
                spoken.failed = e  # the turn it answers fails (process_turn), not the whole call
            finally:
                await stream.aclose()


_END_OF_STREAM = object()


class _Reader:
    """Reads an async iterator in one task of its own, one item each time next() is asked.

    The iterator runs entirely in that task, start to finish, closing included: a time limit, a
    cancel scope or a task group it keeps open across its items stays in the task that opened it.
    Items are read only when asked for (an in-process model decodes only while the engine waits
    for it, see LLMRuntime.generate), and stop() cancels the read in progress, so a brain that is
    still thinking stops at once.
    """

    def __init__(self, items: AsyncIterator):
        self._items = items
        self._asks: asyncio.Queue = asyncio.Queue()
        self._reading = False
        self._stopped = False  # nobody waits for the read in progress any more
        self._task = asyncio.ensure_future(self._read())

    def next(self) -> asyncio.Future:
        """A future for the next item, or _END_OF_STREAM once there are none."""
        future = asyncio.get_running_loop().create_future()
        if self._task.done():
            future.set_result(_END_OF_STREAM)
        else:
            self._asks.put_nowait(future)
        return future

    async def stop(self) -> None:
        """Stop now, also in the middle of a read, and close the iterator."""
        self._stopped = True
        self._task.cancel()
        await asyncio.wait({self._task})

    async def aclose(self) -> None:
        """Close it once nothing more is wanted. A read already under way is stopped."""
        if self._reading:  # nobody is waiting for that item any more
            self._stopped = True
            self._task.cancel()
        elif not self._task.done():
            self._asks.put_nowait(None)
        await asyncio.wait({self._task})  # a cancellation of our own still comes through
        if not self._task.cancelled():
            self._task.exception()  # retrieved, so it isn't reported as never retrieved

    async def _read(self) -> None:
        future = None
        try:
            while True:
                future = await self._asks.get()
                if future is None:
                    return
                self._reading = True
                try:
                    item = await self._items.__anext__()
                except StopAsyncIteration:
                    future.set_result(_END_OF_STREAM)
                    return
                except Exception as e:
                    # Stopped mid-read, an agent may turn the cancellation into an error of its
                    # own: nobody is waiting for it, so it isn't set (asyncio would report it as
                    # never retrieved).
                    if not self._stopped:
                        future.set_exception(e)
                    return
                self._reading = False
                if self._stopped:
                    return  # it went on after being stopped (it swallowed the cancellation): enough
                if not future.done():
                    future.set_result(item)
        finally:
            if future is not None and not future.done():
                future.cancel()
            aclose = getattr(self._items, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()


async def _resampled(chunks: AsyncIterator[bytes], rate: int) -> AsyncIterator[bytes]:
    """16-bit mono PCM at `rate` as 16-bit mono PCM at 16 kHz."""
    import numpy as np

    from fusion_runtime_core.audio.echo_canceller import StreamingResampler

    resampler = StreamingResampler(rate, SPEECH_RATE)
    carry = b""  # an odd byte waits for its other half
    async for chunk in chunks:
        chunk, carry = carry + chunk, b""
        if len(chunk) % 2:
            chunk, carry = chunk[:-1], chunk[-1:]
        samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
        out = resampler.process(samples)
        if len(out):
            yield (np.clip(out, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def _model_label(resolved) -> str:
    """Short, stable model name for logs and metrics: catalog id, name on the server, or path."""
    return getattr(resolved, "catalog_id", None) or resolved.spec.options.get("model_name") or resolved.spec.model


def _resample_pcm16(pcm: bytes, rate: int, target: int) -> bytes:
    """Linear resampling of mono 16-bit PCM, when a TTS model's rate differs from the output rate."""
    if rate == target or not pcm:
        return pcm
    import numpy as np

    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    count = max(1, round(len(samples) * target / rate))
    positions = np.linspace(0, len(samples) - 1, count)
    return np.interp(positions, np.arange(len(samples)), samples).astype(np.int16).tobytes()


# Convenience function for single-turn (non-streaming) usage
async def run_single_turn(
    orchestrator: "VoiceEngine",
    audio: bytes,
    system_prompt: str = "You are a helpful voice assistant."
) -> bytes:
    """Run pipeline on complete audio, return complete audio response."""
    async def audio_chunks():
        yield audio

    output = bytearray()
    async for chunk in orchestrator.run_pipeline(audio_chunks(), system_prompt):
        output.extend(chunk)
    return bytes(output)


def _sentences(text: str) -> List[str]:
    """A greeting split after each sentence, spaces kept, so it can stop between them."""
    import re

    return [part for part in re.split(r"(?<=[.!?])(?=\s)", text) if part]
