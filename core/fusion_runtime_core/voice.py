"""Give an agent a voice in a few lines.

    from fusion_runtime_core import Voice
    from my_agent import graph                 # a LangGraph graph, or any function

    voice = Voice(brain=graph, stt="whisper-tiny.en", tts="kokoro-v1.0",
                  greeting="Hi, how can I help?")
    voice.talk()                               # this machine's mic and speakers, echo cancelled

In an app with its own audio:

    voice.on("interrupted", speaker.flush)     # they talked over the agent: stop playing, now
    async for audio in voice.run(mic_chunks(), playing=speaker.is_playing):
        speaker.play(audio)                    # 16-bit mono PCM at voice.output_rate

The agent can end the conversation: a brain that takes `turn` calls `turn.call.end()`, and run() or
talk() finishes once its last words have been heard.

Named models need `pip install "fusion-runtime-core[speech]"`, and talk() needs `[audio]`.

Voice is a thin layer over VoiceEngine, which it makes and loads for you: `voice.engine` is that
engine, for anything not covered here.
"""
import asyncio
import contextlib
import inspect
import sys
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Mapping, Optional, Sequence, Union

from fusion_runtime_core.brain import BrainLLM
from fusion_runtime_core.call import Call, failure_words
from fusion_runtime_core.config import EngineSettings
from fusion_runtime_core.contract.llm import LLMRuntime
from fusion_runtime_core.contract.stt import STTRuntime, TranscribePace
from fusion_runtime_core.contract.tts import TTSRuntime
from fusion_runtime_core.contract.turn import TurnDetector, WaitRule, check_wait_rules
from fusion_runtime_core.engine.barge_in import BargeInState
from fusion_runtime_core.engine.orchestrator import VoiceEngine
from fusion_runtime_core.runtimes.hosted import open_service, split_service
from fusion_runtime_core.telemetry import describe_error, telemetry
from fusion_runtime_core.variables import Variables

# What on() can listen for. The engine's own events are described in VoiceEngine.run_pipeline.
EVENTS = ("transcript", "response", "interrupted", "turn_resumed", "echo_discarded", "error", "turn.trace",
          "ended",  # the agent ended the conversation
          "download",  # a named model being fetched: {"model", "done", "total"} in bytes
          "audio_problem", "audio_ok")  # talk() only: the mic stopped, or sends only silence; and it's back

PLAYING_CHECK_S = 0.02
MAC_MIC_HINT = "If it isn't muted, allow your terminal in System Settings > Privacy & Security > Microphone."

Event = Dict[str, Any]


class _PlaybackEstimate:
    """When the app doesn't say whether its speaker is playing: audio is taken to play in real time
    from when the app got it."""

    def __init__(self) -> None:
        self._until = 0.0

    def add(self, seconds: float) -> None:
        self._until = max(self._until, time.monotonic()) + seconds

    def flush(self) -> None:
        self._until = 0.0

    def __call__(self) -> bool:
        return time.monotonic() < self._until


def _wants_event(handler: Callable) -> bool:
    """Whether to call handler(event) or handler(): it gets the event if it can take one, so `print`
    and `lambda *args` do. Not in place of a setting of its own, though: `speaker.flush(wait=False)`
    and `lambda s=speaker: s.flush()` are called as they are."""
    try:
        parameters = list(inspect.signature(handler).parameters.values())
    except (TypeError, ValueError):
        return True
    named = [p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if any(p.default is p.empty or p.name == "event" for p in named):
        return True
    if named:  # `def handler(e=None)` leaves room for it; a method's optional parameter is a setting
        return named[0].default is None and not inspect.ismethod(handler)
    return any(p.kind is p.VAR_POSITIONAL for p in parameters)


class Voice:
    """An agent you can talk to: a brain, speech-to-text and text-to-speech.

    brain      your agent: `async def brain(messages)` yielding text, or a compiled LangGraph graph.
               A BrainLLM or any LLMRuntime works too.
    stt, tts   a model's name ("whisper-tiny.en", "kokoro-v1.0": see Models().list()), a speech
               service's ("deepgram:nova-3", "elevenlabs:eleven_flash_v2_5", "sarvam:saaras:v4"; its key
               is read from the environment, and hosted_stt() / hosted_tts() take its settings), or a
               runtime of your own, such as FunctionSTT(fn) and FunctionTTS(fn, sample_rate=...)
    voice      a named tts model's voice, e.g. "af_heart"
    language   the language people speak, for a named stt model, e.g. "en"; None detects it
    greeting   said first in every conversation. {{name}} in it, or in instructions, is a variable
    greeting_interruptible  False: talking over the greeting doesn't stop it
    if_reply_fails  said when a reply can't be made (the model is down, a limit was hit), such as "Sorry, I
               didn't catch that. Could you say it again?". None: nothing, only an "error" event
    if_replies_keep_failing  said before several failures in a row end the conversation; None: in English,
               that something isn't working. Only with if_reply_fails
    instructions  a system prompt, when the brain wants one; it arrives as the first message
    variables  what {{name}} says when a conversation has none of its own: {"name": "there"}. Its own
               come from Call(info={"name": "Asha"}). {{date}} and {{time}} are always there
    timezone   whose {{date}} and {{time}}, such as "Asia/Kolkata"; None is this machine's
    settings   EngineSettings: when a turn ends, interruptions, sample rates
    wait_rules, turn_detector, transcribe_pace  as in VoiceEngine
    models     a Models, or the folder named models are in; the default folder otherwise
    download   fetch a named model that isn't on this machine, from Hugging Face, when the voice
               loads. False: raise ModelNotFound instead, and nothing goes over the network

    One Voice can hold several conversations at once: each run() is its own.
    """

    def __init__(self, brain: Any, *, stt: Union[str, STTRuntime], tts: Union[str, TTSRuntime],
                 voice: Optional[str] = None, language: Optional[str] = None,
                 greeting: Optional[str] = None, greeting_interruptible: bool = True, instructions: str = "",
                 settings: Optional[EngineSettings] = None, wait_rules: Optional[Sequence[WaitRule]] = None,
                 turn_detector: Optional[TurnDetector] = None, transcribe_pace: Optional[TranscribePace] = None,
                 models: Any = None, download: bool = True,
                 variables: Optional[Mapping[str, Any]] = None, timezone: Optional[str] = None,
                 if_reply_fails: Optional[str] = None, if_replies_keep_failing: Optional[str] = None) -> None:
        self._brain = brain if isinstance(brain, LLMRuntime) else BrainLLM(brain)
        self._models = None
        if isinstance(stt, str) or isinstance(tts, str):
            from fusion_runtime_core.models import Models

            self._models = Models(models) if models is None or isinstance(models, (str, Path)) else models
        self._stt = self._speech("stt", stt, STTRuntime, "FunctionSTT(fn)", {"language": language})
        self._tts = self._speech("tts", tts, TTSRuntime, "FunctionTTS(fn, sample_rate=...)", {"voice": voice})
        self.settings = settings if settings is not None else EngineSettings()
        self.greeting, self.instructions = (greeting or "").strip() or None, instructions
        self.greeting_interruptible = greeting_interruptible
        self._variables = Variables(variables, timezone)
        self._variables.check(self.greeting or "", "greeting")
        self._variables.check(self.instructions, "instructions")
        self.if_reply_fails, self.if_replies_keep_failing = failure_words(if_reply_fails, if_replies_keep_failing)
        self._wait_rules, self._turn_detector = check_wait_rules(wait_rules), turn_detector
        self._transcribe_pace = transcribe_pace
        self._download = download
        self.engine: Optional[VoiceEngine] = None  # made by load()
        self._loading: Optional[asyncio.Lock] = None
        self._handlers: Dict[str, List[tuple]] = {}
        self._handler_tasks: set = set()

    def _speech(self, stage: str, given: Any, runtime: type, example: str, options: Dict[str, Any]):
        """A runtime as it is, or a name with its options, checked now rather than when it loads."""
        options = {k: v for k, v in options.items() if v is not None}
        if isinstance(given, runtime):
            if options:
                raise ValueError(f"{', '.join(options)}= is for a model given by name; set it on the {stage} object")
            return given
        if not isinstance(given, str):
            raise TypeError(f"{stage}= is a model's name or a runtime such as {example}, not {type(given).__name__}")
        if split_service(given) is not None:
            return open_service(stage, given, **options)
        info = self._models.get(given)  # raises for a name that isn't in the catalog
        if info.stage != stage:
            raise ValueError(f"{given} is a {info.stage} model: pass it as {info.stage}=")
        if "voice" in options and info.voices and options["voice"] not in info.voices:
            raise ValueError(f"{given} has no voice {options['voice']!r}; it has: {', '.join(info.voices)}")
        return given, options

    @property
    def output_rate(self) -> int:
        """Sample rate of the audio run() yields (EngineSettings.output_sample_rate)."""
        return self.settings.output_sample_rate

    # ---- events

    def on(self, event: str, handler: Callable) -> "Voice":
        """Call handler when something happens, in every conversation: see EVENTS.

        A handler gets the event (a dict) if it takes an argument, and may be async. It runs on the
        event loop, so a slow one should be async. One that raises is logged, and the conversation
        goes on.
        """
        if event not in EVENTS:
            raise ValueError(f"no event {event!r}; the events are: {', '.join(EVENTS)}")
        if not callable(handler):
            raise TypeError(f"on({event!r}, ...) takes a function, not {type(handler).__name__}")
        self._handlers.setdefault(event, []).append((handler, _wants_event(handler)))
        return self

    def _emit(self, event: Event, extra: Optional[Callable[[Event], Any]] = None) -> None:
        handlers = self._handlers.get(event["type"], [])
        for handler, wants_event in handlers + ([(extra, True)] if extra is not None else []):
            try:
                result = handler(event) if wants_event else handler()
            except Exception as e:
                self._handler_failed(event["type"], e)
                continue
            if inspect.isawaitable(result):
                task = asyncio.ensure_future(result)
                self._handler_tasks.add(task)  # the loop itself keeps only a weak reference
                task.add_done_callback(lambda t, name=event["type"]: self._handler_done(name, t))

    def _handler_done(self, event_type: str, task: asyncio.Future) -> None:
        self._handler_tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            self._handler_failed(event_type, task.exception())

    @staticmethod
    def _handler_failed(event_type: str, e: BaseException) -> None:
        telemetry.emit("voice.handler_failed", level="error", stage="server", handler=event_type,
                       error=describe_error(e))

    # ---- loading

    async def load(self) -> None:
        """Get the models ready: fetch named ones that are missing, load them, and make the greeting.

        run() and talk() do this on first use; call it earlier so the first conversation starts at once.
        """
        if self._loading is None:
            self._loading = asyncio.Lock()
        async with self._loading:
            if self.engine is not None:
                return
            engine = VoiceEngine(self.settings, stt=await self._open("stt", self._stt), llm=self._brain,
                                 tts=await self._open("tts", self._tts), turn_detector=self._turn_detector,
                                 wait_rules=self._wait_rules, transcribe_pace=self._transcribe_pace)
            try:
                await engine.initialize()
            except BaseException:
                await engine.shutdown()
                raise
            if self.greeting:
                try:
                    # with variables, its other sentences are still ready, and so is one said to nobody by name
                    await engine.prerender(self._variables.fill(self.greeting))
                except Exception as e:  # it's only faster: it can still be made when it's said
                    telemetry.emit("greeting.prerender_failed", level="warning", stage="tts",
                                   error=describe_error(e, "tts"))
            for words in filter(None, (self.if_reply_fails, self.if_replies_keep_failing)):
                try:
                    await engine.prerender(words)  # so it can be said when the speech service is what's down
                except Exception as e:
                    telemetry.emit("apology.prerender_failed", level="warning", stage="tts", error=describe_error(e, "tts"))
            self.engine = engine

    async def _open(self, stage: str, given: Any):
        if not isinstance(given, tuple):
            return given
        model_id, options = given
        if self._download and not self._models.get(model_id).installed:
            await self._models.download(model_id, on_progress=lambda done, total: self._emit(
                {"type": "download", "model": model_id, "done": done, "total": total}))
        return getattr(self._models, stage)(model_id, **options)

    async def close(self) -> None:
        """Release the models. Using the voice again loads them again."""
        engine, self.engine, self._loading = self.engine, None, None
        if engine is not None:
            await engine.shutdown()

    async def __aenter__(self) -> "Voice":
        await self.load()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()

    # ---- conversations

    async def run(self, mic: AsyncIterator[bytes], *, playing: Optional[Callable[[], bool]] = None,
                  on_event: Optional[Callable[[Event], Any]] = None,
                  call: Optional[Call] = None) -> AsyncIterator[bytes]:
        """One conversation: microphone audio in, the agent's voice out, until the microphone ends or
        the agent ends it.

        mic       16-bit mono PCM chunks at EngineSettings.sample_rate (16 kHz by default), with the
                  agent's own voice removed if it plays on speakers
        playing   says whether the agent's voice is coming out of the speaker right now. A reply is
                  made faster than it's said, so this is what lets someone talk over the end of one.
                  Without it, audio is taken to play in real time as you receive it
        on_event  called with this conversation's events only; on() hears every conversation's
        call      a Call of your own, to tell the brain who this is (Call(info={"user_id": 42})), to fill
                  in {{variables}} (info={"name": "Asha"}), or to end the conversation (call.end())

        On "interrupted", drop the audio you haven't played yet.
        """
        if not hasattr(mic, "__aiter__"):
            raise TypeError(f"run() takes an async iterator of audio chunks, not {type(mic).__name__}")
        estimate = _PlaybackEstimate() if playing is None else None
        is_playing = playing if playing is not None else estimate
        if not callable(is_playing):
            raise TypeError("playing= is a function that says whether the speaker is playing, "
                            f"not {type(playing).__name__}")
        is_playing()  # one that can't be called like this fails here, not quietly during the conversation
        if call is not None and not isinstance(call, Call):
            raise TypeError(f"call= is a fusion_runtime_core.Call, not {type(call).__name__}")
        await self.load()
        barge_in = BargeInState()

        def hear(event: Event) -> None:
            if estimate is not None and event["type"] == "interrupted":
                estimate.flush()
            self._emit(event, on_event)

        info = call.info if call is not None else None
        greeting = {}
        if self.greeting:
            greeting = {"greeting": self._variables.fill(self.greeting, info),
                        "greeting_interruptible": self.greeting_interruptible}
        pipeline = self.engine.run_pipeline(mic, system_prompt=self._variables.fill(self.instructions, info),
                                            barge_in=barge_in,
                                            on_event=hear, call=call, if_reply_fails=self.if_reply_fails,
                                            if_replies_keep_failing=self.if_replies_keep_failing, **greeting)
        reporter = asyncio.create_task(self._report_playing(barge_in, is_playing))
        try:
            async for audio in pipeline:
                if estimate is not None:
                    estimate.add(len(audio) / 2 / self.output_rate)
                yield audio
        finally:
            reporter.cancel()
            await asyncio.gather(reporter, return_exceptions=True)
            await pipeline.aclose()  # now, not whenever it's garbage collected

    async def _report_playing(self, barge_in: BargeInState, is_playing: Callable[[], bool]) -> None:
        """Tell the engine when the speaker starts and stops: changes only, which is what it expects."""
        was, failed = False, False
        while True:
            try:
                now = bool(is_playing())
            except Exception as e:
                now = False
                if not failed:
                    failed = True
                    self._handler_failed("playing", e)
            if now != was:
                was = now
                barge_in.set_playing(now)
            await asyncio.sleep(PLAYING_CHECK_S)

    def talk(self, *, echo_cancellation: bool = True, input_device: Any = None, output_device: Any = None,
             show: bool = True) -> None:
        """Talk to the agent with this machine's microphone and speakers, until Ctrl+C or the agent ends it.

        The agent's own voice is removed from the microphone, so speakers work as well as headphones.
        echo_cancellation=False closes the microphone while the agent talks instead, so you can't
        talk over it. input_device and output_device are sounddevice names or numbers
        (`python -m sounddevice` lists them). show=False prints nothing of the conversation; with it,
        the engine logs only warnings unless FUSION_LOG_LEVEL says more or the app set logging up.

        From async code (or a notebook): `await voice.talk_async()`.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("talk() can't run inside async code: use `await voice.talk_async()`")

        async def session() -> None:
            try:
                await self.talk_async(echo_cancellation=echo_cancellation, input_device=input_device,
                                      output_device=output_device, show=show)
            finally:
                await self.close()  # what was loaded belongs to this event loop

        try:
            asyncio.run(session())
        except KeyboardInterrupt:
            if show:
                print("\nStopped.")

    async def talk_async(self, *, echo_cancellation: bool = True, input_device: Any = None,
                         output_device: Any = None, show: bool = True) -> None:
        """talk(), for async code. Runs until its task is cancelled or the agent ends the conversation;
        the models stay loaded."""
        from fusion_runtime_core.audio.duplex_audio import DuplexAudio, _sounddevice
        from fusion_runtime_core.audio.echo_canceller import StreamingResampler
        from fusion_runtime_core.engine.audio_watch import AudioWatch

        _sounddevice()  # a missing extra is said now, not after the models have loaded
        printer = _Printer() if show else None
        if show and not telemetry.configured:  # the conversation is what's shown, not every engine event
            telemetry.configure_from_env(level="warning")
        if printer is not None and self.engine is None:
            printer.loading()
        shown = [(event, printer) for event in EVENTS] if printer is not None else []
        for event, handler in shown:
            self._handlers.setdefault(event, []).append((handler, True))
        audio = DuplexAudio(echo_cancellation=echo_cancellation, input_device=input_device,
                            output_device=output_device)
        watch: Optional[AudioWatch] = None  # made once the microphone is open: loading isn't silence
        rate = self.settings.sample_rate
        resampler = StreamingResampler(audio.output_rate, rate) if rate != audio.output_rate else None

        def report(change: Optional[Event]) -> None:
            if change is None:
                return
            telemetry.emit(change["event"], level=change.get("level", "info"), stage="audio", problem=change["problem"])
            if change["event"] == "audio.problem":
                self._emit({"type": "audio_problem", "problem": change["problem"], "message": change["message"]})
            else:
                self._emit({"type": "audio_ok"})

        async def microphone() -> AsyncIterator[bytes]:
            audible = False
            while True:
                chunk = await asyncio.to_thread(audio.read, 0.1)
                if audio.bot_audible != audible:
                    audible = not audible
                    watch.agent_playing(audible)
                if chunk is None:
                    report(watch.check())
                    continue
                report(watch.frame(chunk.pcm16))
                if chunk.safe_to_send:  # not while echo may be in it and nothing has removed it yet
                    yield chunk.pcm16 if resampler is None else _resampled(resampler, chunk.pcm16)

        def stop_playing(event: Event) -> None:
            if event["type"] == "interrupted":
                audio.flush()

        try:
            await self.load()
            audio.start()
            watch = AudioWatch()
            if printer is not None:
                printer.ready(echo_cancellation)
            async with contextlib.aclosing(self.run(microphone(), playing=lambda: audio.bot_audible,
                                                    on_event=stop_playing)) as replies:
                async for pcm in replies:
                    audio.play(pcm, self.output_rate)
        finally:
            audio.stop()
            for event, handler in shown:
                self._handlers[event].remove((handler, True))


def _resampled(resampler, pcm16: bytes) -> bytes:
    import numpy as np

    samples = resampler.process(np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0)
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


class _Printer:
    """What talk() shows: the conversation, and anything that needs attention."""

    def loading(self) -> None:
        print("Loading the models...", flush=True)

    def ready(self, echo_cancellation: bool) -> None:
        how = "you can talk over the agent" if echo_cancellation else "the mic is closed while the agent talks"
        print(f"Speak whenever you like; {how}. Ctrl+C to stop.\n", flush=True)

    def __call__(self, event: Event) -> None:
        line = self._line(event)
        if line:
            print(line, end="" if line.endswith("\r") else "\n", flush=True)

    @staticmethod
    def _line(event: Event) -> Optional[str]:
        kind = event["type"]
        if kind == "transcript" and event.get("is_final"):
            return f"You:   {event['text']}"
        if kind == "response" and event.get("is_final"):
            return f"Agent: {event['text']}" if event.get("text") else None
        if kind == "interrupted":
            return "       (you talked over it)"
        if kind == "ended":
            return "\nThe agent ended the conversation."
        if kind == "error":
            fix = f"\n       {event['fix']}" if event.get("fix") else ""
            return f"Error: {event.get('message', '')}{fix}"
        if kind == "audio_problem":
            hint = f" {MAC_MIC_HINT}" if sys.platform == "darwin" and event["problem"] == "silent_audio" else ""
            return f"Microphone: {event['message']}{hint}"
        if kind == "audio_ok":
            return "Microphone: working again."
        if kind == "download":
            done, total = event["done"], event["total"] or 1
            text = f"Downloading {event['model']}: {done / total:.0%} of {total / 1e6:.0f} MB"
            if sys.stdout.isatty():
                return text + ("" if done >= total else "\r")
            return text if done >= total else None  # a log gets one line, not hundreds
        return None
