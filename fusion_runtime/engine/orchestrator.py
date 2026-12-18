"""The voice conversation loop, loading its models from a PipelineConfig.

The loop itself is fusion-runtime-core's `VoiceEngine` (fusion_runtime_core.engine.orchestrator);
this adds resolving each stage's model through the registry, downloading hf: models a config
names, and the batching worker.
"""
import asyncio
import time
from typing import List

from fusion_runtime.config import PipelineConfig
from fusion_runtime.telemetry import describe_error, tag_stage, telemetry
from fusion_runtime.vad import create_vad
from fusion_runtime_core.engine.orchestrator import (  # noqa: F401  (the names this module always had)
    END_OF_REPLY,
    FINALIZE_AFTER_SILENCE_MS,
    INTERRUPTED_TOOL_GRACE_S,
    REPLY_CUT_OFF,
    VoiceEngine,
    _model_label,
    _resample_pcm16,
    _sentences,
    run_single_turn,
)


class PipelineOrchestrator(VoiceEngine):
    """
    Main orchestrator coordinating STT → LLM → TTS with:
    - Streaming pipeline (token-by-token)
    - Latency budgeting per stage
    - Dynamic batching
    - Graceful degradation

    The conversation loop is VoiceEngine's; this resolves and loads the models a
    PipelineConfig names.
    """

    def __init__(self, config: PipelineConfig, *, llm=None, wait_rules=None, transcribe_pace=None):
        """`llm`: a runtime to use as it is instead of resolving the config's LLM (an agent's
        brain, as a BrainLLM). `wait_rules`, `transcribe_pace`: an agent's
        Turns(wait_rules=..., transcribe_pace=...), None for the defaults."""
        super().__init__(config, llm=llm, wait_rules=wait_rules, transcribe_pace=transcribe_pace)
        self._given = {"llm"} if llm is not None else set()
        self.vad = create_vad(config.vad)
        # Batching
        self._batch_queue: asyncio.Queue = asyncio.Queue()
        self._batch_task = None

    async def _load_runtime(self, stage: str):
        """Resolve a stage's model to a runtime, then load and warm it."""
        if stage in self.__dict__.get("_given", ()):
            await super()._load_runtime(stage)  # handed in ready-made: load it as it is
            return
        from fusion_runtime.registry import create_runtime
        from fusion_runtime.resolver import resolve_stage_config

        stage_config = getattr(self.config, stage)
        labels = {"model": getattr(stage_config, "model", None)}
        t0 = time.perf_counter()
        try:
            await self._ensure_downloaded(stage, stage_config)
            # reads file headers (a GGUF vocabulary takes tens of ms): keep it off the event loop
            resolved = await asyncio.get_running_loop().run_in_executor(None, resolve_stage_config, stage, stage_config)
            self.resolved_models[stage] = resolved
            labels = {"runtime": resolved.spec.runtime, "model": _model_label(resolved)}
            reserved = {"stage", "name", "level", "session_id", "turn_id", "request_id", "duration_ms", "error", "model", "runtime"}
            telemetry.emit("model.resolved", level="debug", stage=stage,
                           **{k: v for k, v in resolved.describe().items() if k not in reserved}, **labels)
            runtime = create_runtime(resolved.spec)
            await runtime.load()
        except Exception as e:
            tag_stage(e, stage)
            telemetry.emit("model.load_failed", level="error", stage=stage, error=describe_error(e, stage), **labels)
            raise
        setattr(self, stage, runtime)
        telemetry.emit("model.loaded", stage=stage, duration_ms=(time.perf_counter() - t0) * 1000, **labels)

    async def _load_turn_detector(self) -> None:
        """Load the configured turn detector (the built-in silence detector by default)."""
        from fusion_runtime.registry import create_runtime
        from fusion_runtime.turns import turn_detector_spec

        spec = turn_detector_spec(self.config.turn_detection)
        labels = {"runtime": spec.runtime, "model": spec.model or None}
        t0 = time.perf_counter()
        try:
            detector = create_runtime(spec)
            await detector.load()
        except Exception as e:
            tag_stage(e, "turn")
            telemetry.emit("model.load_failed", level="error", stage="turn", error=describe_error(e, "turn"), **labels)
            raise
        self.turn_detector = detector
        telemetry.emit("model.loaded", stage="turn", duration_ms=(time.perf_counter() - t0) * 1000,
                       uses_audio=detector.uses_audio, uses_history=detector.uses_history, **labels)

    async def _ensure_downloaded(self, stage: str, stage_config) -> None:
        """Fetch an hf: model the config asks for but the machine doesn't have.

        Deployments start from an empty disk, so the server downloads what the
        agent names instead of expecting someone to run `frun models pull`
        first. Set FUSION_AUTO_DOWNLOAD=0 to require it to be there already.
        """
        import os

        from fusion_runtime.catalog import (
            hf_expected_bytes,
            hf_reference,
            is_hf_downloaded,
            pull_hf,
        )
        from fusion_runtime.config import model_dir

        ref = getattr(stage_config, "model", "") or ""
        if not ref.startswith("hf:") or os.getenv("FUSION_AUTO_DOWNLOAD", "1") in ("0", "false", "False"):
            return
        root = model_dir()
        repo, revision, filename = hf_reference(ref)
        if is_hf_downloaded(root, repo, revision):
            return
        from fusion_runtime.contract import ModelNotFound
        from fusion_runtime.resolver import resolve_stage_config

        try:  # already here under another name (a catalog model is the same file), so nothing to fetch
            await asyncio.get_running_loop().run_in_executor(None, resolve_stage_config, stage, stage_config)
            return
        except ModelNotFound:
            pass
        total = await asyncio.get_running_loop().run_in_executor(
            None, hf_expected_bytes, repo, revision, os.getenv("HF_TOKEN"), filename)
        size = f"{total / 1e9:.1f} GB" if total and total >= 1e9 else (f"{total / 1e6:.0f} MB" if total else "unknown size")
        telemetry.emit("model.downloading", stage=stage, model=ref, size=size, destination=str(root / "hf"),
                       hint="first run with this model — this can take a few minutes; later starts reuse it")
        started = time.perf_counter()
        await asyncio.get_running_loop().run_in_executor(
            None, lambda: pull_hf(ref, root, log=lambda line: telemetry.emit(
                "model.download_detail", level="debug", stage=stage, detail=line.strip())))
        telemetry.emit("model.downloaded", stage=stage, model=ref, size=size,
                       duration_ms=(time.perf_counter() - started) * 1000)

    async def initialize(self):
        """Resolve, load and warm up all models, reporting each one's load time."""
        await super().initialize()
        if self.config.enable_batching:
            self._batch_task = asyncio.create_task(self._batch_worker())

    async def shutdown(self):
        await super().shutdown()
        task = self.__dict__.get("_batch_task")
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    # ============ Batching Support ============

    async def _batch_worker(self):
        """Background task for dynamic batching."""
        while True:
            try:
                batch = []
                # Collect requests up to max_batch_size or timeout
                while len(batch) < self.config.max_batch_size:
                    try:
                        item = await asyncio.wait_for(
                            self._batch_queue.get(),
                            timeout=self.config.batch_timeout_ms / 1000
                        )
                        batch.append(item)
                    except asyncio.TimeoutError:
                        break

                if batch:
                    await self._process_batch(batch)

            except asyncio.CancelledError:
                break
            except Exception as e:
                telemetry.emit("batch_worker.error", level="error", stage="engine", error=describe_error(e))

    async def _process_batch(self, batch: List):
        """Process a batch of requests."""
        # Group by stage
        # This is where cross-request batching happens
        pass
