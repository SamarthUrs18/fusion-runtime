"""Any GGUF language model, in process, through llama.cpp.

The prompt format comes from the chat template stored in the GGUF file
(llama-cpp-python renders it), so Llama, Mistral, Gemma, Qwen and their
fine-tunes all work without model-specific code. A file without a template
can be given one through the `chat_template` option.

Decoding runs on a worker thread, never on the event loop: a decode step is a
blocking C call, and running it on the loop froze audio input, barge-in
detection and every other connection for the whole reply.

The thread decodes a token only when the caller asks for one. While TTS is
synthesizing a sentence it isn't asking, so decoding pauses. Letting the
thread decode ahead, even one token, slowed Kokoro down badly on CPU: median
time to first audio went from ~650 ms to 900-1600 ms (8 GB MacBook Air),
because llama.cpp's threads keep the cores busy after each token.

Options:
    n_ctx, n_gpu_layers, n_batch, n_threads   from the LLM config
    chat_template     a Jinja template, for GGUF files without one
    warmup            decode a few tokens while loading (default true)
    flash_attn        flash attention: faster, and less memory for the context
    kv_cache_type     "f16" (default), "q8_0" or "q4_0": the context's memory, halved or
                      quartered. Quantized caches need flash attention, so it's turned on
    use_mmap, use_mlock   map the file instead of reading it; pin it in RAM
    main_gpu, tensor_split  which GPU, or how to split the model across several
    seed              for repeatable sampling
    llama_kwargs      anything else, passed to llama_cpp.Llama as it is
"""
import asyncio
import math
import os
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional

from fusion_runtime.contract import (
    Cancelled,
    Capabilities,
    Health,
    InvalidRequest,
    LLMChunk,
    LLMRequest,
    LLMRuntime,
    ModelNotFound,
    RuntimeFailure,
)

_DONE = object()  # end-of-stream marker from the decode thread

# Settings this runtime reads (the resolver refuses others, so a typo doesn't pass silently)
OPTIONS = ("n_ctx", "n_gpu_layers", "n_batch", "n_threads", "chat_template", "warmup", "flash_attn", "kv_cache_type",
           "use_mmap", "use_mlock", "main_gpu", "tensor_split", "seed", "llama_kwargs")
KV_CACHE_TYPES = ("f16", "q8_0", "q4_0")
_PASSED_AS_IS = ("use_mmap", "use_mlock", "main_gpu", "tensor_split", "seed")


class LlamaCppLLM(LLMRuntime):
    def __init__(self, spec):
        super().__init__(spec)
        self.llm = None
        # One llama.cpp context decodes one prompt at a time. Concurrent callers
        # wait here instead of mixing their tokens into each other's replies.
        self._decode_lock = threading.Lock()

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(max_concurrency=1, languages=None, tools=False)

    def health(self) -> Health:
        return Health("ok") if self.llm is not None else Health("down", "model not loaded")

    async def load(self) -> None:
        from pathlib import Path

        options = self.spec.options
        path = Path(self.spec.model)
        if not path.is_file():
            raise ModelNotFound(f"GGUF model not found at {path}. Run: frun models pull")
        kwargs = llama_kwargs(options)
        kwargs["model_path"] = str(path)

        def build():
            import llama_cpp
            from llama_cpp import Llama

            if "kv_cache_type" in kwargs:
                cache_type = getattr(llama_cpp, f"GGML_TYPE_{kwargs.pop('kv_cache_type').upper()}")
                kwargs.setdefault("type_k", cache_type)
                kwargs.setdefault("type_v", cache_type)
            llm = Llama(**kwargs)
            template = options.get("chat_template")
            if template:
                from llama_cpp import llama_chat_format

                llm.chat_handler = llama_chat_format.Jinja2ChatFormatter(
                    template=template,
                    eos_token=llm._model.token_get_text(llm.token_eos()),
                    bos_token=llm._model.token_get_text(llm.token_bos()),
                    stop_token_ids=[llm.token_eos()],
                ).to_chat_handler()
            return llm

        self.llm = await asyncio.get_running_loop().run_in_executor(None, build)
        if options.get("warmup", True):
            async for _ in self.generate(LLMRequest(messages=[_user("Hi")], max_tokens=4)):
                pass

    async def close(self) -> None:
        llm, self.llm = self.llm, None
        if llm is not None:
            with self._decode_lock:  # never free the model under a running decode
                close = getattr(llm, "close", None)
                if close is not None:
                    close()

    async def generate(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        if not request.messages:
            raise InvalidRequest("messages must not be empty")
        if request.tools:
            raise InvalidRequest(
                "the llama_cpp runtime can't call tools (llama-cpp-python's tool support depends on the model's "
                "chat format). Serve the model with llama-server --jinja, vLLM or SGLang and use its URL")
        request.cancel.raise_if_cancelled()
        if self.llm is None:
            raise RuntimeFailure("model not loaded")

        llm = self.llm
        messages = [_to_openai(m) for m in request.messages]
        loop = asyncio.get_running_loop()
        tokens: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()  # set when the caller stops listening (barge-in, cancel, close)
        wanted = threading.Semaphore(0)  # released once each time the caller wants a token
        request.cancel.add_callback(stop.set)

        def wait_for_request() -> bool:
            while not wanted.acquire(timeout=0.05):
                if stop.is_set():
                    return False
            return not stop.is_set()

        def send(item):
            try:
                loop.call_soon_threadsafe(tokens.put_nowait, item)
            except RuntimeError:  # event loop already closed: nobody is listening
                stop.set()

        def decode():
            try:
                with self._decode_lock:
                    if stop.is_set():
                        return
                    stream = llm.create_chat_completion(
                        messages=messages,
                        max_tokens=request.max_tokens,
                        temperature=request.temperature,
                        top_p=request.top_p,
                        stop=list(request.stop) or None,
                        stream=True,
                    )
                    try:
                        while wait_for_request():
                            text, finish = "", None
                            while not text and finish is None:  # decode until there's something to hand over
                                chunk = next(stream, None)
                                if chunk is None:
                                    finish = "stop"
                                    break
                                choice = (chunk.get("choices") or [{}])[0]
                                text = (choice.get("delta") or {}).get("content") or ""
                                finish = choice.get("finish_reason")
                            send((text, finish))
                            if finish is not None:
                                return
                    finally:
                        close = getattr(stream, "close", None)
                        if close is not None:
                            close()
            except Exception as e:
                send(e)
            finally:
                send(_DONE)

        loop.run_in_executor(None, decode)
        produced = 0
        try:
            while True:
                wanted.release()  # ask the decode thread for the next token
                item = await tokens.get()
                if request.cancel.cancelled:
                    raise Cancelled(request.cancel.reason or "cancelled")
                if item is _DONE:
                    yield LLMChunk(finish_reason="stop", usage={"completion_tokens": produced})
                    return
                if isinstance(item, Exception):
                    raise RuntimeFailure(f"llama.cpp decode failed: {item}") from item
                text, finish = item
                if text:
                    produced += 1
                if finish is not None:
                    yield LLMChunk(text=text, finish_reason=finish, usage={"completion_tokens": produced})
                    return
                yield LLMChunk(text=text)
        finally:
            stop.set()  # finished, failed, or abandoned mid-reply: stop decoding


def usable_cpus(cgroup_root: str = "/sys/fs/cgroup") -> int:
    """The CPUs this process may really use: its CPU affinity, capped by a container's CPU quota.
    os.cpu_count() reports the host's CPUs, whatever the container is allowed."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # macOS has no affinity
        cpus = os.cpu_count() or 1
    quota = cgroup_cpu_quota(cgroup_root)
    if quota is not None:
        cpus = min(cpus, max(1, math.floor(quota)))
    return max(1, cpus)


def cgroup_cpu_quota(root: str = "/sys/fs/cgroup") -> Optional[float]:
    """The container's CPU limit in CPUs (cgroup v2 cpu.max, or v1 cfs_quota_us), or None."""
    try:
        v2 = Path(root, "cpu.max")
        if v2.is_file():
            limit, period = v2.read_text().split()[:2]
            return None if limit == "max" else int(limit) / int(period)
        for folder in ("cpu", "cpu,cpuacct"):
            quota_file = Path(root, folder, "cpu.cfs_quota_us")
            if quota_file.is_file():
                quota = int(quota_file.read_text())
                period = int(Path(root, folder, "cpu.cfs_period_us").read_text())
                return None if quota <= 0 else quota / period
    except (OSError, ValueError):
        return None
    return None


def llama_kwargs(options) -> Dict[str, Any]:
    """The arguments for llama_cpp.Llama, from the runtime's options. Raises InvalidRequest for bad values."""
    kwargs: Dict[str, Any] = {
        "n_ctx": options.get("n_ctx", 4096),
        "n_gpu_layers": options.get("n_gpu_layers", -1),
        "n_batch": options.get("n_batch", 512),
        "verbose": False,
    }
    # Threads for generating (n_threads) and for reading the prompt (n_threads_batch), never more
    # than the CPUs this process may use. llama-cpp-python's n_threads_batch defaults to
    # os.cpu_count(), the host's count: in a container with a CPU limit (a 10-CPU pod on a
    # 64-CPU host) that many threads get throttled and every reply took ~35 s instead of 0.06 s.
    cpus = usable_cpus()
    threads = min(int(options.get("n_threads") or cpus), cpus)
    kwargs["n_threads"] = threads
    kwargs["n_threads_batch"] = threads
    for name in _PASSED_AS_IS:
        if options.get(name) is not None:
            kwargs[name] = options[name]
    flash_attn = options.get("flash_attn")
    cache_type = options.get("kv_cache_type")
    if cache_type is not None:
        if cache_type not in KV_CACHE_TYPES:
            raise InvalidRequest(f"kv_cache_type is one of {', '.join(KV_CACHE_TYPES)}, got {cache_type!r}")
        if cache_type != "f16":
            if flash_attn is False:
                raise InvalidRequest(f'kv_cache_type="{cache_type}" needs flash attention; drop flash_attn=False '
                                     'or use kv_cache_type="f16"')
            flash_attn = True  # llama.cpp can't quantize the V cache without it
        kwargs["kv_cache_type"] = cache_type  # turned into type_k / type_v once llama_cpp is imported
    if flash_attn is not None:
        kwargs["flash_attn"] = bool(flash_attn)
    extra = options.get("llama_kwargs") or {}
    if not isinstance(extra, dict):
        raise InvalidRequest(f"llama_kwargs takes a dict of llama_cpp.Llama arguments, got {type(extra).__name__}")
    if "model_path" in extra:
        raise InvalidRequest("llama_kwargs can't set model_path; name the model instead")
    kwargs.update(extra)
    return kwargs


def _user(text: str):
    from fusion_runtime.contract import Message

    return Message(role="user", content=text)


def _to_openai(message) -> Dict[str, Optional[str]]:
    out = {"role": message.role, "content": message.content}
    if message.name:
        out["name"] = message.name
    if message.tool_call_id:
        out["tool_call_id"] = message.tool_call_id
    return out
