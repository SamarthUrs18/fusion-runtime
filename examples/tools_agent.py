#!/usr/bin/env python3
"""A voice agent that looks things up while the caller waits. Run it with:

    export FUSION_LLM_ENGINE_ENV=~/vllm-env    # where vLLM is installed (see the README)
    frun up examples/tools_agent.py           # starts vLLM on port 8002, then the agent on 8000
    frun talk                                 # in another terminal

A tool is an ordinary function. The model sees its name, its docstring and its
parameters; when it calls one, the function runs and the model answers with
what it returned. Anything it says first ("Let me check.") is spoken while the
tool runs, and talking over the wait cancels it.

Tool calling needs an LLM server that supports it (vLLM, SGLang, llama-server
with --jinja, or a hosted API); the in-process llama.cpp runtime can't.
"""
from typing import Literal

from fusion_runtime import LLM, STT, TTS, Agent, Turns, tool

# Stand-ins for your real systems: an order database, a shipping API.
ORDERS = {
    "1042": {"status": "shipped", "carrier": "BlueDart", "arriving": "Thursday"},
    "1043": {"status": "packing", "carrier": None, "arriving": "next week"},
}


def digits(spoken: str) -> str:
    """Speech-to-text writes numbers its own way: "1,042", "#1042", "10 42". Keep the digits."""
    return "".join(ch for ch in spoken if ch.isdigit())


@tool
async def order_status(order_id: str) -> dict:
    """Look up where an order is and when it will arrive.

    Args:
        order_id: The order number, digits only, as the caller reads it out.
    """
    order = ORDERS.get(digits(order_id))
    if order is None:
        return {"found": False, "hint": "ask the caller to read the number again"}
    return {"found": True, **order}


@tool(timeout_s=5)
def change_delivery(order_id: str, when: Literal["morning", "afternoon", "evening"]) -> str:
    """Move an order's delivery to a different time of day. Only when the caller has asked for it to be
    moved, and said when.

    Args:
        order_id: The order number.
        when: The part of the day the caller wants it delivered.
    """
    # An ordinary (not async) function runs on a worker thread, so a blocking
    # client library is fine here.
    order_id = digits(order_id)
    if order_id not in ORDERS:
        return "no such order"
    return f"delivery for {order_id} moved to the {when}"


agent = Agent(
    name="shopkart-orders",
    prompt=(
        "You are the order line for ShopKart. Use the tools to check orders and change deliveries; "
        "never guess an order's status. When you need to look something up, call the tool right away. "
        "You can only look up an order by its number: if the caller doesn't know it, say so. "
        "If the caller asks something unrelated, answer briefly and kindly, then ask how you can help "
        "with their order. Keep every answer to one short sentence. "
        # Without this, Qwen 7B often said "Let me check" and stopped without calling the tool, and
        # the line went quiet until the caller spoke: 1-3 calls in 20 on turns from real calls; 20 in 20 with it
        "Never say you are checking or looking something up without calling the tool in that same reply: "
        "call it, then answer with what it returns."
    ),
    stt=STT("whisper-small"),
    # frun up starts vLLM for this model (port 8002, 60% of the GPU, Qwen's tool-call format,
    # since the agent has tools) before loading speech, and stops it on exit.
    llm=LLM("vllm:hf:Qwen/Qwen2.5-7B-Instruct-AWQ", max_tokens=200, max_tool_rounds=3),
    tts=TTS("kokoro-v1.0", voice="af_heart"),
    turns=Turns(wait_ms=500, interrupt_after_ms=300),
    tools=[order_status, change_delivery],
    greeting="Hi, this is ShopKart. Which order can I help you with?",
    profile="production",  # speech on the GPU; the development profile (for laptops) keeps Whisper on the CPU
)
