#!/usr/bin/env python3
"""An agent you already have, given a voice. Run it with:

    pip install langchain langchain-openai          # the agent's own libraries, not fusion's
    frun up examples/langgraph_agent.py
    frun talk                                       # in another terminal

Everything above `agent = Agent(...)` is ordinary LangGraph, the same code you'd write for a
chat window: the model, the tools, the prompt and the memory are the agent's. `brain=graph`
is the only line about voice. fusion hears when the caller has finished, speaks the reply as it
streams (the words only: not tool calls or results), stops when they talk over it, and keeps the
graph's memory in step with what they actually heard.

The model is any OpenAI-compatible server: Ollama, llama-server, vLLM, or a hosted API with a key
(AGENT_LLM_URL=https://api.openai.com/v1 AGENT_LLM_MODEL=gpt-4o-mini, and OPENAI_API_KEY set).
"""
import os

from fusion_runtime import STT, TTS, Agent, Turns
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

ORDERS = {"1042": "shipped, arriving Thursday", "1043": "being packed, arriving next week"}


@tool
def order_status(order_id: str) -> str:
    """Look up where an order is and when it will arrive.

    Args:
        order_id: The order number, digits only.
    """
    return ORDERS.get("".join(ch for ch in order_id if ch.isdigit()), "no order with that number")


model = ChatOpenAI(
    base_url=os.getenv("AGENT_LLM_URL", "http://localhost:11434/v1"),  # Ollama's address
    model=os.getenv("AGENT_LLM_MODEL", "llama3.1:8b"),
    api_key=os.getenv("OPENAI_API_KEY", "unused"),  # a local server ignores it
    temperature=0.3,
    max_tokens=200,
)

graph = create_agent(
    model,
    tools=[order_status],
    system_prompt=(
        "You are the order line for ShopKart. Use the tool to check orders; never guess. "
        "Keep every answer to one short sentence: it is spoken on a call."
    ),
    checkpointer=InMemorySaver(),  # memory per call; a server would use a persistent checkpointer
    name="shopkart",
)

agent = Agent(
    brain=graph,
    greeting="Hi, this is ShopKart. Which order can I help you with?",
    stt=STT("whisper-tiny.en"),
    tts=TTS("kokoro-v1.0", voice="af_heart"),
    turns=Turns(wait_ms=500, interrupt_after_ms=300),
)
