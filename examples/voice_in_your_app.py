#!/usr/bin/env python3
"""Talk to your own agent, with fusion-runtime-core alone: no server, no agent file.

    pip install "fusion-runtime-core[speech,audio]" openai
    python3 examples/voice_in_your_app.py

It uses this machine's microphone and speakers; you can talk over the agent, with or without
headphones. Whisper and Kokoro are downloaded the first time (about 400 MB, from Hugging Face).
On Linux, the microphone and speakers also need `sudo apt install libportaudio2`.

The brain is an LLM behind any OpenAI-compatible API: Ollama on this machine by default, or
wherever LLM_URL, LLM_MODEL and LLM_API_KEY point. Put your own agent there instead: a function
that yields text, or a compiled LangGraph graph as it is (`Voice(brain=graph, ...)`).
"""
import os

from openai import AsyncOpenAI

from fusion_runtime_core import Voice

llm = AsyncOpenAI(base_url=os.environ.get("LLM_URL", "http://localhost:11434/v1"),
                  api_key=os.environ.get("LLM_API_KEY", "unused"))


async def brain(messages):
    """The conversation so far in, the reply out, in pieces: it's spoken a sentence at a time."""
    reply = await llm.chat.completions.create(
        model=os.environ.get("LLM_MODEL", "llama3.1:8b"), stream=True,
        messages=[{"role": m.role, "content": m.content} for m in messages])
    async for chunk in reply:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


voice = Voice(
    brain=brain,
    stt="whisper-tiny.en",
    tts="kokoro-v1.0",
    voice="af_heart",
    greeting="Hi, this is Corner Cafe. How can I help?",
    instructions="You answer the phone at Corner Cafe, open 9 to 6 every day. One or two short sentences.",
)

if __name__ == "__main__":
    voice.talk()
