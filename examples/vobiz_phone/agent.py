"""An agent that answers calls from a phone company fusion doesn't know: see vobiz.py, next to this file.

    export VOBIZ_AUTH_TOKEN=...
    frun up examples/vobiz_phone/agent.py
"""
from fusion_runtime import Agent
from vobiz import Vobiz

agent = Agent(
    prompt="You answer the phone for a furniture shop that delivers every day. Keep answers to a sentence or two.",
    greeting="Hello, thanks for calling. How can I help?",
    phone=[Vobiz()],
)
