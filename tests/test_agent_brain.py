"""Agent(brain=...): an agent someone already has answers, and fusion does the voice around it.

The agent file is written the same way; only `brain=` takes the place of `prompt=` and `llm=`.
"""
import pytest
from fusion_runtime.agent import DEFAULT_PROMPT, LLM, Agent, AgentError, load_agent
from fusion_runtime.cli.app import app
from fusion_runtime.engine import PipelineOrchestrator
from typer.testing import CliRunner

from fusion_runtime_core.brain import BrainLLM

cli = CliRunner()


async def shop_agent(messages):
    yield f"You said {messages[-1].content}."


BRAIN_FILE = '''
from fusion_runtime import Agent, TTS, Turns

async def shop_agent(messages):
    yield "Hello."

agent = Agent(name="shop", brain=shop_agent, tts=TTS("kokoro-v1.0", voice="af_heart"), turns=Turns(wait_ms=700))
'''


def _no_server(monkeypatch):
    calls = {}
    monkeypatch.setattr("fusion_runtime.cli.up._serve", lambda *a, **k: calls.update(k))
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.setattr("fusion_runtime.catalog.is_installed", lambda entry, root: True)
    return calls


def test_a_function_brain_takes_the_place_of_prompt_and_llm():
    agent = Agent(name="shop", brain=shop_agent, stt="whisper-tiny.en")
    config = agent.config({})
    assert config.llm.runtime == "brain" and config.llm.model == "shop_agent"
    assert agent.instructions == ""  # no prompt of fusion's in front of the agent's own
    described = agent.describe()
    assert described["brain"] == "shop_agent" and "llm" not in described and "prompt_chars" not in described
    runtime = agent.brain_runtime()
    assert isinstance(runtime, BrainLLM) and runtime.spec.model == "shop_agent"


def test_an_agent_with_a_prompt_and_model_is_unchanged():
    agent = Agent(prompt="You take orders.", llm=LLM("qwen2.5-0.5b-q4"))
    assert agent.brain is None and agent.brain_runtime() is None
    assert agent.instructions == "You take orders." and agent.config({}).llm.runtime != "brain"
    assert "brain" not in agent.describe()


def test_a_function_brain_can_still_be_given_a_prompt():
    agent = Agent(brain=shop_agent, prompt="Be brief.")
    assert agent.instructions == "Be brief."


def test_what_a_brain_cant_be_given_is_explained():
    with pytest.raises(AgentError, match="in place of llm="):
        Agent(brain=shop_agent, llm=LLM("qwen2.5-0.5b-q4"))

    def lookup(order_id: str) -> str:
        """Find an order."""
        return "shipped"

    with pytest.raises(AgentError, match="its own tools"):
        Agent(brain=shop_agent, tools=[lookup])
    with pytest.raises(AgentError, match="compiled LangGraph graph or a function"):
        Agent(brain="my_agent")


def test_the_environment_cant_quietly_swap_a_brain_for_a_model():
    agent = Agent(brain=shop_agent)
    with pytest.raises(AgentError, match="unset FUSION_LLM_URL"):
        agent.config({"FUSION_LLM_URL": "http://localhost:8002/v1"})
    assert agent.config({"FUSION_TURN_WAIT_MS": "700"}).llm.runtime == "brain"


def test_a_langgraph_graph_is_a_brain_and_keeps_its_own_prompt():
    pytest.importorskip("langgraph")
    from langchain_core.messages import AIMessage
    from langgraph.graph import END, START, MessagesState, StateGraph

    async def node(state):
        return {"messages": [AIMessage(content="Hi.")]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", node)
    graph.add_edge(START, "agent")
    graph.add_edge("agent", END)
    compiled = graph.compile(name="cafe")
    agent = Agent(brain=compiled)
    assert agent.brain_name() == "cafe" and agent.config({}).llm.model == "cafe"
    assert isinstance(agent.brain_runtime(), BrainLLM)
    with pytest.raises(AgentError, match="put the prompt in your graph"):
        Agent(brain=compiled, prompt="You run a cafe.")
    assert Agent(brain=compiled, prompt=DEFAULT_PROMPT).instructions == ""


async def test_the_engine_uses_the_brain_and_resolves_no_model_for_it():
    agent = Agent(brain=shop_agent)
    brain = agent.brain_runtime()
    engine = PipelineOrchestrator(agent.config({}), llm=brain)
    await engine._load_runtime("llm")
    assert engine.llm is brain and "llm" not in engine.resolved_models


def test_frun_up_starts_a_brain_agent_with_no_llm_to_download_or_start(tmp_path, monkeypatch):
    monkeypatch.setenv("FUSION_AGENT", "")
    calls = _no_server(monkeypatch)
    path = tmp_path / "agent.py"
    path.write_text(BRAIN_FILE)
    result = cli.invoke(app, ["up", str(path), "--port", "8124"])
    assert result.exit_code == 0, result.output
    assert "Brain: shop_agent" in result.output and "700 ms of silence" in result.output
    assert calls["port"] == 8124


def test_a_brain_agent_needs_only_its_speech_models(tmp_path, monkeypatch):
    monkeypatch.setenv("FUSION_MODEL_DIR", str(tmp_path / "empty"))
    path = tmp_path / "agent.py"
    path.write_text(BRAIN_FILE)
    result = cli.invoke(app, ["up", str(path)])
    assert result.exit_code == 1
    needed = result.output.split("installed:")[1].split("\n")[0]
    assert "kokoro" in needed and "qwen" not in needed


def test_the_server_starts_the_conversation_with_the_brains_instructions(tmp_path, monkeypatch):
    from fusion_runtime import server

    path = tmp_path / "agent.py"
    path.write_text(BRAIN_FILE)
    monkeypatch.setattr(server, "agent", load_agent(path))
    assert server.agent.instructions == ""
