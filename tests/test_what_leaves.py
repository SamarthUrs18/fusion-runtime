"""`frun up` says where each part of a call goes: on this machine, or to whom."""
import pytest
from fusion_runtime.agent import LLM, STT, TTS, Agent
from fusion_runtime.cli import app, up
from fusion_runtime.telemetry import ListSink, telemetry
from typer.testing import CliRunner

GROQ = "https://api.groq.com/openai/v1"
GPT = LLM(GROQ, model_name="gpt-oss", api_key_env="GROQ_KEY")


def screen(**models):
    """What the start screen says: (its rows, where calls go)."""
    profile = Agent(prompt="p", **models).config()
    rows, notes = up._banner_rows(profile, profile.llm, None, "agent.py", None, None, "off", "localhost", 8000, "frun talk")
    return dict(rows), ", ".join(notes[:-1])


def test_an_llm_named_by_its_address_is_not_said_to_run_here():
    """1 Jan: an agent on Groq was shown as running "in this process", and Groq wasn't among those who get the call."""
    rows, goes = screen(llm=GPT, stt=STT("sarvam:saaras:v4"), tts=TTS("elevenlabs:eleven_flash_v2_5", voice="v"))
    assert rows["llm"] == f"gpt-oss at {GROQ}"
    assert rows["speech"] == "saaras:v4 by Sarvam · eleven_flash_v2_5 by ElevenLabs"
    assert goes == ("callers' audio goes to Sarvam, the conversation goes to api.groq.com as text, "
                    "the agent's words go to ElevenLabs")


def test_speech_named_by_its_address_is_said_too():
    rows, goes = screen(stt=STT(GROQ, model_name="whisper"), tts=TTS(GROQ, model_name="orpheus", voice="a"),
                        llm=LLM("qwen2.5-0.5b-q4"))
    assert rows["speech"] == f"whisper at {GROQ} · orpheus at {GROQ}" and "in this process" in rows["llm"]
    assert goes == "callers' audio goes to api.groq.com, the agent's words go to api.groq.com"


@pytest.mark.parametrize("llm, shown, goes", [
    (LLM("http://localhost:8080/v1", model_name="qwen"), "qwen at http://localhost:8080/v1", ""),
    (LLM("vllm:hf:Org/Model"), "Org/Model at http://localhost:8001/v1", ""),
    (LLM("http://10.0.0.5:8000/v1", model_name="qwen"), "qwen at http://10.0.0.5:8000/v1",
     "the conversation goes to 10.0.0.5 as text"),  # your own, maybe, but it leaves this machine
    (LLM("qwen2.5-0.5b-q4"), "qwen2.5-0.5b-q4 · in this process", ""),
])
def test_models_on_this_machine_send_nothing_out(llm, shown, goes):
    rows, said = screen(llm=llm)
    if "vllm" not in str(llm):  # its default port may change
        assert rows["llm"] == shown
    assert said == goes and ("in this process" in rows["llm"]) is ("in this process" in shown)


def test_only_a_model_in_this_process_gets_the_advice_about_few_callers():
    assert up._runs_in_process(Agent(prompt="p", llm=LLM("qwen2.5-0.5b-q4")).config().llm)
    assert not up._runs_in_process(Agent(prompt="p", llm=GPT).config().llm)


@pytest.mark.parametrize("log_format", ["pretty", "json"])
def test_the_plain_and_json_start_lines_say_it_too(monkeypatch, tmp_path, log_format):
    for name in ("FUSION_CONFIG", "FUSION_AGENT", "FUSION_LLM_URL", "FUSION_LLM_MODEL", "FUSION_LOG_FORMAT"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("GROQ_KEY", "secret-value")
    monkeypatch.setattr("fusion_runtime.cli.up._serve", lambda *a, **k: None)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    path = tmp_path / "agent.py"
    path.write_text("from fusion_runtime import Agent, LLM, STT, TTS\n"
                    f"S = dict(api_key_env='GROQ_KEY')\nagent = Agent(prompt='p', llm=LLM('{GROQ}', model_name='gpt-oss', **S),\n"
                    f"  stt=STT('{GROQ}', model_name='whisper', **S), tts=TTS('{GROQ}', model_name='orpheus', voice='a', **S))\n")
    sink = ListSink()
    telemetry.add_sink(sink)
    try:
        result = CliRunner().invoke(app, ["up", str(path), "--log-format", log_format])
    finally:
        telemetry.remove_sink(sink)
    assert result.exit_code == 0, result.output
    assert "secret-value" not in result.output
    if log_format == "json":
        event = next(e for e in sink.events if e.name == "frun.up").attrs
        assert event["llm"] == "gpt-oss" and event["llm_url"] == GROQ and "llm_in_process" not in event
        assert event["calls_go_to"] == dict.fromkeys(("stt", "llm", "tts"), "api.groq.com")
    else:
        assert f"LLM: gpt-oss at {GROQ} (key from $GROQ_KEY)" in result.output
        assert "Leaves this machine: callers' audio goes to api.groq.com, the conversation goes to" in result.output
