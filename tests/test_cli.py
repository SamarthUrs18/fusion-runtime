"""`frun` CLI: argument parsing, and staying light enough that --help is instant."""
import json
import subprocess
import sys

import pytest
from fusion_runtime.cli.app import app
from fusion_runtime.cli.version import package_version
from typer.testing import CliRunner

runner = CliRunner()

# Modules that must never load just to parse arguments or print help.
HEAVY_MODULES = [
    "numpy", "pydantic", "scipy", "torch", "torchaudio", "faster_whisper",
    "ctranslate2", "llama_cpp", "onnxruntime", "kokoro_onnx", "fastapi", "uvicorn",
]


def test_help_lists_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "version" in result.output


def test_no_args_shows_help():
    result = runner.invoke(app, [])
    assert "Usage" in result.output


def test_config_falls_back_to_the_environment(monkeypatch):
    """FUSION_CONFIG was read by the server and then overwritten by this command,
    so a container started with it quietly ran development: a 0.5B on CPU."""
    monkeypatch.setattr("fusion_runtime.cli.up._serve", lambda *a, **k: None)
    monkeypatch.setattr("fusion_runtime.cli._checks.missing_models", lambda *a, **k: [])
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)

    monkeypatch.setenv("FUSION_CONFIG", "production")
    assert runner.invoke(app, ["up"]).exit_code == 0
    assert os.environ["FUSION_CONFIG"] == "production"

    # an explicit flag still wins over the variable
    assert runner.invoke(app, ["up", "--config", "development"]).exit_code == 0
    assert os.environ["FUSION_CONFIG"] == "development"

    # and a value that isn't a profile is refused by name, not ignored
    monkeypatch.setenv("FUSION_CONFIG", "nonsense")
    result = runner.invoke(app, ["up"])
    assert result.exit_code != 0 and "isn't a profile" in result.output


def test_version_flag_matches_the_subcommand():
    """`--version` is what people type first; it used to be "No such option"."""
    for argv in (["--version"], ["-V"], ["version"]):
        result = runner.invoke(app, argv)
        assert result.exit_code == 0, argv
        assert result.output.strip() == f"fusion-runtime {package_version()}", argv


def test_version_prints_package_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"fusion-runtime {package_version()}"


def test_unknown_command_fails():
    result = runner.invoke(app, ["no-such-command"])
    assert result.exit_code != 0


def test_importing_cli_loads_no_heavy_modules():
    code = (
        "import sys, json; import fusion_runtime.cli; "
        f"print(json.dumps([m for m in {HEAVY_MODULES!r} if m in sys.modules]))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == []


def test_module_entry_point_runs():
    out = subprocess.run(
        [sys.executable, "-m", "fusion_runtime.cli", "version"],
        capture_output=True, text=True,
    )
    assert out.returncode == 0
    assert out.stdout.startswith("fusion-runtime ")


def test_package_exports_still_importable():
    from fusion_runtime import DEVELOPMENT_CONFIG, PipelineOrchestrator, run_single_turn

    assert DEVELOPMENT_CONFIG.llm.model
    assert callable(run_single_turn) and PipelineOrchestrator


def test_unknown_package_attribute_raises():
    import fusion_runtime
    import pytest

    with pytest.raises(AttributeError):
        _ = fusion_runtime.does_not_exist


# ---- frun models -------------------------------------------------------------

import fusion_runtime.catalog as catalog_pkg
from fusion_runtime.catalog import download as download_mod


def _empty_model_env(tmp_path, monkeypatch):
    monkeypatch.setenv("FUSION_MODEL_DIR", str(tmp_path / "models"))


def _record_pulls(monkeypatch, fail=None):
    pulled = []

    def fake_pull(entry, root, force=False, log=print):
        if fail:
            raise download_mod.DownloadError(fail)
        pulled.append(entry.id)

    monkeypatch.setattr(download_mod, "pull", fake_pull)
    monkeypatch.setattr(download_mod, "check_disk_space", lambda needed, root: None)
    return pulled


def test_models_list_shows_missing_and_how_to_fix(tmp_path, monkeypatch):
    _empty_model_env(tmp_path, monkeypatch)
    result = runner.invoke(app, ["models", "list"])
    assert result.exit_code == 0
    assert "qwen2.5-7b-q4" in result.output and "missing" in result.output
    assert "(FUSION_MODEL_DIR)" in result.output
    assert "Run: frun models pull --config production" in result.output


def test_models_pull_defaults_to_development_profile(tmp_path, monkeypatch):
    _empty_model_env(tmp_path, monkeypatch)
    pulled = _record_pulls(monkeypatch)
    result = runner.invoke(app, ["models", "pull"])
    assert result.exit_code == 0, result.output
    assert pulled == ["whisper-tiny.en", "qwen2.5-0.5b-q4", "kokoro-v1.0"]


def test_models_pull_vad_has_nothing_to_download(tmp_path, monkeypatch):
    """Silero ships inside fusion-runtime-core; --vad still works, for old scripts, and fetches nothing."""
    _empty_model_env(tmp_path, monkeypatch)
    pulled = _record_pulls(monkeypatch)
    result = runner.invoke(app, ["models", "pull", "--vad"])
    assert result.exit_code == 0, result.output
    assert pulled == [] and "nothing to download" in result.output


def test_models_pull_stage_flag_uses_chosen_profile(tmp_path, monkeypatch):
    _empty_model_env(tmp_path, monkeypatch)
    pulled = _record_pulls(monkeypatch)
    result = runner.invoke(app, ["models", "pull", "--llm", "--config", "production"])
    assert result.exit_code == 0, result.output
    assert pulled == ["qwen2.5-7b-q4"]


def test_models_pull_by_id(tmp_path, monkeypatch):
    _empty_model_env(tmp_path, monkeypatch)
    pulled = _record_pulls(monkeypatch)
    result = runner.invoke(app, ["models", "pull", "kokoro-v1.0"])
    assert result.exit_code == 0, result.output
    assert pulled == ["kokoro-v1.0"]


def test_models_pull_skips_installed(tmp_path, monkeypatch):
    _empty_model_env(tmp_path, monkeypatch)
    pulled = _record_pulls(monkeypatch)
    monkeypatch.setattr(catalog_pkg, "is_installed", lambda entry, root: True)
    result = runner.invoke(app, ["models", "pull"])
    assert result.exit_code == 0
    assert pulled == []
    assert "already installed" in result.output


def test_models_pull_unknown_id_fails(tmp_path, monkeypatch):
    _empty_model_env(tmp_path, monkeypatch)
    result = runner.invoke(app, ["models", "pull", "nope"])
    assert result.exit_code == 1
    assert "Unknown model: nope" in result.output


def test_models_pull_reports_download_failure(tmp_path, monkeypatch):
    _empty_model_env(tmp_path, monkeypatch)
    _record_pulls(monkeypatch, fail="whisper-tiny.en: download failed: ConnectionError")
    result = runner.invoke(app, ["models", "pull", "--whisper"])
    assert result.exit_code == 1
    assert "download failed" in result.output and "run the same command again" in result.output


def test_models_pull_refuses_without_disk_space(tmp_path, monkeypatch):
    _empty_model_env(tmp_path, monkeypatch)

    def no_space(needed, root):
        raise download_mod.NotEnoughDiskSpace("Need 4.7 GB but only 1.0 GB is free")

    monkeypatch.setattr(download_mod, "check_disk_space", no_space)
    result = runner.invoke(app, ["models", "pull", "--llm", "--config", "production"])
    assert result.exit_code == 1
    assert "only 1.0 GB is free" in result.output


# ---- frun up -----------------------------------------------------------------

import socket


def _all_models_installed(monkeypatch):
    monkeypatch.setattr(catalog_pkg, "is_installed", lambda entry, root: True)


def _record_uvicorn(monkeypatch):
    calls = []
    monkeypatch.setattr("fusion_runtime.cli.up._serve", lambda app_path, on_abort, **kw: calls.append((app_path, kw)))
    return calls


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_up_starts_server_with_chosen_profile(monkeypatch):
    _all_models_installed(monkeypatch)
    calls = _record_uvicorn(monkeypatch)
    monkeypatch.delenv("FUSION_CONFIG", raising=False)
    port = _free_port()
    result = runner.invoke(app, ["up", "--port", str(port), "--config", "production"])
    assert result.exit_code == 0, result.output
    assert calls == [("fusion_runtime.server:app",
                      {"host": "127.0.0.1", "port": port, "workers": 1, "log_level": "info",
                       "ws_max_size": 1024 * 1024,  # oversized frames refused before buffering
                       "ws_per_message_deflate": False})]
    assert os.environ["FUSION_CONFIG"] == "production"
    assert f"frun talk --url ws://localhost:{port}/v1/voice/ws" in result.output


def test_up_default_port_suggests_plain_talk(monkeypatch):
    _all_models_installed(monkeypatch)
    _record_uvicorn(monkeypatch)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.delenv("FUSION_CONFIG", raising=False)
    result = runner.invoke(app, ["up"])
    assert "run `frun talk` in another terminal" in result.output


def test_up_refuses_when_models_missing(tmp_path, monkeypatch):
    _empty_model_env(tmp_path, monkeypatch)
    calls = _record_uvicorn(monkeypatch)
    result = runner.invoke(app, ["up", "--config", "production"])
    assert result.exit_code == 1
    assert "qwen2.5-7b-q4" in result.output
    assert "Run: frun models pull --config production" in result.output
    assert calls == []


def test_up_warns_when_something_else_holds_the_port_over_ipv6(monkeypatch):
    _all_models_installed(monkeypatch)
    _record_uvicorn(monkeypatch)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_answers_over_ipv6", lambda port: True)
    monkeypatch.delenv("FUSION_CONFIG", raising=False)
    result = runner.invoke(app, ["up"])
    assert result.exit_code == 0
    assert "IPv6" in result.output and "lsof" in result.output


def test_talk_says_when_another_program_answers(monkeypatch):
    import websockets
    from fusion_runtime.cli import _talk_client

    class Boom:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            raise websockets.exceptions.InvalidMessage("did not receive a valid HTTP response")

        async def __aexit__(self, *a):
            return False

    monkeypatch.setattr(_talk_client.websockets, "connect", Boom)
    monkeypatch.setattr("fusion_runtime.cli.talk._audio_available", lambda: True)
    result = runner.invoke(app, ["talk"])
    assert result.exit_code == 1
    assert "isn't fusion-runtime" in result.output and "lsof" in result.output


def test_talk_defaults_to_ipv4(monkeypatch):
    from fusion_runtime.cli import talk as talk_module

    assert talk_module.DEFAULT_URL.startswith("ws://127.0.0.1:")  # not "localhost": that is IPv6 first on macOS


def test_up_refuses_busy_port(monkeypatch):
    _all_models_installed(monkeypatch)
    calls = _record_uvicorn(monkeypatch)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        result = runner.invoke(app, ["up", "--port", str(port)])
    assert result.exit_code == 1
    assert f"port {port} is already in use" in result.output
    assert calls == []


def test_up_refuses_to_expose_an_unprotected_server(monkeypatch):
    """Reachable from other machines with no keys is somebody else's GPU, so this
    is a refusal rather than a warning."""
    _all_models_installed(monkeypatch)
    _record_uvicorn(monkeypatch)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.delenv("FUSION_CONFIG", raising=False)
    monkeypatch.setenv("FUSION_ACCEPTED_KEYS", "")  # empty, not absent: a .env would fill it in
    result = runner.invoke(app, ["up", "--host", "0.0.0.0"])
    assert result.exit_code == 1
    assert "frun key new" in result.output


def test_up_starts_on_a_public_address_once_a_key_is_set(monkeypatch):
    from fusion_runtime.security import new_key

    _all_models_installed(monkeypatch)
    _record_uvicorn(monkeypatch)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.delenv("FUSION_CONFIG", raising=False)
    monkeypatch.setenv("FUSION_ACCEPTED_KEYS", new_key())
    result = runner.invoke(app, ["up", "--host", "0.0.0.0"])
    assert result.exit_code == 0, result.output
    assert "Auth: on (1 key)" in result.output


def test_up_names_the_variable_mixup_when_only_the_client_key_is_set(monkeypatch):
    """The two do different jobs, and only one of them protects a server."""
    from fusion_runtime.security import new_key

    _all_models_installed(monkeypatch)
    _record_uvicorn(monkeypatch)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.delenv("FUSION_CONFIG", raising=False)
    monkeypatch.setenv("FUSION_ACCEPTED_KEYS", "")
    monkeypatch.setenv("FUSION_API_KEY", new_key())
    result = runner.invoke(app, ["up", "--host", "0.0.0.0"])
    assert result.exit_code == 1
    assert "FUSION_API_KEY is set, but that is the key a client sends" in result.output


def test_up_says_when_it_is_answering_localhost_only(monkeypatch):
    _all_models_installed(monkeypatch)
    _record_uvicorn(monkeypatch)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.delenv("FUSION_CONFIG", raising=False)
    monkeypatch.setenv("FUSION_ACCEPTED_KEYS", "")  # empty, not absent: a .env would fill it in
    result = runner.invoke(app, ["up"])
    assert "localhost only" in result.output


# ---- frun talk ---------------------------------------------------------------

import os

from fusion_runtime.cli import _talk_client


class _FakeClient:
    instances = []
    raise_on_run = None

    def __init__(self, uri, echo_cancellation, verbose=False, key=None):
        self.uri, self.echo_cancellation, self.verbose, self.key = uri, echo_cancellation, verbose, key
        _FakeClient.instances.append(self)

    async def run(self):
        if _FakeClient.raise_on_run:
            raise _FakeClient.raise_on_run


def _fake_client(monkeypatch, raise_on_run=None):
    _FakeClient.instances, _FakeClient.raise_on_run = [], raise_on_run
    monkeypatch.setattr(_talk_client, "VoiceChatClient", _FakeClient)
    monkeypatch.setattr("fusion_runtime.cli.talk._audio_available", lambda: True)
    monkeypatch.delenv("FUSION_AEC", raising=False)


def test_talk_passes_url_and_echo_cancellation(monkeypatch):
    _fake_client(monkeypatch)
    result = runner.invoke(app, ["talk", "--url", "ws://box:9000/v1/voice/ws", "--no-aec"])
    assert result.exit_code == 0, result.output
    client, = _FakeClient.instances
    assert (client.uri, client.echo_cancellation) == ("ws://box:9000/v1/voice/ws", False)


def test_talk_takes_an_http_address_too(monkeypatch):
    _fake_client(monkeypatch)
    result = runner.invoke(app, ["talk", "--url", "http://box:9000"])
    assert result.exit_code == 0, result.output
    assert _FakeClient.instances[-1].uri == "ws://box:9000/v1/voice/ws"


def test_talk_echo_cancellation_on_by_default_and_env_can_disable(monkeypatch):
    _fake_client(monkeypatch)
    runner.invoke(app, ["talk"])
    assert _FakeClient.instances[-1].echo_cancellation is True
    monkeypatch.setenv("FUSION_AEC", "0")
    runner.invoke(app, ["talk"])
    assert _FakeClient.instances[-1].echo_cancellation is False


def test_talk_explains_when_server_is_not_running(monkeypatch):
    _fake_client(monkeypatch, raise_on_run=ConnectionRefusedError(61, "Connection refused"))
    result = runner.invoke(app, ["talk"])
    assert result.exit_code == 1
    assert "Is the server running?" in result.output and "frun up" in result.output


def test_talk_without_audio_extra_says_how_to_install(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_sounddevice(name, *args, **kwargs):
        if name == "sounddevice":
            raise ImportError("No module named 'sounddevice'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sounddevice)
    result = runner.invoke(app, ["talk"])
    assert result.exit_code == 1
    assert "pip install 'fusion-runtime[talk]'" in result.output


def test_version_comes_only_from_pyproject():
    import tomllib
    from pathlib import Path

    import fusion_runtime
    from fusion_runtime.server import app as server_app

    declared = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())["project"]["version"]
    assert fusion_runtime.__version__ == declared
    assert package_version() == declared
    assert server_app.version == declared


def _gpu_machine(monkeypatch, present: bool):
    """Whether frun up sees nvidia-smi, whatever machine the tests run on."""
    import shutil

    real = shutil.which
    monkeypatch.setattr("fusion_runtime.cli.up.shutil.which",
                        lambda name, *a, **kw: ("/usr/bin/nvidia-smi" if present else None)
                        if name == "nvidia-smi" else real(name, *a, **kw))


def test_up_passes_log_settings_to_the_server(monkeypatch):
    _all_models_installed(monkeypatch)
    _gpu_machine(monkeypatch, present=False)  # a GPU adds a note (the test below)
    calls = _record_uvicorn(monkeypatch)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.delenv("FUSION_CONFIG", raising=False)  # not a legal profile name
    for var in ("FUSION_LOG_FORMAT", "FUSION_LOG_LEVEL", "FUSION_LOG_CONTENT"):
        monkeypatch.setenv(var, "unset-before-test")
    from fusion_runtime.telemetry import ListSink, telemetry

    sink = ListSink()
    telemetry.add_sink(sink)
    try:
        result = runner.invoke(app, ["up", "--log-format", "json", "--log-level", "debug", "--log-content"])
    finally:
        telemetry.remove_sink(sink)
    assert result.exit_code == 0, result.output
    assert (os.environ["FUSION_LOG_FORMAT"], os.environ["FUSION_LOG_LEVEL"], os.environ["FUSION_LOG_CONTENT"]) == ("json", "debug", "1")
    assert calls[0][1]["log_level"] == "warning"  # JSON mode keeps uvicorn's own text logs quiet
    # No plain lines, so a container's log is all JSON; the start-up facts are events instead,
    # and the content warning is still said
    assert all(json.loads(line) for line in result.output.splitlines() if line.strip())
    assert [e.name for e in sink.events] == ["frun.up", "logs.content_on"]
    assert sink.events[0].attrs["log_content"] is True and sink.events[1].level == "warning"
    assert "writes what users say" in sink.events[1].attrs["hint"]


def test_up_json_logs_stay_all_json_on_a_gpu_machine(monkeypatch):
    # On a GPU, with the LLM in this process, frun up says it suits about 4 callers. That was a plain
    # line even with --log-format json, so a container's log wasn't all JSON (found on a 4090 pod).
    _all_models_installed(monkeypatch)
    _gpu_machine(monkeypatch, present=True)
    _record_uvicorn(monkeypatch)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.delenv("FUSION_CONFIG", raising=False)
    for var, value in (("FUSION_LOG_FORMAT", "json"), ("FUSION_LOG_LEVEL", "info"), ("FUSION_LOG_CONTENT", "0")):
        monkeypatch.setenv(var, value)  # frun up sets them: this puts them back after
    from fusion_runtime.telemetry import ListSink, telemetry

    sink = ListSink()
    telemetry.add_sink(sink)
    try:
        result = runner.invoke(app, ["up", "--log-format", "json"])
    finally:
        telemetry.remove_sink(sink)
    assert result.exit_code == 0, result.output
    assert all(json.loads(line) for line in result.output.splitlines() if line.strip())
    note = next(e for e in sink.events if e.name == "llm.in_process")
    assert "about 4 callers" in note.attrs["message"] and "\n" not in note.attrs["message"]


def test_up_says_the_gpu_note_as_a_line_without_json_logs(monkeypatch):
    _all_models_installed(monkeypatch)
    _gpu_machine(monkeypatch, present=True)
    _record_uvicorn(monkeypatch)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.delenv("FUSION_CONFIG", raising=False)
    for var, value in (("FUSION_LOG_FORMAT", "pretty"), ("FUSION_LOG_LEVEL", "info"), ("FUSION_LOG_CONTENT", "0")):
        monkeypatch.setenv(var, value)  # frun up sets them: this puts them back after
    result = runner.invoke(app, ["up", "--log-format", "pretty"])
    assert result.exit_code == 0, result.output
    assert "Note: the LLM runs inside this process" in result.output


def test_up_defaults_keep_content_out_of_logs(monkeypatch):
    _all_models_installed(monkeypatch)
    _record_uvicorn(monkeypatch)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.delenv("FUSION_CONFIG", raising=False)  # not a legal profile name
    monkeypatch.delenv("FUSION_LOG_FORMAT", raising=False)  # an unknown one is an error now (test below)
    monkeypatch.delenv("FUSION_LOG_LEVEL", raising=False)
    monkeypatch.setenv("FUSION_LOG_CONTENT", "unset-before-test")  # not a yes: stays off
    assert runner.invoke(app, ["up"]).exit_code == 0
    assert (os.environ["FUSION_LOG_FORMAT"], os.environ["FUSION_LOG_LEVEL"], os.environ["FUSION_LOG_CONTENT"]) == (
        "pretty", "info", "0")


def test_talk_passes_verbose(monkeypatch):
    _fake_client(monkeypatch)
    runner.invoke(app, ["talk", "--verbose"])
    assert _FakeClient.instances[-1].verbose is True


def test_talk_formats_turn_summary_timeline_and_errors():
    summary = {"outcome": "completed", "ttfa_ms": 436.2, "response_ms": 310.0, "end_of_turn_wait_ms": 204.0,
               "stt_transcribe_ms": 208.0, "llm_first_token_ms": 115.0, "llm_tokens_per_second": 58.3,
               "tts_first_chunk_ms": 220.0, "playback_delay_ms": 35.0}
    line = _talk_client.format_turn_summary(summary)
    assert line.startswith("📊 completed: TTFA 436ms · response 310ms")
    assert "llm 115ms 58 tok/s" in line and "playback +35ms" in line

    interrupted = _talk_client.format_turn_summary({"outcome": "interrupted", "response_ms": 500, "interrupted": True,
                                                   "interruption_stop_ms": 12})
    assert "interrupted (stopped in 12ms)" in interrupted and "TTFA" not in interrupted

    timeline = _talk_client.format_timeline([{"event": "speech_start", "t_ms": 0.0}, {"event": "audio_first_sent", "t_ms": 1436.4}])
    assert "1436 ms  audio_first_sent" in timeline

    error = _talk_client.format_error({"type": "error", "code": "auth_failed", "stage": "llm",
                                       "message": "401", "fix": "Check the API key", "retryable": False})
    assert error == "❌ [llm] auth_failed: 401\n   → Check the API key"


def test_models_pull_suggests_the_hf_prefix_for_a_repo_name():
    result = runner.invoke(app, ["models", "pull", "Qwen/Qwen2.5-0.5B-Instruct-GGUF"])
    assert result.exit_code == 1
    assert "frun models pull hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF" in result.output


def test_key_new_prints_both_sides_of_the_setup():
    """On one machine you are usually both: the server accepts keys, `frun talk`
    and `frun token` present one. Printing only the server's half sends people
    straight into "no key given"."""
    result = runner.invoke(app, ["key", "new", "web"])
    assert result.exit_code == 0, result.output
    assert "FUSION_ACCEPTED_KEYS=web:frun_" in result.output
    assert "FUSION_API_KEY=frun_" in result.output  # no label: that belongs to the server's list
    assert "Fingerprint:" in result.output


def test_key_new_quiet_prints_only_the_key_for_scripts():
    """`frun key new > key` in a script saved the whole explanation as the key (pod test, 25 Sep)."""
    bare = runner.invoke(app, ["key", "new", "--quiet"])
    assert bare.exit_code == 0 and bare.output.count("\n") == 1
    assert bare.output.startswith("frun_") and " " not in bare.output.strip()
    named = runner.invoke(app, ["key", "new", "web", "-q"])
    assert named.output.startswith("web:frun_") and named.output.count("\n") == 1


def test_token_prints_the_public_address_people_open(monkeypatch):
    """On a pod the token is asked for at 127.0.0.1, but the browser opens the proxy's address."""
    import httpx

    asked = []

    def fake_post(url, headers, timeout, json=None):
        asked.append(url)
        return httpx.Response(200, json={"token": "tok123", "expires_in": 60},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    result = runner.invoke(app, ["token", "--url", "http://127.0.0.1:8888", "--key", "frun_x",
                                 "--public-url", "https://abc-8888.proxy.runpod.net/"])
    assert result.exit_code == 0, result.output
    assert asked == ["http://127.0.0.1:8888/v1/sessions"]
    assert result.output.splitlines()[0] == "https://abc-8888.proxy.runpod.net/?token=tok123"
    bad = runner.invoke(app, ["token", "--key", "frun_x", "--public-url", "abc.proxy.runpod.net"])
    assert bad.exit_code == 1 and "must start with https://" in bad.output
    assert len(asked) == 1  # refused before a token was spent on a link that can't open


def test_token_can_ask_for_a_link_that_waits_longer(monkeypatch):
    """A link sent to someone else is often opened after a minute has gone (pod test, 15 Dec)."""
    import httpx

    sent = []

    def fake_post(url, headers, timeout, json=None):
        sent.append(json)
        return httpx.Response(200, json={"token": "tok", "expires_in": (json or {}).get("expires_in", 60)},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    result = runner.invoke(app, ["token", "--key", "frun_x", "--expires-in", "600"])
    assert result.exit_code == 0, result.output
    assert sent == [{"expires_in": 600}] and "within 10 minutes" in result.output
    plain = runner.invoke(app, ["token", "--key", "frun_x"])
    assert sent[-1] is None and "within 60 seconds" in plain.output
    too_long = runner.invoke(app, ["token", "--key", "frun_x", "--expires-in", "86400"])
    assert too_long.exit_code != 0 and len(sent) == 2


def test_token_without_a_key_says_how_to_get_one(monkeypatch):
    monkeypatch.setenv("FUSION_API_KEY", "")  # empty, not absent: a .env would fill it in
    result = runner.invoke(app, ["token"])
    assert result.exit_code == 1
    assert "frun key new" in result.output


def test_up_takes_the_agent_from_the_environment(monkeypatch, tmp_path):
    """A container has no command line to put an agent path on, so the
    environment has to be able to name one."""
    agent = tmp_path / "agent.py"
    agent.write_text("from fusion_runtime import Agent\nagent = Agent(name='env-agent', prompt='hi')\n")
    _all_models_installed(monkeypatch)
    calls = _record_uvicorn(monkeypatch)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.delenv("FUSION_CONFIG", raising=False)
    monkeypatch.setenv("FUSION_AGENT", str(agent))

    result = runner.invoke(app, ["up"])

    assert result.exit_code == 0, result.output
    assert "agent" in result.output and "env-agent" not in result.output  # it prints the path
    assert os.environ["FUSION_AGENT"] == str(agent.resolve())  # and doesn't unset it for the server
    assert calls, "uvicorn should have been started"


def test_models_pull_takes_an_agent_file(monkeypatch, tmp_path):
    """An agent file already says which models it wants; asking for a profile too
    is the same question twice, and the answers can differ."""
    agent = tmp_path / "agent.py"
    agent.write_text(
        "from fusion_runtime import Agent, LLM, STT, TTS\n"
        "agent = Agent(prompt='hi', stt=STT('whisper-tiny.en'), llm=LLM('qwen2.5-7b-q4'),\n"
        "              tts=TTS('kokoro-v1.0'))\n")
    pulled = []
    monkeypatch.setattr("fusion_runtime.catalog.download.pull", lambda entry, root, log=None, force=False:
                        pulled.append(entry.id))
    monkeypatch.setattr("fusion_runtime.catalog.is_installed", lambda entry, root: False)
    monkeypatch.setattr("fusion_runtime.catalog.download.check_disk_space", lambda needed, root: None)

    result = runner.invoke(app, ["models", "pull", str(agent)])

    assert result.exit_code == 0, result.output
    assert "qwen2.5-7b-q4" in pulled  # the agent's 7B, not the development profile's 0.5B
    assert "qwen2.5-0.5b-q4" not in pulled


def test_models_pull_puts_a_served_model_where_its_engine_looks(monkeypatch, tmp_path):
    """vllm:hf:org/model is loaded by vLLM from Hugging Face's cache, not fusion's model directory:
    it's fetched there, so the first frun up doesn't spend 15 minutes downloading inside vLLM."""
    agent = tmp_path / "agent.py"
    agent.write_text(
        "from fusion_runtime import Agent, LLM, STT, TTS\n"
        "agent = Agent(prompt='hi', stt=STT('whisper-tiny.en'), llm=LLM('vllm:hf:Qwen/Qwen2.5-7B-Instruct-AWQ'),\n"
        "              tts=TTS('kokoro-v1.0'))\n")
    pulled = []
    monkeypatch.setattr("fusion_runtime.catalog.download.pull", lambda entry, root, log=None, force=False:
                        pulled.append(entry.id))
    monkeypatch.setattr("fusion_runtime.catalog.is_installed", lambda entry, root: False)
    monkeypatch.setattr("fusion_runtime.catalog.download.check_disk_space", lambda needed, root, **kw: None)
    for_engine = []
    monkeypatch.setattr("fusion_runtime.catalog.download.pull_for_engine",
                        lambda ref, log=None, force=False: for_engine.append(ref) or 5_000_000_000)
    monkeypatch.setattr("fusion_runtime.catalog.pull_hf",
                        lambda *a, **k: pytest.fail("not into fusion's model directory"))

    result = runner.invoke(app, ["models", "pull", str(agent)])

    assert result.exit_code == 0, result.output
    assert for_engine == ["hf:Qwen/Qwen2.5-7B-Instruct-AWQ"] and not any("Qwen" in p for p in pulled)
    assert "ready for vLLM / SGLang" in result.output
    assert "kokoro-v1.0" in pulled  # and the agent's speech models, as before


def test_models_pull_takes_an_engine_model_by_name(monkeypatch):
    for_engine = []
    monkeypatch.setattr("fusion_runtime.catalog.download.pull_for_engine",
                        lambda ref, log=None, force=False: for_engine.append(ref) or 0)
    result = runner.invoke(app, ["models", "pull", "sglang:hf:Qwen/Qwen2.5-7B-Instruct-AWQ"])
    assert result.exit_code == 0, result.output
    assert for_engine == ["hf:Qwen/Qwen2.5-7B-Instruct-AWQ"] and "already downloaded" in result.output


def test_up_logs_in_the_format_the_environment_asks_for(monkeypatch):
    """The images set FUSION_LOG_FORMAT=json; the flag's default of pretty used to overwrite it,
    so containers logged for a terminal instead of for a log collector."""
    _all_models_installed(monkeypatch)
    calls = _record_uvicorn(monkeypatch)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.delenv("FUSION_AGENT", raising=False)

    monkeypatch.setenv("FUSION_LOG_FORMAT", "json")
    assert runner.invoke(app, ["up"]).exit_code == 0
    assert os.environ["FUSION_LOG_FORMAT"] == "json" and calls[-1][1]["log_level"] == "warning"

    monkeypatch.setenv("FUSION_LOG_FORMAT", "json")
    assert runner.invoke(app, ["up", "--log-format", "pretty"]).exit_code == 0  # the flag wins
    assert os.environ["FUSION_LOG_FORMAT"] == "pretty"

    monkeypatch.delenv("FUSION_LOG_FORMAT")
    assert runner.invoke(app, ["up"]).exit_code == 0
    assert os.environ["FUSION_LOG_FORMAT"] == "pretty"  # nothing set: a terminal

    monkeypatch.setenv("FUSION_LOG_FORMAT", "yaml")
    result = runner.invoke(app, ["up"])
    assert result.exit_code != 0 and "isn't a log format" in result.output


def test_up_keeps_log_level_and_content_from_the_environment(monkeypatch):
    """Pod test 3 Nov: FUSION_LOG_CONTENT=1 in .env, and `frun up` set it back to 0 because the
    --log-content flag defaulted to off. The flags win only when given."""
    _all_models_installed(monkeypatch)
    _record_uvicorn(monkeypatch)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.delenv("FUSION_AGENT", raising=False)
    monkeypatch.delenv("FUSION_CONFIG", raising=False)
    monkeypatch.delenv("FUSION_LOG_FORMAT", raising=False)

    monkeypatch.setenv("FUSION_LOG_CONTENT", "1")
    monkeypatch.setenv("FUSION_LOG_LEVEL", "debug")
    assert runner.invoke(app, ["up"]).exit_code == 0
    assert (os.environ["FUSION_LOG_CONTENT"], os.environ["FUSION_LOG_LEVEL"]) == ("1", "debug")

    monkeypatch.setenv("FUSION_LOG_CONTENT", "1")
    monkeypatch.setenv("FUSION_LOG_LEVEL", "debug")
    assert runner.invoke(app, ["up", "--no-log-content", "--log-level", "warning"]).exit_code == 0
    assert (os.environ["FUSION_LOG_CONTENT"], os.environ["FUSION_LOG_LEVEL"]) == ("0", "warning")

    monkeypatch.setenv("FUSION_LOG_LEVEL", "loud")
    result = runner.invoke(app, ["up"])
    assert result.exit_code != 0 and "isn't a log level" in result.output


def test_up_turns_off_websocket_compression(monkeypatch):
    """4090 pod, 19 Nov: permessage-deflate compressed every audio frame on the event loop and
    froze it for 100-180 ms with 16 callers; PCM barely compresses anyway."""
    _all_models_installed(monkeypatch)
    calls = _record_uvicorn(monkeypatch)
    monkeypatch.setattr("fusion_runtime.cli._checks.port_in_use", lambda host, port: False)
    monkeypatch.delenv("FUSION_CONFIG", raising=False)
    monkeypatch.delenv("FUSION_AGENT", raising=False)
    assert runner.invoke(app, ["up"]).exit_code == 0
    assert calls[-1][1]["ws_per_message_deflate"] is False


def test_a_token_can_carry_who_the_link_is_for(monkeypatch):
    import httpx

    sent = []

    def fake_post(url, headers, timeout, json=None):
        sent.append(json)
        return httpx.Response(200, json={"token": "tok", "expires_in": 60}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    result = runner.invoke(app, ["token", "--key", "frun_x", "--var", "name=Asha", "--var", "note=a=b"])
    assert result.exit_code == 0, result.output
    assert sent == [{"variables": {"name": "Asha", "note": "a=b"}}] and "Asha" not in result.output
    for wrong in ("Asha", "first name=Asha", "date=today"):
        assert runner.invoke(app, ["token", "--key", "frun_x", "--var", wrong]).exit_code == 1
    assert len(sent) == 1


def test_talk_leaves_its_variables_with_the_server_and_connects_with_the_token(monkeypatch):
    import httpx
    from fusion_runtime.cli import _talk_client, talk

    asked, connected = [], []

    def fake_post(url, headers, timeout, json=None):
        asked.append((url, json, headers))
        return httpx.Response(200, json={"token": "tok"}, request=httpx.Request("POST", url))

    class Client:
        def __init__(self, uri, key, **options):
            connected.append((uri, key))

        async def run(self): ...

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(talk, "_audio_available", lambda: True)
    monkeypatch.setattr(_talk_client, "VoiceChatClient", Client)
    result = runner.invoke(app, ["talk", "--url", "https://voice.example.com", "--key", "frun_x", "--var", "name=Asha"])
    assert result.exit_code == 0, result.output
    assert asked == [("https://voice.example.com/v1/sessions", {"variables": {"name": "Asha"}},
                      {"Authorization": "Bearer frun_x"})]
    assert connected == [("wss://voice.example.com/v1/voice/ws?token=tok", None)]
    runner.invoke(app, ["talk", "--url", "https://voice.example.com", "--key", "frun_x"])
    assert connected[-1] == ("wss://voice.example.com/v1/voice/ws", "frun_x") and len(asked) == 1
