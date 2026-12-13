"""docker/vllm_start.sh, which starts vLLM in docker-compose.gpu.yml: offline once the model is on disk."""
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "docker" / "vllm_start.sh"

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="a POSIX shell script")


def _cached_model(home: Path, shards=("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")):
    root = home / "hub" / "models--org--model"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text("abc123")
    snapshot = root / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (root / "blobs").mkdir()
    for name in ("config.json", "tokenizer.json", *shards):
        (snapshot / name).write_text("{}")
    (snapshot / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))
    return snapshot


def _run(tmp_path: Path, **env):
    """The script with a stand-in `vllm` that prints what it was started with."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    fake = bin_dir / "vllm"
    fake.write_text('#!/bin/sh\necho "offline=${HF_HUB_OFFLINE:-} args=$*"\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    python3 = bin_dir / "python3"  # the one with huggingface_hub, as in vLLM's image (a symlink loses the venv)
    python3.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python3.chmod(python3.stat().st_mode | stat.S_IEXEC)
    full_env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "HF_HOME": str(tmp_path / "hf"), **env}
    result = subprocess.run(["/bin/sh", str(SCRIPT), "org/model", "--port=8002"], env=full_env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_a_model_on_disk_starts_offline(tmp_path):
    _cached_model(tmp_path / "hf")
    out = _run(tmp_path)
    assert "offline=1 args=serve org/model --port=8002" in out
    assert "without asking the Hugging Face Hub" in out


def test_the_first_start_and_a_half_download_go_online(tmp_path):
    assert "offline= args=serve org/model" in _run(tmp_path)  # nothing on disk: vLLM downloads it
    snapshot = _cached_model(tmp_path / "hf", shards=("model-00001-of-00002.safetensors",))
    assert "offline= args=" in _run(tmp_path)  # a shard missing
    (snapshot / "model-00002-of-00002.safetensors").write_text("{}")
    (snapshot.parent.parent / "blobs" / "f00d.incomplete").write_text("")
    assert "offline= args=" in _run(tmp_path)  # a download cut short


def test_your_own_hf_hub_offline_is_kept(tmp_path):
    _cached_model(tmp_path / "hf")
    assert "offline=0 args=" in _run(tmp_path, HF_HUB_OFFLINE="0")
