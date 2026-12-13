#!/bin/sh
# Starts vLLM for docker-compose.gpu.yml:  vllm_start.sh <model> [vllm serve flags...]
#
# Once the model is all on disk, vLLM starts offline (HF_HUB_OFFLINE=1). Otherwise it asks the
# Hugging Face Hub about the model on every start, which tells the Hub which model this machine
# runs. The first start downloads it, online. Set HF_HUB_OFFLINE yourself to decide either way.
set -e
model="$1"
shift
if [ -z "${HF_HUB_OFFLINE:-}" ] && python3 - "$model" <<'PY'
# Complete on disk: config, a tokenizer, every weight file the index names (or some weights),
# and no download left half done. The same test as fusion's engine_model_complete.
import json, sys
from pathlib import Path
from huggingface_hub import snapshot_download

try:
    path = Path(snapshot_download(sys.argv[1], local_files_only=True))
except Exception:
    sys.exit(1)
if any((path.parent.parent / "blobs").glob("*.incomplete")) or not (path / "config.json").is_file():
    sys.exit(1)
if not any((path / n).is_file() for n in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "tekken.json")):
    sys.exit(1)
indexes = list(path.glob("*.index.json"))
for index in indexes:
    try:
        shards = set(json.loads(index.read_text())["weight_map"].values())
    except Exception:
        sys.exit(1)
    if not shards or not all((path / s).is_file() for s in shards):
        sys.exit(1)
sys.exit(0 if indexes or any(any(path.glob(p)) for p in ("*.safetensors", "*.bin", "*.pt")) else 1)
PY
then
  export HF_HUB_OFFLINE=1
  echo "$model is on disk: starting without asking the Hugging Face Hub about it (HF_HUB_OFFLINE=1)"
fi
exec vllm serve "$model" "$@"
