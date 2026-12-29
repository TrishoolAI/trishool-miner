#!/bin/bash
# Engine upgrade check, run on every candidate engine image before its release: starts the image's
# own Rust renderer (`vllm-rs render`: no engine, no GPU, no weights) on the model's tokenizer and
# config files, offline, and runs check_render_keeps_answers.py against it. Exit 0 = PASS.
#   bash image/check_render_keeps_answers.sh <engine image ref> <dir with config.json + tokenizer files>
set -euo pipefail
image=${1:?engine image}; model=$(cd "${2:?model files dir}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
[ -f "$model/config.json" ] && [ -f "$model/tokenizer.json" ] || { echo "need config.json and tokenizer.json in $model"; exit 2; }
docker run --rm --network none --platform linux/amd64 --entrypoint sh \
  -v "$model:/model:ro" -v "$here/check_render_keeps_answers.py:/check.py:ro" "$image" -c '
    rs=$(python3 -c "import os, vllm; print(os.path.join(os.path.dirname(vllm.__file__), \"vllm-rs\"))")
    HF_HUB_OFFLINE=1 "$rs" render /model --port 8000 --served-model-name glm \
      --reasoning-parser glm47 --tool-call-parser glm47 >/tmp/render.log 2>&1 &
    for i in $(seq 1 120); do python3 -c "import urllib.request as u; u.urlopen(\"http://127.0.0.1:8000/health\", timeout=2)" 2>/dev/null && break; sleep 1; done
    python3 -B /check.py --url http://127.0.0.1:8000 --tokenizer /model/tokenizer.json
  '
