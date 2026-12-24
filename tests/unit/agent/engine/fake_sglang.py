#!/usr/bin/env python3
# mypy: ignore-errors
# ruff: noqa: E501 - SGLang's real log and metrics lines are kept verbatim
"""Fake `python3 -m sglang.launch_server --model-path <dir> --port N ...` for supervisor tests.
STDLIB ONLY. Installed as `python3` first on the engine's PATH, so the supervisor's real SGLang
command line reaches it. It prints SGLang's real start-up lines (TEE test of 24 Dec, our logging
config), shard and graph bars redrawn with carriage returns, then serves /health, /v1/models,
/metrics and a streamed chat answer.

Knobs, from `fake_sglang.json` next to this script (the engine's environment is allow-listed):
FAKE_SGLANG_PORT (overrides --port), FAKE_SGLANG_ENV_FILE (write the environment it got there).
`<model_dir>/mode`: ok | crash_once (exit 3 on the first run) |
context_too_long (SGLang's real line, exit 1) | kv_too_small (its real line, exit 137) |
child_died_at_start_once (first run: the dead-child line, then /health 503 for ever, as in the
TEE test; later runs serve) | child_died_after_ready_once (first run: ready, then the line and
/health 503; later runs serve) | with_detokenizer (a child named sglang::detokenizer; when it
dies the dead-child line and /health 503, Linux only) | slow_start (stop after the first shard and wait `<model_dir>/hold`
seconds).
"""

import json
import os
import pathlib
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KNOBS_FILE = pathlib.Path(sys.argv[0]).with_name("fake_sglang.json")
KNOBS = json.loads(KNOBS_FILE.read_text()) if KNOBS_FILE.exists() else {}

args = sys.argv[1:]
assert args[:2] == ["-m", "sglang.launch_server"], args
model_dir = args[args.index("--model-path") + 1]
port = int(KNOBS.get("FAKE_SGLANG_PORT") or args[args.index("--port") + 1])
served = args[args.index("--served-model-name") + 1]
page_size = int(args[args.index("--page-size") + 1])
if KNOBS.get("FAKE_SGLANG_ENV_FILE"):
    pathlib.Path(KNOBS["FAKE_SGLANG_ENV_FILE"]).write_text(json.dumps(dict(os.environ)))
runs = os.path.join(os.path.dirname(model_dir), "runs.txt")
n = len(pathlib.Path(runs).read_text().split()) if os.path.exists(runs) else 0
with pathlib.Path(runs).open("a") as f:
    f.write(str(os.getpid()) + "\n")
mode_file = pathlib.Path(model_dir, "mode")
mode = mode_file.read_text().strip() if mode_file.exists() else "ok"


def say(line, end="\n"):
    sys.stdout.write(line + end)
    sys.stdout.flush()


say("[2026-12-24 00:27:50 MainProcess] INFO [engine.py:1256] server_args={'model_path': 'x'}")
if mode == "crash_once" and n == 0:
    sys.exit(3)
if mode == "context_too_long":
    say("Traceback (most recent call last):")
    say(
        "ValueError: Warning: User-specified context_length (4000000) is greater than the "
        "derived context_length (40960). This may lead to incorrect model outputs or CUDA errors."
    )
    sys.exit(1)
say(
    "[2026-12-24 00:28:05 Process-1] INFO [model_runner.py:1375] Load weight begin. avail mem=77.79 GB"
)
say("Multi-thread loading shards:   0% Completed | 0/2 [00:00<?, ?it/s]", "\r")
say("Multi-thread loading shards:  50% Completed | 1/2 [00:00<00:00,  1.89it/s]", "\r")
if mode == "slow_start":
    hold = pathlib.Path(model_dir, "hold")
    end = time.time() + float(hold.read_text()) if hold.exists() else time.time()
    while time.time() < end:
        sum(i * i for i in range(20_000))
say("Multi-thread loading shards: 100% Completed | 2/2 [00:00<00:00,  3.78it/s]")
say(
    "[2026-12-24 00:28:29 Process-1] INFO [model_runner.py:1483] Load weight end. elapsed=23.30 s, "
    "type=Qwen3ForCausalLM, avail mem=74.52 GB, mem usage=3.28 GB."
)
if mode == "kv_too_small":
    say(
        "[2026-12-23 23:49:16 Process-1] ERROR [scheduler.py:7177] Scheduler hit an exception: Traceback (most recent call last):"
    )
    say(
        "ValueError: Loaded weights leave no GPU memory for the KV cache under "
        "--mem-fraction-static=0.03. Raise --mem-fraction-static above 0.043"
    )
    say(
        "[2026-12-23 23:49:16 MainProcess] ERROR [engine.py:2039] Received sigquit from a child "
        "process. It usually means the child failed."
    )
    sys.exit(137)
say(
    "[2026-12-24 00:28:30 Process-1] INFO [memory_pool.py:2052] KV Cache is allocated. dtype: "
    "torch.bfloat16, #tokens: 573712, K size: 30.64 GB, V size: 30.64 GB"
)
say("Capturing prefill shape (num_tokens=8192 avail_mem=12.96 GB):   0%|          | 0/58", "\r")
say("Capturing prefill shape (num_tokens=4 avail_mem=11.54 GB): 100%|##########| 58/58")
say("Capturing batches (bs=256 avail_mem=12.07 GB):   3%|3         | 1/36", "\r")
say("Capturing batches (bs=1 avail_mem=12.02 GB): 100%|##########| 36/36")
say(
    "[2026-12-24 00:29:05] INFO:     Uvicorn running on http://127.0.0.1:30000 (Press CTRL+C to quit)"
)

HEALTHY = True
CHILD_DIED = (
    "[2026-12-24 00:01:22 MainProcess] ERROR [engine.py:2147] Received sigquit from a child "
    "process. It usually means the child failed."
)
if mode == "child_died_at_start_once" and n == 0:
    say(CHILD_DIED)
    HEALTHY = False
if mode == "child_died_after_ready_once" and n == 0:

    def child_dies_after_ready():
        global HEALTHY
        time.sleep(1.5)
        say(CHILD_DIED)
        HEALTHY = False

    threading.Thread(target=child_dies_after_ready, daemon=True).start()

if mode == "with_detokenizer":
    import subprocess

    named = ["/bin/bash", "-c", "exec -a sglang::detokenizer sleep 600"]
    detokenizer = subprocess.Popen(named)  # noqa: S603 - a fixed test command

    def detokenizer_dies():
        global HEALTHY
        detokenizer.wait()
        say(CHILD_DIED)
        HEALTHY = False

    threading.Thread(target=detokenizer_dies, daemon=True).start()

METRICS = f"""# HELP sglang:token_usage The token usage.
# TYPE sglang:token_usage gauge
sglang:token_usage{{model_name="{served}",engine_type="unified",tp_rank="0",pp_rank="0"}} 0.25
sglang:num_running_reqs{{model_name="{served}",engine_type="unified",tp_rank="0",pp_rank="0"}} 1.0
sglang:num_queue_reqs{{model_name="{served}",engine_type="unified",tp_rank="0",pp_rank="0"}} 0.0
sglang:max_total_num_tokens{{model_name="{served}",engine_type="unified",tp_rank="0",pp_rank="0"}} 573712.0
sglang:page_size{{model_name="{served}",engine_type="unified",tp_rank="0",pp_rank="0"}} {page_size}.0
sglang:prompt_tokens_total{{model_name="{served}"}} 12.0
sglang:generation_tokens_total{{model_name="{served}"}} 34.0
"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            status, body = (200 if HEALTHY else 503), b""
        elif self.path == "/v1/models":
            status, body = 200, json.dumps({"data": [{"id": served}]}).encode()
        elif self.path == "/metrics":
            status, body = 200, METRICS.encode()
        elif self.path == "/get_server_info":
            status, body = 200, json.dumps({"version": "1.0.1", "api_key": None}).encode()
        else:
            status, body = 404, b'{"detail":"Not Found"}'
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for obj in (
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *a):
        pass


ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
