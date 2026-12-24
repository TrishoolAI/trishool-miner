#!/usr/bin/env python3
# mypy: ignore-errors
"""Fake `vllm serve <model_dir> --port N ...` for supervisor and end-to-end tests. STDLIB ONLY.

Knobs, read from `fake_vllm.json` next to this script (the supervisor passes the engine an
allow-listed environment, so no test setting can travel in it): FAKE_VLLM_PORT (overrides
--port), FAKE_VLLM_PRINT_SECRET=1 (print marker lines to
stdout/stderr, for console-leak tests), FAKE_VLLM_ANSWER (text, default 'hello from fake vllm'),
FAKE_VLLM_DELAY_FILE (file holding seconds to sleep before every streamed token; re-read each
token, so a test can switch to slow mode mid-run), FAKE_VLLM_LOG_REQUESTS=1 (the worst case:
print every request body to stdout and stderr, as request logging at DEBUG would).
`<model_dir>/mode`: ok | crash | crash_once |
oom (a GPU out-of-memory line, exit 1) | oom_sigkill (the same line, then killed) |
oom_after_ready_once (first run: ready, then the line and exit 1; later runs: an unknown line,
exit 3) | oom_after_ready (every run: ready, then a CUDA error with a prompt-like marker in it and
exit 1) | engine_dead_after_ready_once (first run: ready, then vLLM's EngineDeadError line and
exit 0, as the API server does after its EngineCore is killed; later runs serve) |
slow_start (a weight-shard bar redrawn with carriage returns, then a wait in `<model_dir>/hold`
seconds before serving) |
child_died_at_start_once (first run: SGLang's dead-child lines before ready, then /health 503
for ever without exiting, as SGLang 1.0 did in the TEE test of 24 Dec; later runs serve) |
child_died_after_ready_once (first run: ready, then the same lines and /health 503 for ever;
later runs serve) | child_line_after_ready (ready, then the line, but /health stays 200: a line a
customer made the engine print).
It prints a start-up line (`STARTUP_LINE`) and, after each answer, a serving line
(`SERVING_LINE`), as vLLM does at INFO; the engine-log canary looks for both.
It never prints prompts or answers, except with FAKE_VLLM_LOG_REQUESTS (a leak test).
"""

import json
import os
import pathlib
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KNOBS_FILE = pathlib.Path(sys.argv[0]).with_name("fake_vllm.json")
KNOBS = json.loads(KNOBS_FILE.read_text()) if KNOBS_FILE.exists() else {}


def knob(name, default=None):
    return KNOBS.get(name, default)


args = sys.argv[1:]
model_dir = args[1]
port = int(knob("FAKE_VLLM_PORT") or args[args.index("--port") + 1])
served = args[args.index("--served-model-name") + 1] if "--served-model-name" in args else "m"
runs = os.path.join(os.path.dirname(model_dir), "runs.txt")
n = len(pathlib.Path(runs).read_text().split()) if os.path.exists(runs) else 0
with pathlib.Path(runs).open("a") as f:
    f.write(str(os.getpid()) + "\n")
STARTUP_LINE = "INFO 12-13 10:00:00 [api_server.py:1] vLLM API server version 0.35.0 (fake)"
SERVING_LINE = (
    "INFO 12-13 10:00:09 [loggers.py:1] Engine 000: Avg generation throughput: 4.0 tokens/s"
)
print(STARTUP_LINE, flush=True)
mode_file = pathlib.Path(model_dir, "mode")
mode = mode_file.read_text().strip() if mode_file.exists() else "ok"
if knob("FAKE_VLLM_PRINT_SECRET"):
    print("SECRET-PROMPT", flush=True)
    print("SECRET-PROMPT-ERR", file=sys.stderr, flush=True)
if mode == "crash" or (mode == "crash_once" and n == 0):
    sys.exit(3)
OOM_LINE = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"
if mode in ("oom", "oom_sigkill"):
    print("INFO Model loading took 51.24 GiB and 120.5 seconds", flush=True)
    print(OOM_LINE, file=sys.stderr, flush=True)
    if mode == "oom_sigkill":
        os.kill(os.getpid(), signal.SIGKILL)
    sys.exit(1)
if mode == "oom_after_ready_once" and n > 0:
    print("SomeNewError: boom", flush=True)
    sys.exit(3)
if mode in ("oom_after_ready_once", "oom_after_ready"):

    def die_after_ready():
        time.sleep(1.5)
        if mode == "oom_after_ready":
            print("RuntimeError: CUDA error: illegal memory access SECRET-PROMPT", flush=True)
        else:
            print(OOM_LINE, flush=True)
        os._exit(1)

    threading.Thread(target=die_after_ready, daemon=True).start()

if mode == "engine_dead_after_ready_once" and n == 0:

    def engine_core_killed():
        time.sleep(1.5)
        print("vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue.")
        sys.stdout.flush()
        os._exit(0)

    threading.Thread(target=engine_core_killed, daemon=True).start()

HEALTHY = True
CHILD_DIED_LINES = (
    "[2026-12-24 00:01:22 MainProcess] ERROR [watchdog.py:236] Subprocess detokenizer (pid=152) "
    "crashed with exit code 1. Triggering SIGQUIT for cleanup...",
    "[2026-12-24 00:01:22 MainProcess] ERROR [engine.py:2147] Received sigquit from a child "
    "process. It usually means the child failed.",
)
if mode == "child_died_at_start_once" and n == 0:
    for line in CHILD_DIED_LINES:
        print(line, flush=True)
    HEALTHY = False
if mode in ("child_died_after_ready_once", "child_line_after_ready") and n == 0:

    def child_dies_after_ready():
        global HEALTHY
        time.sleep(1.5)
        for line in CHILD_DIED_LINES:
            print(line, flush=True)
        if mode == "child_died_after_ready_once":
            HEALTHY = False

    threading.Thread(target=child_dies_after_ready, daemon=True).start()

if mode == "slow_start":
    sys.stderr.write("Loading safetensors checkpoint shards:   0% Completed | 0/2 [00:00<?]\r")
    sys.stderr.write("Loading safetensors checkpoint shards:  50% Completed | 1/2 [00:01<00:01]\r")
    sys.stderr.flush()
    hold = pathlib.Path(model_dir, "hold")
    end = time.time() + float(hold.read_text()) if hold.exists() else time.time()
    while time.time() < end:
        sum(i * i for i in range(20_000))  # busy: the engine's CPU time moves

ANSWER = knob("FAKE_VLLM_ANSWER", "hello from fake vllm")
DELAY_FILE = knob("FAKE_VLLM_DELAY_FILE", "")


def delay() -> float:
    try:
        return float(pathlib.Path(DELAY_FILE).read_text().strip()) if DELAY_FILE else 0.0
    except (OSError, ValueError):
        return 0.0


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health" and not HEALTHY:
            self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = json.dumps({"data": [{"id": served}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}"
        if knob("FAKE_VLLM_LOG_REQUESTS"):
            print(f"INFO Received request chatcmpl-1: prompt: {raw.decode()}", flush=True)
            print(f"DEBUG Request body: {raw.decode()}", file=sys.stderr, flush=True)
        req = json.loads(raw)
        prompt_tokens = sum(len(str(m.get("content", "")).split()) for m in req.get("messages", []))
        words = ANSWER.split()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def chunk(delta, finish=None, usage=None):
            obj = {
                "id": "cmpl-fake",
                "object": "chat.completion.chunk",
                "model": served,
                "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            if usage:
                obj["usage"] = usage
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()

        try:
            chunk({"role": "assistant"})
            for i, w in enumerate(words):
                time.sleep(delay())
                chunk({"content": w + (" " if i < len(words) - 1 else "")})
            chunk({}, "stop")
            chunk(
                None,
                usage={
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": len(words),
                    "total_tokens": prompt_tokens + len(words),
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            print(SERVING_LINE, flush=True)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *a):
        pass


ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
