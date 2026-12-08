"""TOPLOC proofs, inside the engine container (copied next to supervisor.py in the engine image).

vLLM's hidden-state extraction (engine_cmd.TOPLOC_*) writes one request's last-layer hidden
states to `<TOPLOC_DIR>/<name>.safetensors`. The agent asks `POST /proof` with that name and the
prompt's token count; this builds TOPLOC proofs (Prime Intellect's `toploc`, pinned in the engine
image) the way Engy's `proof.toploc` reads them, deletes the file, and answers the proof. Hidden
states never leave this container; files nobody asked for are deleted after STALE_S.

Stdlib at import: torch, toploc and vLLM are imported on first use, so the supervisor can start
this in any image and it costs nothing until a release turns TOPLOC on.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

try:  # flat next to supervisor.py in the engine image, a package module in the agent's tests
    import engine_cmd  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - the package path
    from trishool_miner.agent.engine import engine_cmd

log = logging.getLogger("toploc_server")
TOPLOC_DIR = Path(engine_cmd.TOPLOC_DIR)
NAME = re.compile(r"^[A-Za-z0-9_-]{8,80}\.safetensors\Z")
TOPK = 128
DECODE_BATCHING_SIZE = 32
STALE_S = 120
WAIT_S = 10.0
MAX_BODY = 4096


class ProofError(Exception):
    def __init__(self, code: str, status: int = 400) -> None:
        super().__init__(code)
        self.code, self.status = code, status


def _load(path: Path) -> dict[str, Any]:
    """vLLM's own reader: it waits on the writer's lock, so a file still being written is read
    whole. The lock file appears with the write; wait for it a little."""
    from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (
        cleanup_hidden_states,
        load_hidden_states,
    )

    deadline = time.monotonic() + WAIT_S
    while not Path(str(path) + ".lock").exists() and not path.exists():
        if time.monotonic() > deadline:
            raise ProofError("hidden_states_missing", 404)
        time.sleep(0.05)
    try:
        return load_hidden_states(str(path))
    finally:
        cleanup_hidden_states(str(path))


def activations(hidden: Any, prompt_tokens: int) -> list[Any]:
    """Engy/TOPLOC order: the prefill as one tensor, then one tensor per generated token.
    `hidden` is [n_tokens, n_layers, hidden_size]; there is one saved layer, the last."""
    states = hidden[:, -1, :]
    if not 0 < prompt_tokens <= states.shape[0]:
        raise ProofError("bad_prompt_tokens")
    return [states[:prompt_tokens]] + [states[i] for i in range(prompt_tokens, states.shape[0])]


def build(name: str, prompt_tokens: int) -> dict[str, Any]:
    import toploc  # type: ignore[import-not-found]

    if not NAME.fullmatch(name):
        raise ProofError("bad_name")
    data = _load(TOPLOC_DIR / name)
    hidden, token_ids = data["hidden_states"], data["token_ids"].tolist()
    acts = activations(hidden, prompt_tokens)
    proofs = toploc.build_proofs_base64(acts, DECODE_BATCHING_SIZE, TOPK, skip_prefill=False)
    return {
        "proofs": proofs,
        "topk": TOPK,
        "decode_batching_size": DECODE_BATCHING_SIZE,
        "skip_prefill": False,
        "n_tokens": len(token_ids),
        # How many hidden states the proofs cover (the last generated token may have none: it
        # is sampled, never fed back). A re-run keeps this many.
        "n_states": int(hidden.shape[0]),
        "prompt_ids": token_ids[:prompt_tokens],
        "output_token_ids": token_ids[prompt_tokens:],
        "layer": "last",
        "library": f"toploc {toploc.__version__}",
    }


def sweep(now: float | None = None) -> int:
    """Deletes hidden-state files older than STALE_S (requests that asked for no proof)."""
    now = time.time() if now is None else now
    removed = 0
    for path in TOPLOC_DIR.glob("*"):
        try:
            if now - path.stat().st_mtime > STALE_S:
                path.unlink()
                removed += 1
        except OSError:
            continue
    return removed


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        try:
            if self.path != "/proof":
                raise ProofError("not_found", 404)
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                raise ProofError("bad_body")
            body = json.loads(self.rfile.read(length))
            name, prompt = body.get("name"), body.get("prompt_tokens")
            if not isinstance(name, str) or not isinstance(prompt, int) or isinstance(prompt, bool):
                raise ProofError("bad_body")
            self._answer(200, build(name, prompt))
        except ProofError as error:
            self._answer(error.status, {"error": error.code})
        except Exception:
            # Only a file name and a token count reach here, never prompt text.
            log.warning("proof_failed", exc_info=True)
            self._answer(500, {"error": "proof_failed"})

    def _answer(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *_args: Any) -> None:  # no request lines (paths only, but quiet)
        return


def main() -> None:
    TOPLOC_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(TOPLOC_DIR, 0o700)

    def sweeper() -> None:
        while True:
            time.sleep(30)
            sweep()

    threading.Thread(target=sweeper, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", engine_cmd.TOPLOC_PORT), Handler).serve_forever()  # noqa: S104


if __name__ == "__main__":
    main()
