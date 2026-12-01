"""Control-directory protocol between the agent and the engine supervisor.

STDLIB ONLY: this file is also copied next to supervisor.py inside the engine image.

Files in the control dir (on the shared encrypted data volume):
  start.json  written atomically by the agent:
              {generation, model_dir, argv, model_release_id, ts}
              A restart request = same content with generation + 1.
  state.json  written atomically by the supervisor:
              {generation, state: idle|starting|ready|exited, pid, exit_code, error, ts}
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

IDLE, STARTING, READY, EXITED = "idle", "starting", "ready", "exited"
STATES = (IDLE, STARTING, READY, EXITED)
START_FILE = "start.json"
STATE_FILE = "state.json"
FORBIDDEN_ARG_PREFIXES = ("--api-key", "--ssl-")


def write_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def read_start(control_dir: Path) -> dict[str, Any] | None:
    return read_json(control_dir / START_FILE)


def read_state(control_dir: Path) -> dict[str, Any] | None:
    return read_json(control_dir / STATE_FILE)


def write_start(
    control_dir: Path,
    generation: int,
    model_dir: str,
    argv: list[str],
    model_release_id: str,
) -> dict[str, Any]:
    start = {
        "generation": generation,
        "model_dir": model_dir,
        "argv": list(argv),
        "model_release_id": model_release_id,
        "ts": time.time(),
    }
    write_json_atomic(control_dir / START_FILE, start)
    return start


def bump_generation(control_dir: Path) -> int | None:
    """Restart request: rewrite start.json with generation + 1. None if never started."""
    start = read_start(control_dir)
    if start is None:
        return None
    start["generation"] = int(start["generation"]) + 1
    start["ts"] = time.time()
    write_json_atomic(control_dir / START_FILE, start)
    return int(start["generation"])


def write_state(
    control_dir: Path,
    generation: int,
    state: str,
    pid: int | None = None,
    exit_code: int | None = None,
    error: str | None = None,
) -> None:
    write_json_atomic(
        control_dir / STATE_FILE,
        {
            "generation": generation,
            "state": state,
            "pid": pid,
            "exit_code": exit_code,
            "error": error,
            "ts": time.time(),
        },
    )


def validate_start(start: dict[str, Any], data_dir: Path) -> str | None:
    """Return an error code if the start request must not be executed, else None."""
    argv = start.get("argv")
    model_dir = start.get("model_dir")
    if not isinstance(start.get("generation"), int) or isinstance(start.get("generation"), bool):
        return "bad_generation"
    if not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
        return "bad_argv"
    if argv[:2] != ["vllm", "serve"] or len(argv) < 3:
        return "bad_argv"
    if not isinstance(model_dir, str) or argv[2] != model_dir:
        return "bad_model_dir"
    for a in argv:
        if a.startswith("--trust-remote-code"):
            return "trust_remote_code"
        if a.startswith(FORBIDDEN_ARG_PREFIXES):
            return "forbidden_arg"
    try:
        Path(model_dir).resolve().relative_to(Path(data_dir).resolve())
    except ValueError:
        return "model_dir_outside_data"
    return None
