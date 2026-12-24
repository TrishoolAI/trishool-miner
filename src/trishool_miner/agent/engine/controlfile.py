"""Control-directory protocol between the agent and the engine supervisor.

STDLIB ONLY: this file is also copied next to supervisor.py inside the engine image.

Files in the control dir (on the shared encrypted data volume):
  start.json  written atomically by the agent:
              {generation, model_dir, settings, model_release_id, ts}, plus
              `engine: "sglang"` for an SGLang release (absent: vLLM, as before).
              `settings` is the checked settings dict; the supervisor builds the command from it
              (through engine_cmd), never from a command line in this file.
              A restart request = same content with generation + 1.
              A stop request = {generation, stop: true, model_dir: null, ts}: end the engine,
              state idle.
  state.json  written atomically by the supervisor:
              {generation, state: idle|starting|ready|exited, pid, exit_code, error, crash, ts}
              `crash` (exited after a start-up crash only): crash_reason's report, codes and
              numbers only.
  xid.json    written atomically by the supervisor (root in the engine container, which can read
              the guest's kernel log; the non-root agent cannot): GPU XIDs from `NVRM: Xid` lines,
              {source: kmsg|none, gpus: {pci_id: {count, last, seq}}, ts}. Codes and GPU ids only,
              never the rest of a kernel line.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

try:
    from . import engine_cmd
except ImportError:  # copied flat next to supervisor.py in the engine image
    import engine_cmd  # type: ignore[no-redef,import-not-found,unused-ignore]

IDLE, STARTING, READY, EXITED = "idle", "starting", "ready", "exited"
STATES = (IDLE, STARTING, READY, EXITED)
START_FILE = "start.json"
STATE_FILE = "state.json"
XID_FILE = "xid.json"
# GPU hardware-fault XIDs (design §12a). Each GPU's first one is kept in xid.json as `fault`
# (with `fault_seq`): the engine sees every kernel line, the agent only polls the file.
HARDWARE_FAULT_XIDS = frozenset({48, 63, 64, 74, 79, 92, 94, 95, 119, 120})
XID_LINE = re.compile(r"NVRM: Xid \(PCI:(?P<gpu>[0-9A-Fa-f:.]+)\): (?P<code>\d+)")


def write_json_atomic(path: Path, obj: dict[str, Any], mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True)
        f.flush()
        if mode is not None:
            os.fchmod(f.fileno(), mode)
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
    model_release_id: str,
    settings: dict[str, Any],
    *,
    cache_events: bool = False,
    engine: str = engine_cmd.VLLM,
) -> dict[str, Any]:
    start: dict[str, Any] = {
        "generation": generation,
        "model_dir": model_dir,
        "model_release_id": model_release_id,
        "settings": settings,
        "cache_events": cache_events,
        "ts": time.time(),
    }
    if engine != engine_cmd.VLLM:
        start["engine"] = engine
    write_json_atomic(control_dir / START_FILE, start)
    return start


def write_stop(control_dir: Path, generation: int) -> None:
    """Stop request: end the running engine and stay idle (its model folder is about to be
    deleted). `model_dir` is null, so a supervisor from before stop requests refuses it as
    bad_model_dir after ending the old process: stopped either way."""
    stop = {"generation": generation, "stop": True, "model_dir": None, "ts": time.time()}
    write_json_atomic(control_dir / START_FILE, stop)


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
    crash: dict[str, Any] | None = None,
    progress: dict[str, Any] | None = None,
    last_crash: dict[str, Any] | None = None,
    restarts: dict[str, Any] | None = None,
) -> None:
    body: dict[str, Any] = {
        "generation": generation,
        "state": state,
        "pid": pid,
        "exit_code": exit_code,
        "error": error,
        "ts": time.time(),
    }
    if crash is not None:
        body["crash"] = crash
    if progress is not None:
        body["progress"] = progress  # a start in progress: start_phase's report + cpu_ticks
    if last_crash is not None:
        body["last_crash"] = last_crash  # the crash an automatic restart came from (codes only)
    if restarts is not None:
        # This start's automatic restarts that came back: {"count", "crash" (the last one's)}.
        body["restarts"] = restarts
    write_json_atomic(control_dir / STATE_FILE, body)


def validate_start(start: dict[str, Any], data_dir: Path) -> str | None:
    """Return an error code if the start request must not be executed, else None."""
    model_dir = start.get("model_dir")
    if not isinstance(start.get("generation"), int) or isinstance(start.get("generation"), bool):
        return "bad_generation"
    if not isinstance(model_dir, str):
        return "bad_model_dir"
    try:
        Path(model_dir).resolve().relative_to(Path(data_dir).resolve())
    except ValueError:
        return "model_dir_outside_data"
    settings = start.get("settings")
    if isinstance(settings, dict) and any("trust_remote_code" in key for key in settings):
        return "trust_remote_code"
    try:
        engine = engine_cmd.engine_of(start.get("engine"))
        engine_cmd.build_argv(model_dir, settings, engine=engine)  # type: ignore[arg-type]
    except engine_cmd.SettingsError:
        return "bad_settings"
    return None


def parse_xid(line: str) -> tuple[str, int] | None:
    """(GPU PCI id, XID code) from one kernel log line, else None."""
    match = XID_LINE.search(line)
    if match is None:
        return None
    return match.group("gpu").lower(), int(match.group("code"))


def write_xid(control_dir: Path, source: str, gpus: dict[str, dict[str, int]]) -> None:
    # 0644: written by root in the engine container, read by the non-root agent.
    write_json_atomic(
        control_dir / XID_FILE, {"source": source, "gpus": gpus, "ts": time.time()}, mode=0o644
    )


def read_xid(control_dir: Path) -> dict[str, Any] | None:
    """The supervisor's XID report, or None when absent or malformed."""
    doc = read_json(control_dir / XID_FILE)
    if doc is None or doc.get("source") not in ("kmsg", "none"):
        return None
    gpus = doc.get("gpus")
    if not isinstance(gpus, dict):
        return None
    for entry in gpus.values():
        if not isinstance(entry, dict) or not all(
            _count(entry.get(k)) for k in ("count", "last", "seq")
        ):
            return None
        # `fault` / `fault_seq`: absent from engine images before the latch moved here.
        if not all(_count(entry[k]) for k in ("fault", "fault_seq") if k in entry):
            return None
    return doc


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
