"""Engine-container supervisor. STDLIB ONLY; runs as a script: `python3 supervisor.py`.

Deployed next to controlfile.py in the engine image. Waits for `start.json` in the control dir
(shared encrypted data volume), validates it, runs vLLM and keeps `state.json` current.

Privacy: the VM console is host-readable, so this process prints ONLY state lines
(`engine_state=...`, `engine_exit code=N`). vLLM's stdout/stderr go to a size-capped rotating file
`<data>/engine/logs/engine.log` on the encrypted disk.

Env: TRISHOOL_DATA_DIR (/data), TRISHOOL_CONTROL_DIR (<data>/engine/control),
TRISHOOL_ENGINE_LOG_DIR (<data>/engine/logs), TRISHOOL_ENGINE_HEALTH_URL
(http://127.0.0.1:8000/health), TRISHOOL_ENGINE_LOG_MAX_BYTES (50 MB), TRISHOOL_SUPERVISOR_POLL_S
(1.0), TRISHOOL_ENGINE_KILL_AFTER_S (30), TRISHOOL_AGENT_UID / TRISHOOL_AGENT_GID (10001; owner of
the control dir, so the non-root agent can write `start.json`).
"""

from __future__ import annotations

import contextlib
import logging
import logging.handlers
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import controlfile as cf  # type: ignore[import-not-found,unused-ignore]

LOG_BACKUPS = 1  # engine.log + engine.log.1 -> 2 x cap


def say(line: str) -> None:
    print(line, flush=True)


class Supervisor:
    def __init__(
        self,
        data_dir: Path,
        control_dir: Path,
        log_dir: Path,
        health_url: str = "http://127.0.0.1:8000/health",
        poll_s: float = 1.0,
        kill_after_s: float = 30.0,
        log_max_bytes: int = 50 * 1024 * 1024,
    ) -> None:
        self.data_dir, self.control_dir, self.log_dir = data_dir, control_dir, log_dir
        self.health_url, self.poll_s, self.kill_after_s = health_url, poll_s, kill_after_s
        self._stop = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        self._logger = self._make_logger(log_max_bytes)

    # ---- helpers ----------------------------------------------------------------------------

    def _make_logger(self, max_bytes: int) -> logging.Logger:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        lg = logging.Logger("trishool.engine.output")  # detached: never propagates to console
        handler = logging.handlers.RotatingFileHandler(
            self.log_dir / "engine.log", maxBytes=max_bytes, backupCount=LOG_BACKUPS
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        lg.addHandler(handler)
        lg.setLevel(logging.INFO)
        return lg

    def _state(self, gen: int, state: str, **kw: Any) -> None:
        cf.write_state(self.control_dir, gen, state, **kw)

    def _healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.health_url, timeout=2) as r:  # noqa: S310
                return bool(r.status == 200)
        except Exception:
            return False

    def _spawn(self, start: dict[str, Any]) -> subprocess.Popen[bytes]:
        env = dict(os.environ)
        env["VLLM_LOGGING_LEVEL"] = "WARNING"
        proc = subprocess.Popen(  # noqa: S603
            start["argv"],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        assert proc.stdout is not None  # noqa: S101
        stream = proc.stdout

        def pump() -> None:
            for raw in iter(stream.readline, b""):
                self._logger.info(raw.decode("utf-8", "replace").rstrip("\n"))

        self._reader = threading.Thread(target=pump, daemon=True)
        self._reader.start()
        return proc

    def _terminate(self) -> int | None:
        proc = self._proc
        if proc is None:
            return None
        if proc.poll() is None:
            self._signal(proc, signal.SIGTERM)
            try:
                proc.wait(self.kill_after_s)
            except subprocess.TimeoutExpired:
                self._signal(proc, signal.SIGKILL)
                proc.wait()
        if self._reader is not None:
            self._reader.join(2)
        self._proc = None
        return proc.returncode

    @staticmethod
    def _signal(proc: subprocess.Popen[bytes], sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            with contextlib.suppress(ProcessLookupError):
                proc.send_signal(sig)

    def stop(self) -> None:
        self._stop = True

    # ---- main loop --------------------------------------------------------------------------

    def _grant_agent_control(self) -> None:
        # The agent runs as a different, non-root uid and must create/replace start.json here.
        if os.geteuid() != 0:
            return
        uid = int(os.environ.get("TRISHOOL_AGENT_UID", "10001"))
        gid = int(os.environ.get("TRISHOOL_AGENT_GID", "10001"))
        try:
            os.chown(self.control_dir, uid, gid)
            os.chmod(self.control_dir, 0o750)  # noqa: S103
            if (self.control_dir / cf.START_FILE).exists():
                os.chown(self.control_dir / cf.START_FILE, uid, gid)
        except OSError:
            say("engine_state=control_dir_not_writable")

    def run(self) -> int:
        self.control_dir.mkdir(parents=True, exist_ok=True)
        self._grant_agent_control()
        # A start.json left from a previous boot is stale: wait for the agent to (re)write it.
        stale = cf.read_start(self.control_dir)
        handled = int(stale["generation"]) if stale else -1
        cf.write_state(self.control_dir, max(handled, 0), cf.IDLE)
        say("engine_state=idle")
        while not self._stop:
            start = cf.read_start(self.control_dir)
            if start is None or start.get("generation") == handled:
                time.sleep(self.poll_s)
                continue
            handled = start["generation"] if isinstance(start.get("generation"), int) else handled
            self._serve_generation(start)
        self._terminate()
        return 0

    def _serve_generation(self, start: dict[str, Any]) -> None:
        gen = int(start["generation"])
        err = cf.validate_start(start, self.data_dir)
        if err is not None:
            self._state(gen, cf.EXITED, error=err)
            say(f"engine_state=exited generation={gen} error={err}")
            return
        retried = False
        while not self._stop:
            self._state(gen, cf.STARTING)
            say(f"engine_state=starting generation={gen}")
            try:
                self._proc = self._spawn(start)
            except OSError:
                self._state(gen, cf.EXITED, error="spawn_failed")
                say(f"engine_state=exited generation={gen} error=spawn_failed")
                return
            ready = False
            while not self._stop:
                cur = cf.read_start(self.control_dir)
                if cur is not None and cur.get("generation") != gen:
                    # restart requested (or new start); the main loop picks up the new file
                    self._terminate()
                    self._state(gen, cf.IDLE)
                    say("engine_state=stopped")
                    return
                code = self._proc.poll()
                if code is not None:
                    break
                if not ready and self._healthy():
                    ready = True
                    retried = False  # recovered: a later crash gets a fresh automatic restart
                    self._state(gen, cf.READY, pid=self._proc.pid)
                    say(f"engine_state=ready generation={gen}")
                time.sleep(self.poll_s)
            else:
                return
            code = self._terminate()
            say(f"engine_exit code={code}")
            if retried:
                self._state(gen, cf.EXITED, exit_code=code)
                say(f"engine_state=exited generation={gen}")
                return
            retried = True  # one automatic restart


def main() -> int:
    data = Path(os.environ.get("TRISHOOL_DATA_DIR", "/data"))
    sup = Supervisor(
        data,
        Path(os.environ.get("TRISHOOL_CONTROL_DIR", str(data / "engine" / "control"))),
        Path(os.environ.get("TRISHOOL_ENGINE_LOG_DIR", str(data / "engine" / "logs"))),
        health_url=os.environ.get("TRISHOOL_ENGINE_HEALTH_URL", "http://127.0.0.1:8000/health"),
        poll_s=float(os.environ.get("TRISHOOL_SUPERVISOR_POLL_S", "1.0")),
        kill_after_s=float(os.environ.get("TRISHOOL_ENGINE_KILL_AFTER_S", "30")),
        log_max_bytes=int(os.environ.get("TRISHOOL_ENGINE_LOG_MAX_BYTES", str(50 * 1024 * 1024))),
    )
    signal.signal(signal.SIGTERM, lambda *_: sup.stop())
    signal.signal(signal.SIGINT, lambda *_: sup.stop())
    return sup.run()


if __name__ == "__main__":
    sys.exit(main())
