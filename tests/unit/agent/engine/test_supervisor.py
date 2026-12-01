from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from trishool_miner.agent.engine import controlfile as cf
from trishool_miner.agent.engine.supervisor import Supervisor

pytestmark = pytest.mark.skipif(
    shutil.which("python3") is None or sys.platform == "win32", reason="needs python3 + posix"
)

SUPERVISOR = Path(cf.__file__).with_name("supervisor.py")
FAKE_VLLM_SRC = Path(__file__).with_name("fake_vllm.py")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class Rig:
    data: Path
    control: Path
    model_dir: Path
    port: int
    proc: subprocess.Popen[str]
    gen: int = 0

    def request(self, mode: str = "ok") -> int:
        (self.model_dir / "mode").write_text(mode)
        self.gen += 1
        argv = ["vllm", "serve", str(self.model_dir), "--port", str(self.port)]
        cf.write_start(self.control, self.gen, str(self.model_dir), argv, "rel")
        return self.gen

    def wait_state(self, gen: int, state: str, timeout: float = 20.0) -> dict[str, object]:
        end = time.time() + timeout
        while time.time() < end:
            st = cf.read_state(self.control)
            if st and st["generation"] == gen and st["state"] == state:
                return st
            time.sleep(0.05)
        raise AssertionError(f"state {state}/{gen} not reached; have {cf.read_state(self.control)}")

    def runs(self) -> list[str]:
        p = self.data / "models" / "runs.txt"
        return p.read_text().split() if p.exists() else []

    def stop(self) -> str:
        self.proc.send_signal(signal.SIGTERM)
        try:
            out, _ = self.proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            out, _ = self.proc.communicate()
        return out


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[Callable[[], Rig]]:
    made: list[Rig] = []

    def make() -> Rig:
        data = tmp_path / "data"
        model_dir = data / "models" / "rel"
        model_dir.mkdir(parents=True)
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        fake = bin_dir / "vllm"
        fake.write_text(
            FAKE_VLLM_SRC.read_text().replace("#!/usr/bin/env python3", f"#!{sys.executable}", 1)
        )
        fake.chmod(0o755)
        port = free_port()
        env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "FAKE_VLLM_PRINT_SECRET": "1",
            "TRISHOOL_DATA_DIR": str(data),
            "TRISHOOL_ENGINE_HEALTH_URL": f"http://127.0.0.1:{port}/health",
            "TRISHOOL_SUPERVISOR_POLL_S": "0.05",
            "TRISHOOL_ENGINE_KILL_AFTER_S": "5",
        }
        proc = subprocess.Popen(  # noqa: S603
            [sys.executable, str(SUPERVISOR)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        r = Rig(data, data / "engine" / "control", model_dir, port, proc)
        made.append(r)
        end = time.time() + 10
        while cf.read_state(r.control) is None and time.time() < end:
            time.sleep(0.05)
        return r

    yield make
    for r in made:
        if r.proc.poll() is None:
            r.proc.kill()
            r.proc.communicate()


def test_ready_output_hygiene_and_log_file(rig: Callable[[], Rig]) -> None:
    r = rig()
    gen = r.request()
    r.wait_state(gen, "ready")
    out = r.stop()
    assert "SECRET-PROMPT" not in out
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert lines and all(ln.startswith("engine_") for ln in lines)
    assert "engine_state=ready" in out
    log = (r.data / "engine" / "logs" / "engine.log").read_text()
    assert "SECRET-PROMPT" in log
    assert "SECRET-PROMPT-ERR" in log  # stderr goes to the file too


def test_generation_bump_restarts(rig: Callable[[], Rig]) -> None:
    r = rig()
    r.wait_state(r.request(), "ready")
    first = r.runs()
    assert len(first) == 1
    bumped = cf.bump_generation(r.control)
    assert bumped == r.gen + 1
    r.wait_state(bumped, "ready")
    runs = r.runs()
    assert len(runs) == 2 and runs[0] != runs[1]
    # old engine process is gone
    end = time.time() + 5
    alive = True
    while alive and time.time() < end:
        try:
            os.kill(int(first[0]), 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
    assert not alive
    r.stop()


def test_crash_then_one_automatic_restart_then_exited(rig: Callable[[], Rig]) -> None:
    r = rig()
    gen = r.request("crash")
    st = r.wait_state(gen, "exited")
    assert st["exit_code"] == 3
    assert len(r.runs()) == 2  # first run + exactly one automatic restart
    time.sleep(0.4)
    assert len(r.runs()) == 2  # then it stays exited
    out = r.stop()
    assert out.count("engine_exit code=3") == 2
    assert "SECRET-PROMPT" not in out


def test_crash_once_recovers(rig: Callable[[], Rig]) -> None:
    r = rig()
    gen = r.request("crash_once")
    r.wait_state(gen, "ready")
    assert len(r.runs()) == 2
    r.stop()


def test_invalid_start_refused(rig: Callable[[], Rig]) -> None:
    r = rig()
    bad = ["vllm", "serve", str(r.model_dir), "--trust-remote-code"]
    cf.write_start(r.control, 1, str(r.model_dir), bad, "rel")
    st = r.wait_state(1, "exited")
    assert st["error"] == "trust_remote_code"
    outside = ["vllm", "serve", "/etc"]
    cf.write_start(r.control, 2, "/etc", outside, "rel")
    st = r.wait_state(2, "exited")
    assert st["error"] == "model_dir_outside_data"
    assert r.runs() == []
    r.stop()


def test_stale_start_from_previous_boot_ignored(tmp_path: Path) -> None:
    data = tmp_path / "data"
    control = data / "engine" / "control"
    cf.write_start(control, 7, str(data / "models" / "x"), ["vllm", "serve", "x"], "rel")
    env = {**os.environ, "TRISHOOL_DATA_DIR": str(data), "TRISHOOL_SUPERVISOR_POLL_S": "0.05"}
    proc = subprocess.Popen(  # noqa: S603
        [sys.executable, str(SUPERVISOR)], env=env, stdout=subprocess.PIPE, text=True
    )
    try:
        time.sleep(0.6)
        st = cf.read_state(control)
        assert st is not None and st["state"] == "idle"
        assert json.loads((control / "start.json").read_text())["generation"] == 7
    finally:
        proc.kill()
        proc.communicate()


def make_supervisor(tmp_path: Path) -> Supervisor:
    return Supervisor(tmp_path / "control", tmp_path / "control", tmp_path / "logs")


def test_control_dir_chowned_to_agent_when_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sup = make_supervisor(tmp_path)
    sup.control_dir.mkdir()
    (sup.control_dir / "start.json").write_text("{}")
    calls: list[tuple[Path, int, int]] = []
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "chown", lambda p, u, g: calls.append((Path(p), u, g)))
    monkeypatch.setenv("TRISHOOL_AGENT_UID", "4242")
    monkeypatch.setenv("TRISHOOL_AGENT_GID", "4343")
    sup._grant_agent_control()
    assert calls == [
        (sup.control_dir, 4242, 4343),
        (sup.control_dir / "start.json", 4242, 4343),
    ]


def test_control_dir_not_chowned_when_not_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sup = make_supervisor(tmp_path)
    sup.control_dir.mkdir()
    calls: list[object] = []
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(os, "chown", lambda *a: calls.append(a))
    sup._grant_agent_control()
    assert calls == []
