"""The supervisor running SGLang end to end (fake_sglang.py): the same box behaviour as vLLM."""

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
from typing import Any

import pytest

from trishool_miner.agent.engine import controlfile as cf
from trishool_miner.agent.engine import supervisor as sup
from trishool_miner.agent.engine.engine_log import SpoolReader

pytestmark = pytest.mark.skipif(
    shutil.which("python3") is None or sys.platform == "win32", reason="needs python3 + posix"
)

SUPERVISOR = Path(cf.__file__).with_name("supervisor.py")
FAKE_SGLANG_SRC = Path(__file__).with_name("fake_sglang.py")
SETTINGS = {"served_model_name": "m", "max_model_len": 4096}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class Rig:
    data: Path
    control: Path
    model_dir: Path
    proc: subprocess.Popen[str]
    env_file: Path
    gen: int = 0

    def request(self, mode: str = "ok", engine: str = "sglang") -> int:
        (self.model_dir / "mode").write_text(mode)
        self.gen += 1
        cf.write_start(self.control, self.gen, str(self.model_dir), "rel", SETTINGS, engine=engine)
        return self.gen

    def wait_for(
        self, done: Callable[[dict[str, Any]], bool], timeout: float = 20
    ) -> dict[str, Any]:
        end = time.time() + timeout
        while time.time() < end:
            st = cf.read_state(self.control) or {}
            if done(st):
                return st
            time.sleep(0.05)
        raise AssertionError(f"state never matched; have {cf.read_state(self.control)}")

    def wait_state(self, gen: int, state: str) -> dict[str, Any]:
        return self.wait_for(lambda st: st.get("generation") == gen and st.get("state") == state)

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
def rig(tmp_path: Path) -> Iterator[Callable[..., Rig]]:
    made: list[Rig] = []

    def make(version: str = "1.0.1", **extra: str) -> Rig:
        data = tmp_path / "data"
        site = tmp_path / "site"
        info = site / f"sglang-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: sglang\nVersion: {version}\n")
        model_dir = data / "models" / "rel"
        model_dir.mkdir(parents=True)
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        fake = bin_dir / "python3"
        fake.write_text(
            FAKE_SGLANG_SRC.read_text().replace("#!/usr/bin/env python3", f"#!{sys.executable}", 1)
        )
        fake.chmod(0o755)
        port = free_port()
        env_file = tmp_path / "engine_env.json"
        (bin_dir / "fake_sglang.json").write_text(
            json.dumps({"FAKE_SGLANG_PORT": str(port), "FAKE_SGLANG_ENV_FILE": str(env_file)})
        )
        weights = tmp_path / "weights"
        weights.symlink_to(data / "models")
        env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "TRISHOOL_ENGINE": "sglang",
            "TRISHOOL_DATA_DIR": str(data),
            "TRISHOOL_ENGINE_FILE": str(tmp_path / "run" / "engine.json"),
            "TRISHOOL_WEIGHTS_DIR": str(weights),
            "TRISHOOL_ENGINE_HEALTH_URL": f"http://127.0.0.1:{port}/health",
            "TRISHOOL_SUPERVISOR_POLL_S": "0.05",
            "TRISHOOL_ENGINE_KILL_AFTER_S": "5",
            "PYTHONPATH": str(site),
            **extra,
        }
        proc = subprocess.Popen(  # noqa: S603
            [sys.executable, str(SUPERVISOR)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        r = Rig(data, data / "engine" / "control", model_dir, proc, env_file)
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


def phases_logged(r: Rig) -> list[str]:
    log = (r.data / "engine" / "logs" / "engine.log").read_text().splitlines()
    return [line for line in log if line.startswith("phase=")]


def test_an_sglang_start_shows_its_phases_and_shard_counter_then_serves(
    rig: Callable[..., Rig],
) -> None:
    r = rig()
    gen = r.request()

    r.wait_state(gen, "ready")
    engine_file = json.loads((r.data.parent / "run" / "engine.json").read_text())
    r.stop()

    assert engine_file["engine"] == "sglang"
    assert phases_logged(r) == [
        "phase=process_started",
        "phase=loading_weights",
        "phase=loading_weights 0/2",
        "phase=loading_weights 1/2",
        "phase=weights_loaded 2/2",
        "phase=weights_loaded",
        "phase=kv_cache_ready",
        "phase=capturing_graphs 0/58",
        "phase=capturing_graphs 58/58",
        "phase=capturing_graphs 1/36",
        "phase=capturing_graphs 36/36",
        "phase=api_up",
    ]


def test_a_start_in_progress_reports_the_shard_counter(rig: Callable[..., Rig]) -> None:
    r = rig(TRISHOOL_ENGINE_PROGRESS_S="0.1")
    (r.model_dir / "hold").write_text("30")
    gen = r.request("slow_start")

    st = r.wait_for(
        lambda st: st.get("generation") == gen and st.get("progress", {}).get("done") == 1
    )
    r.stop()

    assert st["state"] == cf.STARTING
    assert st["progress"]["phase"] == "loading_weights"
    assert st["progress"]["total"] == 2


def test_an_sglang_crash_gets_one_automatic_restart(rig: Callable[..., Rig]) -> None:
    r = rig()
    gen = r.request("crash_once")

    st = r.wait_for(
        lambda st: st.get("state") == cf.READY and st.get("restarts", {}).get("count") == 1
    )
    r.stop()

    assert st["generation"] == gen
    assert len(r.runs()) == 2
    assert st["restarts"]["crash"]["exit_code"] == 3


@pytest.mark.parametrize(
    ("mode", "crash"),
    [
        (
            "context_too_long",
            {
                "reason": "max_model_len_too_large",
                "exit_code": 1,
                "phase": "process_started",
                "numbers": {"derived_max_len": 40960, "max_model_len": 4000000},
            },
        ),
        (
            "kv_too_small",
            {
                "reason": "kv_cache_too_small",
                "exit_code": 137,
                "signal": "sigkill",
                "phase": "weights_loaded",
                "numbers": {"weights_mib": 3359},
            },
        ),
    ],
)
def test_an_sglang_start_up_crash_leaves_a_safe_reason(
    rig: Callable[..., Rig], mode: str, crash: dict[str, Any]
) -> None:
    r = rig()
    gen = r.request(mode)

    st = r.wait_state(gen, "exited")
    r.stop()

    assert len(r.runs()) == 2  # the one automatic restart failed the same way
    assert st["crash"] == crash


def test_an_sglang_engine_whose_child_died_at_start_is_restarted_in_seconds(
    rig: Callable[..., Rig],
) -> None:
    """TEE test 24 Dec: the engine lived on with /health failing for 12 minutes."""
    r = rig()
    t0 = time.monotonic()
    gen = r.request("child_died_at_start_once")

    st = r.wait_for(
        lambda st: st.get("state") == cf.READY and st.get("restarts", {}).get("count") == 1
    )
    took = time.monotonic() - t0
    out = r.stop()

    assert took < 15
    assert len(r.runs()) == 2
    assert st["restarts"]["crash"]["exit_code"] == 137
    assert f"engine_child_died generation={gen}" in out


def test_an_sglang_engine_whose_child_died_while_serving_is_restarted(
    rig: Callable[..., Rig],
) -> None:
    r = rig()
    gen = r.request("child_died_after_ready_once")
    r.wait_state(gen, "ready")

    st = r.wait_for(
        lambda st: st.get("state") == cf.READY and st.get("restarts", {}).get("count") == 1
    )
    r.stop()

    assert len(r.runs()) == 2
    assert st["restarts"]["crash"]["phase"] == "api_up"


def test_sglang_runs_with_its_privacy_switches_fixed_and_our_logging_config(
    rig: Callable[..., Rig],
) -> None:
    r = rig()
    gen = r.request()

    r.wait_state(gen, "ready")
    env = json.loads(r.env_file.read_text())
    r.stop()

    assert env["SGLANG_LOGGING_CONFIG_PATH"] == sup.SGLANG_LOGGING_CONFIG
    assert env["PYTHONPATH"] == sup.SGLANG_SITE_DIR
    assert env["SGLANG_PYSPY_DUMP_BEFORE_CRASH"] == "0"
    assert env["SGLANG_CUDA_COREDUMP_BEFORE_CRASH"] == "0"
    assert env["SGLANG_CUDA_COREDUMP"] == "0"
    assert env["HF_HUB_OFFLINE"] == "1"


def test_an_sglang_image_without_an_audited_ruleset_withholds_every_line_and_says_why(
    rig: Callable[..., Rig],
) -> None:
    """An SGLang version with no audited ruleset: nothing it prints leaves the box."""
    r = rig(version="0.9.9")
    gen = r.request()

    r.wait_state(gen, "ready")
    r.stop()
    lines = [rec["line"] for rec in SpoolReader(r.control).read()]

    assert any("SGLang 0.9.9 has no audited log ruleset" in line for line in lines)
    assert not any("Load weight end" in line for line in lines)


def test_an_audited_sglang_streams_its_start_up_lines(rig: Callable[..., Rig]) -> None:
    """SGLang 1.0.1 has an audited ruleset: start-up lines pass the guard."""
    r = rig()
    gen = r.request()

    r.wait_state(gen, "ready")
    r.stop()
    lines = [rec["line"] for rec in SpoolReader(r.control).read()]

    assert not any("has no audited log ruleset" in line for line in lines)
    assert any("Load weight end" in line for line in lines)


def test_an_sglang_image_refuses_a_vllm_start(rig: Callable[..., Rig]) -> None:
    """The log guard is the image's engine's: an image never runs the other engine."""
    r = rig()
    gen = r.request(engine="vllm")

    st = r.wait_state(gen, "exited")
    r.stop()

    assert st["error"] == "engine_file_failed"
    assert r.runs() == []


def test_the_kill9_drill_crashes_a_ready_engine_once_and_it_restarts(
    rig: Callable[..., Rig],
) -> None:
    """Dev only: proves the automatic restart on a box nobody can get a shell on."""
    r = rig(TRISHOOL_ENGINE_DRILL="kill9_after_s=0.5")
    gen = r.request()

    st = r.wait_for(
        lambda st: st.get("state") == cf.READY and st.get("restarts", {}).get("count") == 1
    )
    out = r.stop()
    notes = [rec["line"] for rec in SpoolReader(r.control).read()]

    assert len(r.runs()) == 2
    assert st["generation"] == gen
    assert st["restarts"]["crash"]["signal"] == "sigkill"
    assert out.count("engine_drill fired=kill9") == 1
    assert any("engine_drill fired=kill9" in line for line in notes)
    assert "engine_drill armed=kill9 after_s=0.5" in out


def test_no_drill_setting_means_no_drill(rig: Callable[..., Rig]) -> None:
    r = rig()
    gen = r.request()

    r.wait_state(gen, "ready")
    out = r.stop()

    assert "engine_drill" not in out
    assert len(r.runs()) == 1


@pytest.mark.skipif(sys.platform != "linux", reason="needs Linux /proc")
def test_the_child_drill_kills_an_sglang_child_and_the_engine_restarts(
    rig: Callable[..., Rig],
) -> None:
    r = rig(TRISHOOL_ENGINE_DRILL="child_after_s=0.5")
    gen = r.request("with_detokenizer")

    r.wait_for(lambda st: st.get("state") == cf.READY and st.get("restarts", {}).get("count") == 1)
    out = r.stop()

    assert len(r.runs()) == 2
    assert out.count("engine_drill fired=child") == 1
    assert f"engine_child_died generation={gen}" in out
