"""E2E harness: dev platform in process; real agent and engine supervisor as subprocesses."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from devplatform import logs, sshtools
from devplatform.config import DevConfig, MinerEntry, write_key_file
from devplatform.core import Platform, ServerRec
from trishool_miner.agent.engine import controlfile as cf
from trishool_miner.agent.weights.cli import encrypt_dir

ROOT = Path(__file__).resolve().parents[2]
FAKE_VLLM = ROOT / "tests" / "unit" / "agent" / "engine" / "fake_vllm.py"
SUPERVISOR = ROOT / "src" / "trishool_miner" / "agent" / "engine" / "supervisor.py"
MINER_KEY = "trmk_E2E_SECRET_KEY_0123456789"  # gitleaks:allow
RELEASE_ID = "tiny-1"
PROMPT_MARKER = "MARKER-PROMPT-7f3a"
ANSWER_MARKER = "MARKER-ANSWER-9c1d"


def free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TcpProxy:
    """TCP proxy in front of the platform line that can be cut (and restored on the same port)."""

    def __init__(self, target_port: int) -> None:
        self.target_port = target_port
        self.port = 0
        self.accepted = 0
        self._server: asyncio.Server | None = None
        self._writers: set[asyncio.StreamWriter] = set()

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/v1/box/connect"

    async def start(self) -> TcpProxy:
        self._server = await asyncio.start_server(
            self._conn, "127.0.0.1", self.port, reuse_address=True
        )
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def cut(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None
        for w in list(self._writers):
            w.close()
        self._writers.clear()

    async def _conn(self, r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        self.accepted += 1
        try:
            ur, uw = await asyncio.open_connection("127.0.0.1", self.target_port)
        except OSError:
            w.close()
            return
        self._writers.update({w, uw})

        async def pump(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
            try:
                while data := await src.read(65536):
                    dst.write(data)
                    await dst.drain()
            except (ConnectionError, OSError):
                pass
            finally:
                dst.close()

        await asyncio.gather(pump(r, uw), pump(ur, w))


@dataclass
class Engine:
    """The real engine supervisor subprocess with the fake `vllm` on PATH."""

    data: Path
    port: int
    answer: str
    out_path: Path
    delay_file: Path
    proc: subprocess.Popen[bytes] | None = None

    @property
    def control(self) -> Path:
        return self.data / "engine" / "control"

    def generation(self) -> int | None:
        st = cf.read_state(self.control)
        return None if st is None else int(st["generation"])

    def start(self) -> None:
        bin_dir = self.data.parent / "bin"
        bin_dir.mkdir(exist_ok=True)
        fake = bin_dir / "vllm"
        fake.write_text(
            FAKE_VLLM.read_text().replace("#!/usr/bin/env python3", f"#!{sys.executable}", 1)
        )
        fake.chmod(0o755)
        knobs = {
            "FAKE_VLLM_PORT": str(self.port),
            "FAKE_VLLM_ANSWER": self.answer,
            "FAKE_VLLM_DELAY_FILE": str(self.delay_file),
        }
        (bin_dir / "fake_vllm.json").write_text(json.dumps(knobs))
        weights = self.data.parent / "weights"
        if not weights.exists():
            weights.symlink_to(self.data / "models")
        env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "TRISHOOL_DATA_DIR": str(self.data),
            "TRISHOOL_ENGINE_FILE": str(self.data.parent / "run" / "engine.json"),
            "TRISHOOL_WEIGHTS_DIR": str(weights),
            "TRISHOOL_ENGINE_HEALTH_URL": f"http://127.0.0.1:{self.port}/health",
            "TRISHOOL_SUPERVISOR_POLL_S": "0.1",
            "TRISHOOL_ENGINE_KILL_AFTER_S": "5",
        }
        out = self.out_path.open("ab")
        self.proc = subprocess.Popen(  # noqa: S603
            [sys.executable, str(SUPERVISOR)], env=env, stdout=out, stderr=subprocess.STDOUT
        )

    def stop(self) -> None:
        if self.proc is None:
            return
        self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc = None

    def set_delay(self, seconds: float) -> None:
        self.delay_file.write_text(str(seconds))


class AgentRunner:
    """Runs the agent like compose `restart: always`; reboots are explicit."""

    def __init__(self, world: World, env: dict[str, str], auto_restart: bool = True) -> None:
        self.world, self.extra_env, self.auto_restart = world, env, auto_restart
        self.proc: subprocess.Popen[bytes] | None = None
        self.starts = 0
        self.rebooted = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._stopping = False

    def env(self) -> dict[str, str]:
        w = self.world
        return {
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "TRISHOOL_TEE_MODE": "fake",
            "TRISHOOL_ALLOW_INSECURE_LINE": "1",
            "TRISHOOL_LINE_URL": w.main_proxy.url,
            "TRISHOOL_LINE_BACKUP_URL": w.backup_proxy.url,
            "TRISHOOL_CONTROL_PUBKEY": w.plat.control_pubkey,
            "TRISHOOL_SSH_CA_PUBKEYS": w.ca_pub,
            "TRISHOOL_MINER_KEY": MINER_KEY,
            "TRISHOOL_DATA_DIR": str(w.data),
            "TRISHOOL_ENGINE_URL": f"http://127.0.0.1:{w.engine.port}",
            "TRISHOOL_EXPECT_GPUS": "true",
            "TRISHOOL_RESTART_AFTER_S": "30",
            "TRISHOOL_REBOOT_AFTER_S": "60",
            "TRISHOOL_BACKOFF_BASE_S": "0.2",
            "TRISHOOL_BACKOFF_CAP_S": "1",
            "TRISHOOL_STATE_FILE": str(w.tmp / "line-state.json"),
            "TRISHOOL_BOOT_ID_FILE": str(w.boot_id_file),
            "TRISHOOL_REBOOT_COMMAND": str(w.reboot_script),
            "TRISHOOL_TEST_REBOOT_MARKER": str(w.reboot_marker),
            "PATH": str(w.tmp / "bin") + os.pathsep + os.environ.get("PATH", ""),
            **self.extra_env,
        }

    def _spawn(self) -> None:
        self.starts += 1
        out = self.world.agent_out.open("ab")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "trishool_miner.agent"],
            env=self.env(),
            stdout=out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )

    async def _loop(self) -> None:
        while not self._stopping:
            self._spawn()
            assert self.proc is not None
            while self.proc.poll() is None:  # noqa: ASYNC110
                await asyncio.sleep(0.1)
            if self._stopping:
                return
            if self.world.reboot_marker.exists():
                self.rebooted.set()
                return
            if not self.auto_restart:
                return
            await asyncio.sleep(0.2)

    def start(self) -> None:
        self._stopping = False
        self._task = asyncio.create_task(self._loop())

    async def wait_reboot(self, timeout: float = 60.0) -> None:  # noqa: ASYNC109
        await asyncio.wait_for(self.rebooted.wait(), timeout)

    async def complete_reboot(self) -> None:
        """The VM came back: new boot id, tmpfs wiped, engine container restarted."""
        w = self.world
        if self._task:
            await self._task
        w.reboot_marker.unlink(missing_ok=True)
        w.state_file.unlink(missing_ok=True)
        w.boot_id_file.write_text(f"boot-{time.time_ns()}")
        await asyncio.to_thread(w.engine.stop)
        w.engine.start()
        self.rebooted.clear()
        self.start()

    def kill(self, sig: int = signal.SIGKILL) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(sig)

    async def stop(self) -> None:
        self._stopping = True
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                await asyncio.to_thread(self.proc.wait, 20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task


@dataclass
class World:
    tmp: Path
    plat: Platform
    engine: Engine
    main_proxy: TcpProxy
    backup_proxy: TcpProxy
    ca_key: Path
    user_key: Path
    ca_pub: str
    data_key: bytes
    agents: list[AgentRunner] = field(default_factory=list)

    @property
    def data(self) -> Path:
        return self.engine.data

    @property
    def agent_out(self) -> Path:
        return self.tmp / "agent.out"

    @property
    def boot_id_file(self) -> Path:
        return self.tmp / "boot_id"

    @property
    def state_file(self) -> Path:
        return self.tmp / "line-state.json"

    @property
    def reboot_marker(self) -> Path:
        return self.tmp / "REBOOTED"

    @property
    def reboot_script(self) -> Path:
        return self.tmp / "reboot.sh"

    def launch_agent(self, auto_restart: bool = True, **env: str) -> AgentRunner:
        runner = AgentRunner(self, env, auto_restart)
        self.agents.append(runner)
        runner.start()
        return runner

    # ---- queries ----------------------------------------------------------------------------

    def server(self) -> ServerRec:
        assert len(self.plat.servers) == 1, self.plat.servers
        return next(iter(self.plat.servers.values()))

    async def wait_active(self, timeout: float = 40.0) -> ServerRec:  # noqa: ASYNC109
        await self.plat.wait_for(
            lambda: any(
                r.state == "active" and r.connection == "connected" and r.usable
                for r in self.plat.servers.values()
            ),
            timeout,
        )
        return self.server()

    def logs_text(self) -> dict[str, str]:
        files = {
            "agent": self.agent_out,
            "supervisor": self.tmp / "supervisor.out",
            "devplatform": self.plat.state_dir / "devplatform.log",
            "timeline": self.plat.state_dir / "timeline.jsonl",
            "requests": self.plat.state_dir / "requests.jsonl",
        }
        return {k: p.read_text(errors="replace") for k, p in files.items() if p.exists()}

    # ---- requests ---------------------------------------------------------------------------

    async def chat(
        self, content: str = "hello there", *, max_events: int | None = None, **extra: Any
    ) -> list[dict[str, Any] | str]:
        """POST /v1/chat/completions (stream); returns the parsed SSE data events."""
        events: list[dict[str, Any] | str] = []
        body = {"messages": [{"role": "user", "content": content}], "stream": True, **extra}
        async with (
            httpx.AsyncClient(trust_env=False, timeout=60) as client,
            client.stream("POST", self.plat.admin_url + "/v1/chat/completions", json=body) as r,
        ):
            assert r.status_code == 200, r.status_code
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                events.append(data if data == "[DONE]" else json.loads(data))
                if max_events is not None and len(events) >= max_events:
                    break
        return events


class ScriptedBox:
    """A hand-driven box (real keys + evidence collector, FakeDstack) for protocol abuse tests."""

    def __init__(self, world: World) -> None:
        from trishool_miner.agent.attest import EvidenceCollector
        from trishool_miner.agent.attest.fake import FakeDstack
        from trishool_miner.agent.keys import BoxKeys

        self.world = world
        self.keys = BoxKeys.generate()
        self.collector = EvidenceCollector(self.keys, FakeDstack(), expect_gpus=True)
        self.seq = 0
        self.ws: Any = None

    def sign(self, mtype: str, body: dict[str, Any], seq: int | None = None) -> dict[str, Any]:
        from trishool_miner.protocol import signing

        if seq is None:
            self.seq += 1
            seq = self.seq
        message = {"v": 1, "type": mtype, "seq": seq, "body": body}
        return signing.sign(self.keys.session_private, message)

    async def connect(self) -> dict[str, Any]:
        """Dial, send hello, return the platform's first message (a challenge)."""
        from websockets.asyncio.client import connect

        from trishool_miner.protocol import signing

        self.seq = 0
        self.ws = await connect(self.world.plat.ws_url)
        hello = {
            "miner_key": MINER_KEY,
            "release": "scripted",
            "session_key": signing.to_text(self.keys.session_pubkey),
            "declared": {
                "max_in_flight": 8,
                "kex_key": signing.to_text(self.keys.kex_pubkey),
                "e2e_key": self.keys.e2e_key,
                "receipt_key": self.keys.receipt_key,
                "hardware": [],
                "agent_version": "scripted",
            },
        }
        await self.ws.send(json.dumps(self.sign("hello", hello)))
        return await self.recv()

    async def recv(self) -> dict[str, Any]:
        msg: dict[str, Any] = json.loads(await asyncio.wait_for(self.ws.recv(), 10))
        return msg

    async def evidence(self, challenge_body: dict[str, Any]) -> dict[str, Any]:
        """The `evidence` body (nonce and evidence object) answering a challenge."""
        ev = await self.collector.collect(
            challenge_body["nonce"], challenge_body["expires_at"], None
        )
        return {"nonce": challenge_body["nonce"], "evidence": ev}

    async def closed_with(self) -> int:
        """Wait for the platform to close the line; returns the close code."""
        from websockets.exceptions import ConnectionClosed

        try:
            while True:  # frames the platform sent before it closed do not matter
                await asyncio.wait_for(self.ws.recv(), 10)
        except ConnectionClosed as exc:
            assert exc.rcvd is not None
            return int(exc.rcvd.code)

    async def close(self) -> None:
        if self.ws is not None:
            await self.ws.close()


async def make_world(
    tmp: Path, *, answer: str = "hello from fake vllm with enough words to stream", **cfg_kw: Any
) -> AsyncIterator[World]:
    tmp.mkdir(parents=True, exist_ok=True)  # noqa: ASYNC240
    src = tmp / "model-src"
    src.mkdir()
    (src / "config.json").write_text('{"model_type": "tiny"}')
    (src / "weights.bin").write_bytes(os.urandom(200_000))
    (src / "mode").write_text("ok")
    release = tmp / "release"
    release.mkdir()
    data_key = os.urandom(32)
    encrypt_dir(src, release, RELEASE_ID, "http://placeholder", 64 * 1024, data_key, None)
    key_file = tmp / "data.key"
    key_file.write_text(data_key.hex())
    control = Ed25519PrivateKey.generate()
    write_key_file(tmp / "control.key", control)

    ca = tmp / "ca"
    user = tmp / "user"
    ca_pub = sshtools.generate_keypair(ca)
    sshtools.generate_keypair(user)

    cfg = DevConfig(
        listen="127.0.0.1:0",
        admin_listen="127.0.0.1:0",
        weights_listen="127.0.0.1:0",
        control_key=str(tmp / "control.key"),
        state_dir=str(tmp / "plat"),
        miners=[MinerEntry(MINER_KEY, "mk-e2e", "5E2EHotkey")],
        model_dir=str(release),
        data_key_file=str(key_file),
        auto_declare_model=True,
        heartbeat_s=1,
        recheck_window_s=5.0,
        ping_interval_s=2.0,
        request_timeout_s=30.0,
        base_dir=str(tmp),
    )
    for k, v in cfg_kw.items():
        setattr(cfg, k, v)
    plat = Platform(cfg)
    handlers = logs.configure(plat.state_dir / "devplatform.log", stream=None)
    await plat.start()
    main_proxy = await TcpProxy(plat.ws_port).start()
    backup_proxy = await TcpProxy(plat.ws_port).start()
    data = tmp / "data"
    data.mkdir()
    engine = Engine(data, free_port(), answer, tmp / "supervisor.out", tmp / "fake_vllm_delay")
    engine.set_delay(0)
    reboot = tmp / "reboot.sh"
    reboot.write_text('#!/bin/sh\ntouch "$TRISHOOL_TEST_REBOOT_MARKER"\nkill -9 $PPID\n')
    reboot.chmod(0o755)
    # The e2e box admits with expect_gpus, but this machine has no GPU. A healthy probe
    # keeps the watchdog from treating that as gpu_gone. Inventory queries still fail.
    bindir = tmp / "bin"
    bindir.mkdir()
    smi = bindir / "nvidia-smi"
    smi.write_text(
        "#!/bin/sh\n"
        'for a in "$@"; do\n'
        '  case "$a" in\n'
        "    --query-gpu=index,temperature.gpu,*)\n"
        "      echo '0, 40, 100, 0, 0, 0x0'\n"
        "      exit 0\n"
        "      ;;\n"
        "  esac\n"
        "done\n"
        "exit 127\n"
    )
    smi.chmod(0o755)
    (tmp / "boot_id").write_text("boot-initial")
    world = World(tmp, plat, engine, main_proxy, backup_proxy, ca, user, ca_pub, data_key)
    engine.start()
    try:
        yield world
    finally:
        for a in world.agents:
            await a.stop()
        engine.stop()
        await main_proxy.cut()
        await backup_proxy.cut()
        await plat.stop()
        for h in handlers:
            logs.log.removeHandler(h)
            h.close()
        shutil.rmtree(tmp / "data" / "models", ignore_errors=True)
