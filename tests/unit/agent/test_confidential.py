"""A confidential agent serves sealed traffic and has no shell. SSH keeps the shell and cannot."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import asyncssh
import pytest

from trishool_miner.agent import ssh
from trishool_miner.agent.config import AgentConfig, ConfigError
from trishool_miner.agent.line.watchdog import Watchdog
from trishool_miner.agent.runtime import AgentRuntime
from trishool_miner.agent.serve.server import FAILED_CODES
from trishool_miner.protocol import signing
from trishool_miner.protocol.e2e import Opener, open_request

from .conftest import make_config
from .line.fakeplat import FakePlatform, PlatConn
from .stubs import StubEngine, StubServer
from .test_config_logs import ENV, PUB
from .test_runtime import Release, do_load, request_body

PROMPT = "sealed-secret-prompt"
MODEL = "served-m"


def _sealed(keys: Any, content: Any, request_id: str, **extra: Any) -> tuple[dict[str, Any], str]:
    opener = Opener(signing.from_text(keys.e2e_key))
    blob, nbytes = opener.seal_blob(
        {"model": MODEL, "messages": [{"role": "user", "content": content}], **extra}
    )
    body = {
        "request_id": request_id,
        "blob": blob,
        "headers": {
            "model": MODEL,
            "max_tokens": 16,
            "body_bytes": nbytes,
            "stream": False,
            "path": "/v1/chat/completions",
        },
        "trishool": {"client_nonce": "n-1", "cache_salt": "platform-salt"},
    }
    return body, blob


@dataclass
class Running:
    release: Release
    runtime: AgentRuntime
    engine: StubEngine
    server: StubServer
    task: asyncio.Task[None]
    conn: PlatConn


async def _start(plat: FakePlatform, tmp_path: Path, **cfg: Any) -> Running:
    release = Release(tmp_path, plat)
    config = make_config(plat, tmp_path, **cfg)
    engine, server = StubEngine(), StubServer()

    async def served_name() -> str:
        return MODEL

    server.served_name = served_name  # type: ignore[attr-defined]
    watchdog = Watchdog(
        config.state_file, config.restart_after_s, config.reboot_after_s, exit_fn=lambda _code: None
    )
    runtime = AgentRuntime(config, engine, server, watchdog=watchdog, http=release.server.client())
    task = asyncio.create_task(runtime.run())
    try:
        conn = await plat.wait_admitted()
    except BaseException:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        raise
    return Running(release, runtime, engine, server, task, conn)


async def _stop(running: Running) -> None:
    gateway = running.runtime.gateway
    if gateway is not None:
        with contextlib.suppress(Exception):
            await gateway.close_all("test_done")
    if not running.task.done():
        running.task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await running.task


def test_confidential_with_ssh_keys_refuses_to_start(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="confidential"):
        AgentConfig(
            line_url="wss://platform.example/v1/box/connect",
            control_pubkey=PUB,
            miner_key="trmk_supersecret",
            data_dir=tmp_path,
            confidential=True,
            ssh_ca_pubkeys=["ssh-ed25519 AAA ca"],
        )
    with pytest.raises(ConfigError, match="confidential"):
        AgentConfig.from_env(
            {
                **ENV,
                "TRISHOOL_CONFIDENTIAL": "true",
                "TRISHOOL_SSH_CA_PUBKEYS": "ssh-ed25519 AAA ca",
            }
        )


def test_empty_ca_keys_still_require_the_gateway(tmp_path: Path) -> None:
    config = AgentConfig(
        line_url="wss://platform.example/v1/box/connect",
        control_pubkey=PUB,
        miner_key="trmk_supersecret",
        data_dir=tmp_path,
        tee_mode="fake",
        allow_insecure=True,
        confidential=False,
        ssh_ca_pubkeys=[],
    )
    with pytest.raises(ValueError, match="at least one CA public key is required"):
        AgentRuntime(config, StubEngine(), StubServer())


async def test_confidential_agent_serves_sealed_request_and_has_no_shell(
    plat: FakePlatform, tmp_path: Path
) -> None:
    running = await _start(plat, tmp_path, confidential=True, ssh_ca_pubkeys=[])
    try:
        assert running.runtime.gateway is None
        assert "host_key" not in running.conn.hello["declared"]
        assert (await do_load(plat, running.conn, running.release))["ok"]
        body, _blob = _sealed(running.runtime.keys, PROMPT, "e2e-conf")
        await plat.send(running.conn, "e2e_request", body)
        await plat.wait_for(lambda: running.conn.of("done") != [])
        assert PROMPT.upper() in running.conn.of("chunk")[0]["data"]
        assert running.server.handled[0].messages[0]["content"] == PROMPT

        await plat.send(running.conn, "ssh_open", {"session_id": "s-conf"})
        await plat.wait_for(lambda: running.conn.of("ssh_close") != [])
        assert running.conn.of("ssh_close") == [{"session_id": "s-conf", "reason": "ssh_disabled"}]
        await plat.send(
            running.conn,
            "ssh_data",
            {"session_id": "unknown", "data": signing.to_text(b"x")},
        )
        await plat.send(running.conn, "ssh_close", {"session_id": "unknown", "reason": "bye"})
        await plat.send(running.conn, "request", request_body("after-ssh"))
        await plat.wait_for(lambda: len(running.conn.of("done")) == 2)
        assert running.conn.of("ssh_close") == [{"session_id": "s-conf", "reason": "ssh_disabled"}]
        assert running.conn.of("ssh_data") == []
    finally:
        await _stop(running)


async def test_a_sealed_request_outside_the_allow_list_is_the_customers_fault(
    plat: FakePlatform, tmp_path: Path
) -> None:
    running = await _start(plat, tmp_path, confidential=True, ssh_ca_pubkeys=[])
    try:
        assert (await do_load(plat, running.conn, running.release))["ok"]
        part = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}
        body, _blob = _sealed(running.runtime.keys, [part], "e2e-video")

        await plat.send(running.conn, "e2e_request", body)
        await plat.wait_for(lambda: running.conn.of("failed") != [])

        assert running.conn.of("failed")[-1] == {"request_id": "e2e-video", "code": "invalid_input"}
        assert running.server.handled == []
    finally:
        await _stop(running)


async def test_ssh_agent_refuses_sealed_request_and_still_opens_ssh(
    plat: FakePlatform, tmp_path: Path
) -> None:
    ca = asyncssh.generate_private_key("ssh-ed25519")
    pub = ca.export_public_key("openssh").decode().strip()
    running = await _start(plat, tmp_path, ssh_ca_pubkeys=[pub])
    try:
        gateway = running.runtime.gateway
        assert isinstance(gateway, ssh.SshGateway)
        assert gateway.config.principal == "trishool-ops" and gateway.config.max_sessions == 2
        assert running.conn.hello["declared"]["host_key"] == gateway.host_public_key
        assert (await do_load(plat, running.conn, running.release))["ok"]

        body, blob = _sealed(running.runtime.keys, PROMPT, "e2e-ssh")
        await plat.send(running.conn, "e2e_request", body)
        await plat.wait_for(lambda: running.conn.of("failed") != [])
        assert running.conn.of("failed")[-1] == {
            "request_id": "e2e-ssh",
            "code": "e2e_not_confidential",
        }
        assert FAILED_CODES["e2e_not_confidential"] == "e2e_not_confidential"
        assert running.server.handled == []
        assert PROMPT not in str(running.conn.of("failed"))
        opened = open_request(running.runtime.keys, blob, 0)
        assert opened.body["messages"][0]["content"] == PROMPT

        await plat.send(running.conn, "request", request_body("plain-1"))
        await plat.wait_for(lambda: running.conn.of("done") != [])
        assert running.server.handled[0].request_id == "plain-1"

        await plat.send(running.conn, "ssh_open", {"session_id": "s-ops"})
        await plat.wait_for(
            lambda: gateway.active_sessions == 1 or running.conn.of("ssh_close") != []
        )
        assert gateway.active_sessions == 1
        assert all(item["reason"] != "ssh_disabled" for item in running.conn.of("ssh_close"))
    finally:
        await _stop(running)
