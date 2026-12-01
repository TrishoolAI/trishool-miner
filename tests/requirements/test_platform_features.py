"""Dev-platform behaviours beyond the DoD list: rechecks, offline detection, admin actions."""

from __future__ import annotations

import os
import signal
import sys

import httpx
import pytest

from devplatform import sshtools

from .harness import World


@pytest.mark.parametrize("world", [{"recheck_min_s": 0.3, "recheck_max_s": 0.6}], indirect=True)
async def test_random_rechecks_run_and_pass(world: World) -> None:
    world.launch_agent()
    rec = await world.wait_active()
    await world.plat.wait_for(lambda: len(rec.rechecks) >= 2, 20)
    assert all(r["passed"] for r in rec.rechecks) and rec.state == "active"


@pytest.mark.parametrize(
    "world",
    [{"offline_after_s": 2.0, "offline_check_s": 0.2, "ping_interval_s": None}],
    indirect=True,
)
@pytest.mark.skipif(sys.platform == "win32", reason="needs SIGSTOP")
async def test_offline_after_missing_heartbeats_state_unchanged(world: World) -> None:
    runner = world.launch_agent()
    rec = await world.wait_active()
    assert runner.proc is not None
    os.kill(runner.proc.pid, signal.SIGSTOP)
    try:
        await world.plat.wait_for(lambda: rec.connection == "offline", 15)
        assert rec.state == "active"  # offline is a connection state; the server state stays
    finally:
        os.kill(runner.proc.pid, signal.SIGCONT)
    await world.plat.wait_for(lambda: rec.connection == "connected", 15)
    reasons = [e["reason"] for e in world.plat.timeline.entries if e["kind"] == "connection"]
    assert "heartbeat_timeout" in reasons and "heartbeat_resumed" in reasons


async def test_restart_engine_drain_and_non_streaming(world: World) -> None:
    world.launch_agent()
    rec = await world.wait_active()
    admin = world.plat.admin_url
    gen = world.engine.generation()
    assert gen is not None

    async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
        r = await client.post(
            admin + "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "stream": False},
        )
        out = r.json()
        assert out["trishool_receipt"]["verify"]["ok"] is True
        assert out["choices"][0]["message"]["content"].startswith("hello")

        assert (await client.post(admin + "/admin/restart_engine", json={})).status_code == 200
        await world.plat.wait_for(lambda: (world.engine.generation() or 0) > gen, 20)
        await world.plat.wait_for(lambda: rec.state == "active" and rec.engine_ready, 30)

        assert (
            await client.post(admin + "/admin/drain", json={"deadline_s": 5})
        ).status_code == 200
        await world.plat.wait_for(lambda: rec.state == "draining")
        r = await client.post(
            admin + "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert "no_active_box" in r.text
        assert (await client.get(admin + "/admin/status")).json()["servers"][0][
            "state"
        ] == "draining"


async def test_admin_is_localhost_only_and_weights_only_serve_ciphertext(world: World) -> None:
    async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
        base = f"http://127.0.0.1:{world.plat.weights_port}/tiny-1"
        assert (await client.get(f"{base}/manifest.json")).status_code == 404
        assert (await client.get(f"{base}/../data.key")).status_code in (403, 404)
        r = await client.get(f"{base}/weights.bin.wenc", headers={"Range": "bytes=0-7"})
        assert r.status_code == 206 and r.content[:6] == b"TWENC1"
        head = await client.head(f"{base}/weights.bin.wenc")
        assert head.status_code == 200 and int(head.headers["content-length"]) > 200_000
        bad = await client.get(f"{base}/weights.bin.wenc", headers={"Range": "bytes=9999999-"})
        assert bad.status_code == 416


async def test_cli_ssh_command(world: World) -> None:
    """`python -m devplatform ssh <id> --cmd ...` against the running platform."""
    import asyncio

    world.launch_agent()
    rec = await world.wait_active()
    cert = sshtools.issue_cert_files(world.ca_key, world.user_key, "trishool-ops", "1h")
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "devplatform",
        "ssh",
        rec.server_id,
        "--admin",
        world.plat.admin_url,
        "--user-key",
        str(world.user_key),
        "--cert",
        str(cert),
        "--cmd",
        "echo from-cli",
        stdout=asyncio.subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    out, _ = await asyncio.wait_for(proc.communicate(), 30)
    assert proc.returncode == 0 and out.decode().strip() == "from-cli"
