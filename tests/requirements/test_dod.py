"""Definition-of-Done checks, one scenario each, with the REAL agent process, the REAL engine
supervisor (fake `vllm` behind it) and the in-process dev platform."""

from __future__ import annotations

import asyncio
import hashlib
import json
import signal
import time
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.protocol.receipt import verify_receipt

from .harness import ANSWER_MARKER, PROMPT_MARKER, ScriptedBox, World


def _receipt(events: list[dict[str, Any] | str]) -> dict[str, Any]:
    last = [e for e in events if isinstance(e, dict) and "trishool_receipt" in e]
    assert last, events
    receipt: dict[str, Any] = last[-1]["trishool_receipt"]
    return receipt


def _text(events: list[dict[str, Any] | str]) -> str:
    out = ""
    for e in events:
        if isinstance(e, dict):
            for c in e.get("choices", []):
                out += (c.get("delta") or {}).get("content") or ""
    return out


async def test_1_admission_to_active_and_receipt(world: World) -> None:
    world.launch_agent()
    rec = await world.wait_active()
    assert rec.server_id.startswith("srv-")
    # weights: downloaded, decrypted, hash-checked on the box
    model_dir = world.data / "models" / "tiny-1"
    for f in world.plat.release.manifest["files"]:  # type: ignore[union-attr]
        data = (model_dir / f["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == f["sha256"]
    assert world.plat.weights_gets > 0
    states = [e["to"] for e in world.plat.timeline.entries if e["kind"] == "state"]
    for want in ("hardware_verified", "declared", "starting", "active"):
        assert want in states
    assert states.index("hardware_verified") < states.index("declared") < states.index("active")
    # the platform saw heartbeats
    await world.plat.wait_for(lambda: rec.beats >= 2)

    events = await world.chat(f"say hi {PROMPT_MARKER}")
    assert events[-1] == "[DONE]"
    assert "hello from fake vllm" in _text(events)
    chunks = [e for e in events if isinstance(e, dict) and "choices" in e]
    assert len(chunks) > 3  # streamed, not one blob
    tr = _receipt(events)
    assert tr["verify"] == {"ok": True, "failed_step": None}
    receipt = tr["receipt"]
    assert receipt["outcome"] == "completed" and receipt["tokens"]["output"] == 9
    assert receipt["attestation_id"] == rec.attestation_id
    # independent re-verification, including the attestation step
    res = verify_receipt(
        receipt, rec.session_pubkey, attestation_lookup=world.plat.attestations.get
    )
    assert res.ok
    entry = world.plat.request_log[-1]
    assert entry["verify_ok"] is True and entry["outcome"] == "completed"


async def test_2a_platform_side_replay_refused(world: World) -> None:
    """A recorded evidence cannot be replayed: same connection, or a new one."""
    plat = world.plat
    box = ScriptedBox(world)
    ch1 = (await box.connect())["body"]
    env1 = box.sign("evidence", await box.evidence(ch1))
    await box.ws.send(json.dumps(env1))
    assert (await box.recv())["type"] == "admitted"

    # (i) the same signed envelope replayed on the same connection is dropped (old seq)
    await box.ws.send(json.dumps(env1))
    await plat.wait_for(lambda: plat.dropped["out_of_order"] >= 1)
    assert await box.closed_with() == 4400
    await box.close()
    await plat.wait_for(
        lambda: bool(plat.servers) and next(iter(plat.servers.values())).conn is None
    )

    # (ii) the captured envelope on a NEW connection: signed correctly, but its nonce is spent
    ch2 = (await box.connect())["body"]
    assert ch2["nonce"] != ch1["nonce"]
    await box.ws.send(json.dumps(env1))
    reply = await box.recv()
    assert reply["type"] == "refused" and reply["body"]["code"] == "challenge"
    assert plat.refusals[-1] == "challenge"
    assert await box.closed_with() == 4403
    await box.close()


async def test_12_one_line_per_box(world: World) -> None:
    world.launch_agent()
    rec = await world.wait_active()
    box = ScriptedBox(world)  # a second boot of the same hardware while the first is connected
    ch = (await box.connect())["body"]
    await box.ws.send(json.dumps(box.sign("evidence", await box.evidence(ch))))
    assert await box.closed_with() == 4409  # second_line
    assert world.plat.refusals[-1] == "one_line_per_box"
    assert rec.connection == "connected" and rec.state == "active"
    await box.close()
    # the same session key dialling twice is closed at hello
    first, dup = ScriptedBox(world), ScriptedBox(world)
    dup.keys = first.keys
    assert (await first.connect())["type"] == "challenge"
    from websockets.exceptions import ConnectionClosed

    with pytest.raises(ConnectionClosed) as ei:
        await dup.connect()
    assert ei.value.rcvd is not None and ei.value.rcvd.code == 4409
    await first.close()
    await dup.close()


async def test_2b_box_side_reused_and_expired_nonce(world: World) -> None:
    world.launch_agent()
    rec = await world.wait_active()
    conn = rec.conn
    assert conn is not None
    plat = world.plat

    ch = plat.issue_challenge(conn, "recheck", model_release_id="tiny-1")
    await plat.order(conn, "recheck", {"nonce": ch.nonce})
    await plat.wait_for(lambda: len(rec.rechecks) == 1)  # box answered once; platform verified it
    assert ch.used and plat.refusals == [] and rec.rechecks[0]["passed"] is True
    await plat.order(conn, "recheck", {"nonce": ch.nonce})  # the very same nonce again
    await plat.wait_for(lambda: "refused" in rec.errors)  # the box says no: order_result refused
    assert rec.errors.count("refused") == 1
    await asyncio.sleep(0.5)
    assert len(rec.rechecks) == 1  # still only one answer to that nonce

    fresh = plat.issue_challenge(conn, "recheck", model_release_id="tiny-1")
    # 31 s late: past the 30 s clock allowance, so the box refuses and sends no evidence
    await plat.order(conn, "recheck", {"nonce": fresh.nonce}, expires_in_ms=-31_000)
    await plat.wait_for(lambda: rec.errors.count("refused") == 2)
    assert not fresh.used  # no evidence came back for it


def _listening_sockets(pid: int) -> list[str] | None:
    import shutil
    import subprocess
    import sys

    if sys.platform.startswith("linux"):
        inodes = set()
        import os

        for fd in os.listdir(f"/proc/{pid}/fd"):
            try:
                tgt = os.readlink(f"/proc/{pid}/fd/{fd}")
            except OSError:
                continue
            if tgt.startswith("socket:["):
                inodes.add(tgt[8:-1])
        out = []
        for name in ("tcp", "tcp6"):
            for line in Path(f"/proc/net/{name}").read_text().splitlines()[1:]:
                f = line.split()
                if f[3] == "0A" and f[9] in inodes:  # LISTEN
                    out.append(f"{name}:{f[1]}")
        for line in Path("/proc/net/udp").read_text().splitlines()[1:]:
            if line.split()[9] in inodes:
                out.append("udp")
        for line in Path("/proc/net/unix").read_text().splitlines()[1:]:
            f = line.split()
            if len(f) > 6 and f[6] in inodes and int(f[3], 16) & 0x10000:  # SO_ACCEPTCON
                out.append("unix-listen")
        return out
    lsof = shutil.which("lsof")
    if lsof is None:
        return None
    res = subprocess.run(  # noqa: S603
        [lsof, "-nP", "-a", "-p", str(pid), "-i"], capture_output=True, text=True, check=False
    )
    return [ln for ln in res.stdout.splitlines()[1:] if "LISTEN" in ln or "UDP" in ln]


async def test_2c_no_listening_sockets_and_forged_recheck(world: World) -> None:
    runner = world.launch_agent()
    rec = await world.wait_active()
    assert runner.proc is not None
    listening = _listening_sockets(runner.proc.pid)
    if listening is None:
        pytest.skip("no way to list sockets here")
    assert listening == [], f"agent opens listening sockets: {listening}"

    # an order that looks platform-made but is signed by someone else: no evidence, no answer
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from trishool_miner.protocol import signing

    plat, conn = world.plat, rec.conn
    assert conn is not None
    ch = plat.issue_challenge(conn, "recheck", model_release_id="tiny-1")
    conn.out_seq += 1
    forged = signing.sign(
        Ed25519PrivateKey.generate(),
        {
            "v": 1,
            "type": "order",
            "seq": conn.out_seq,
            "body": {
                "order_id": "ord-forged",
                "action": "recheck",
                "args": {"nonce": ch.nonce},
                "to": conn.session_key,
                "expires_at": int(time.time() * 1000) + 30_000,
            },
        },
    )
    await plat.send_envelope(conn, forged)
    await asyncio.sleep(1.5)
    assert not ch.used and rec.errors == []
    # the agent is still healthy and answers a genuine recheck
    result = await plat.recheck(rec.server_id)
    assert result["passed"] is True


async def test_3a_altered_receipt_fails_verification(world: World) -> None:
    world.launch_agent()
    rec = await world.wait_active()
    receipt = _receipt(await world.chat("hi"))["receipt"]
    lookup = world.plat.attestations.get
    assert verify_receipt(receipt, rec.session_pubkey, lookup).ok
    for field, value in (
        ("tokens", {**receipt["tokens"], "output": 9999}),
        ("outcome", "interrupted"),
        ("model_release_id", "other"),
    ):
        bad = {**receipt, field: value}
        res = verify_receipt(bad, rec.session_pubkey, lookup)
        assert not res.ok and res.failed_step == "signature", field


async def test_3b_killed_box_mid_stream_sends_no_receipt(world: World) -> None:
    runner = world.launch_agent(auto_restart=False)
    rec = await world.wait_active()
    world.engine.set_delay(0.4)
    events = await world.chat("tell me a story", max_events=3)  # reading the stream begins
    assert any(isinstance(e, dict) and "choices" in e for e in events)
    # kill the agent while the answer is still streaming, then read the rest of the stream
    import httpx

    body = {"messages": [{"role": "user", "content": "again"}], "stream": True}
    got: list[Any] = []
    async with (
        httpx.AsyncClient(trust_env=False, timeout=30) as client,
        client.stream("POST", world.plat.admin_url + "/v1/chat/completions", json=body) as r,
    ):
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            got.append(line[6:] if line[6:] == "[DONE]" else json.loads(line[6:]))
            if len(got) == 2:
                runner.kill(signal.SIGKILL)
    errs = [e for e in got if isinstance(e, dict) and "error" in e]
    assert errs and errs[-1]["error"]["code"] == "stream_interrupted"
    assert not any(isinstance(e, dict) and "trishool_receipt" in e for e in got)
    await world.plat.wait_for(
        lambda: any(e["outcome"] == "stream_interrupted" for e in world.plat.request_log)
    )
    interrupted = [e for e in world.plat.request_log if e["outcome"] == "stream_interrupted"]
    assert all(e["receipt"] is False for e in interrupted)
    assert not any(
        e["receipt"] for e in world.plat.request_log if e["outcome"] == "stream_interrupted"
    )
    assert rec.connection == "offline"


def _agent_events(world: World, name: str) -> list[dict[str, Any]]:
    out = []
    for line in world.agent_out.read_text(errors="replace").splitlines():
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("event") == name:
            out.append(obj)
    return out


async def test_4a_network_cut_redial_backup_same_session_no_engine_reload(world: World) -> None:
    runner = world.launch_agent()
    rec = await world.wait_active()
    gen = world.engine.generation()
    session, gets, att = rec.session_pubkey, world.plat.weights_gets, rec.attestation_id
    main_before = world.main_proxy.accepted
    assert world.backup_proxy.accepted == 0

    await world.main_proxy.cut()  # the main URL is gone; the backup one still works
    await world.plat.wait_for(lambda: rec.admissions == 2 and rec.connection == "connected", 30)
    await world.plat.wait_for(lambda: rec.state == "active")
    assert world.backup_proxy.accepted >= 1 and world.main_proxy.accepted == main_before
    # three failed dials on the main URL before the backup was tried
    assert max(e.get("count", 0) for e in _agent_events(world, "redial")) >= 3
    conns = [e for e in world.plat.timeline.entries if e["kind"] == "connection"]
    assert [e["to"] for e in conns][-2:] == ["offline", "connected"]
    # same boot: same session key, no new process, engine untouched, no new download
    assert rec.session_pubkey == session and runner.starts == 1
    assert world.engine.generation() == gen
    assert world.plat.weights_gets == gets
    assert rec.attestation_id == att  # same session: the first admission's record still stands
    events = await world.chat("after the blip")
    assert _receipt(events)["verify"]["ok"] is True


async def test_4b_long_cut_restarts_process_without_reboot(world: World) -> None:
    runner = world.launch_agent(TRISHOOL_RESTART_AFTER_S="3", TRISHOOL_REBOOT_AFTER_S="6")
    rec = await world.wait_active()
    server_id, session, gets = rec.server_id, rec.session_pubkey, world.plat.weights_gets
    boot1 = world.boot_id_file.read_text()

    await world.main_proxy.cut()
    await world.backup_proxy.cut()
    await world.plat.wait_for(lambda: runner.starts >= 2, 30)
    await asyncio.sleep(8)  # past the old 6 s outage-reboot timer
    assert not world.reboot_marker.exists()
    assert runner.starts >= 2  # process restarted; the box stayed up
    assert [e for e in _agent_events(world, "watchdog_restart")]
    assert not [e for e in _agent_events(world, "reboot")]
    assert world.boot_id_file.read_text() == boot1

    await world.main_proxy.start()
    await world.backup_proxy.start()
    await world.plat.wait_for(lambda: rec.admissions >= 2 and rec.session_pubkey != session, 30)
    assert world.server().server_id == server_id  # same box, process restarted, no reboot
    await world.wait_active(40)
    reasons = [e["reason"] for e in world.plat.timeline.entries if e["kind"] == "state"]
    assert "new_session" in reasons  # full admission again, state restarted from hardware_verified
    assert world.plat.weights_gets == gets  # weights came from the disk cache
    events = await world.chat("after the restart")
    assert _receipt(events)["verify"]["ok"] is True


async def test_5a_cert_opens_shell_over_line_with_recording(world: World) -> None:
    from devplatform import sshtools

    world.launch_agent()
    rec = await world.wait_active()
    cert = sshtools.issue_cert_files(world.ca_key, world.user_key, "trishool-ops", "2h")
    sess = await sshtools.connect(world.plat.admin_url, rec.server_id, world.user_key, cert)
    out, code = await sshtools.run_command(sess, "echo e2e-ok")
    assert code == 0 and out.strip() == "e2e-ok"
    sid = sess.session_id
    await sess.close()
    recording = world.plat.recordings[sid]
    await world.plat.wait_for(lambda: recording.final, 20)
    cast = recording.path.read_text().splitlines()
    assert json.loads(cast[0])["version"] == 2
    assert "e2e-ok" in "".join(
        json.loads(line)[2] for line in cast[1:] if json.loads(line)[1] == "o"
    )
    assert recording.gaps == 0
    assert (world.plat.recordings_dir / f"{sid}.cast").exists()


async def test_5b_expired_cert_gets_no_shell(world: World) -> None:
    import asyncssh

    from devplatform import sshtools

    world.launch_agent()
    rec = await world.wait_active()
    cert = sshtools.issue_cert_files(
        world.ca_key, world.user_key, "trishool-ops", "-1h", start="-3h"
    )
    with pytest.raises(asyncssh.Error):
        await sshtools.connect(world.plat.admin_url, rec.server_id, world.user_key, cert)
    await world.plat.wait_for(lambda: any(r.final for r in world.plat.recordings.values()), 20)
    (recording,) = world.plat.recordings.values()
    cast = [json.loads(line) for line in recording.path.read_text().splitlines()]
    assert not [e for e in cast[1:] if e[1] == "o"]  # no shell output bytes
    assert any(e[1] == "m" and "auth_failed" in e[2] for e in cast[1:])
    # a valid cert still works afterwards
    ok = sshtools.issue_cert_files(world.ca_key, world.user_key, "trishool-ops", "1h")
    sess = await sshtools.connect(world.plat.admin_url, rec.server_id, world.user_key, ok)
    out, _ = await sshtools.run_command(sess, "echo still-fine")
    await sess.close()
    assert out.strip() == "still-fine"


async def test_6_no_prompt_or_answer_text_in_any_log(marker_world: World) -> None:
    world = marker_world
    world.launch_agent()
    rec = await world.wait_active()
    events = await world.chat(f"please process {PROMPT_MARKER} now")
    assert ANSWER_MARKER in _text(events)  # the answer did flow through to the caller
    assert _receipt(events)["verify"]["ok"] is True
    await world.plat.wait_for(lambda: rec.in_flight == 0)
    await asyncio.sleep(1.5)  # a couple of heartbeats and status lines after the request
    texts = world.logs_text()
    assert texts["agent"] and "engine_state=ready" in texts["supervisor"]
    for name, text in texts.items():
        assert PROMPT_MARKER not in text, name
        assert ANSWER_MARKER not in text, name
    for path in world.plat.state_dir.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert PROMPT_MARKER.encode() not in data and ANSWER_MARKER.encode() not in data, path


async def test_7_container_stop_closes_the_line_with_shutdown_at_once(world: World) -> None:
    """GPU-3: a container stop (SIGTERM to the agent and the engine together) ends the line with
    a clean close, 1001 "shutdown", in seconds: the platform shows Offline at once instead of
    waiting for a ping timeout."""
    agent = world.launch_agent(auto_restart=False)
    rec = await world.wait_active()
    assert agent.proc is not None
    started = time.monotonic()
    agent._stopping = True
    agent.proc.send_signal(signal.SIGTERM)
    await asyncio.to_thread(world.engine.stop)
    await world.plat.wait_for(lambda: rec.connection == "offline", timeout=10)
    took = time.monotonic() - started
    assert rec.line_end == (1001, "shutdown")
    assert took < 5, took
