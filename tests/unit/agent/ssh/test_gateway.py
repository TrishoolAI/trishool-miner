from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any

import asyncssh
import pytest

from .conftest import Bastion, Pki, posix_only

pytestmark = posix_only


async def test_exec_and_pty_recorded(bastion: Bastion, pki: Pki) -> None:
    async with await bastion.connect("s1", client_keys=[(pki.user, pki.cert())]) as conn:
        r = await conn.run("echo hello", check=True)
        assert r.stdout == "hello\n"
        async with conn.create_process("/bin/sh", term_type="xterm", term_size=(100, 30)) as p:
            p.stdin.write("echo hi; exit\n")
            out = await p.stdout.read()
            assert "hi" in out
    await bastion.wait_for(lambda: bastion.has_final("s1"))
    header, events, final = bastion.recording("s1")
    assert final
    assert header["version"] == 2
    assert "width" in header and "height" in header and "timestamp" in header
    t = header["trishool"]
    assert t["session_id"] == "s1"
    assert t["cert_key_id"] == "alice-req-1" and t["cert_serial"] == 42
    assert t["principals"] == ["trishool-ops"]
    assert t["host_key_fingerprint"] == bastion.gateway.host_key_fingerprint  # type: ignore[union-attr]
    assert t["valid_before"] > t["valid_after"]
    text = bastion.output_text("s1")
    assert "hello" in text and "hi" in text
    assert any(e[1] == "i" and "echo hi" in e[2] for e in events)
    assert all(isinstance(e[0], float) for e in events)
    assert bastion.gateway.active_sessions == 0  # type: ignore[union-attr]


async def test_host_key_info(bastion: Bastion) -> None:
    gw = bastion.gateway
    assert gw is not None
    assert gw.host_key_fingerprint.startswith("SHA256:")
    assert gw.host_public_key.startswith("ssh-ed25519 ")
    pub = asyncssh.import_public_key(gw.host_public_key)
    assert pub.get_fingerprint("sha256") == gw.host_key_fingerprint


async def _refused(bastion: Bastion, sid: str, **kwargs: Any) -> str:
    with pytest.raises(asyncssh.PermissionDenied):
        await bastion.connect(sid, **kwargs)
    await bastion.wait_for(lambda: bastion.has_final(sid))
    header, events, final = bastion.recording(sid)
    assert final and header["version"] == 2
    markers = [e[2] for e in events if e[1] == "m"]
    assert len(markers) == 1 and markers[0].startswith("auth_failed: ")
    return str(markers[0])


async def test_expired_cert_refused_no_process(make_bastion: Any, pki: Pki, tmp_path: Path) -> None:
    marker = tmp_path / "spawned"
    b: Bastion = make_bastion(
        shell_command=["/bin/sh", "-c", f"touch {marker}; sleep 5"], recording_flush_interval_s=0.2
    )
    now = time.time()
    cert = pki.cert(valid_after=now - 7200, valid_before=now - 3600)
    m = await _refused(b, "x1", client_keys=[(pki.user, cert)])
    assert m == "auth_failed: cert_expired"
    await asyncio.sleep(0.2)
    assert not marker.exists()
    assert b.gateway.active_sessions == 0  # type: ignore[union-attr]


async def test_not_yet_valid_cert(bastion: Bastion, pki: Pki) -> None:
    now = time.time()
    cert = pki.cert(valid_after=now + 3600, valid_before=now + 7200)
    m = await _refused(bastion, "x2", client_keys=[(pki.user, cert)])
    assert m.endswith("cert_not_yet_valid")


async def test_other_ca_refused(bastion: Bastion, pki: Pki) -> None:
    cert = pki.cert(ca=pki.other_ca)
    m = await _refused(bastion, "x3", client_keys=[(pki.user, cert)])
    assert m.endswith("untrusted_ca")


async def test_wrong_principal_refused(bastion: Bastion, pki: Pki) -> None:
    cert = pki.cert(principals=["somebody-else"])
    m = await _refused(bastion, "x4", client_keys=[(pki.user, cert)])
    assert m.endswith("wrong_principal")


async def test_plain_key_refused(bastion: Bastion, pki: Pki) -> None:
    m = await _refused(bastion, "x5", client_keys=[pki.user])
    assert m.endswith("plain_key_refused")


async def test_password_refused(bastion: Bastion) -> None:
    await _refused(bastion, "x6", client_keys=None, password="hunter2", preferred_auth="password")  # noqa: S106


async def test_env_scrubbed(bastion: Bastion, pki: Pki, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRISHOOL_MINER_KEY", "secret")
    monkeypatch.setenv("TRISHOOL_ALLOWED", "yes")
    bastion.gateway.config.allowed_env = ("TRISHOOL_ALLOWED",)  # type: ignore[union-attr]
    async with await bastion.connect("e1", client_keys=[(pki.user, pki.cert())]) as conn:
        r = await conn.run("env", check=True)
        out = str(r.stdout)
        assert "secret" not in out and "TRISHOOL_MINER_KEY" not in out
        assert "TRISHOOL_ALLOWED=yes" in out
        assert "PATH=" in out and "HOME=" in out
    async with await bastion.connect("e2", client_keys=[(pki.user, pki.cert())]) as conn:
        async with conn.create_process("env", term_type="xterm") as p:
            out = await p.stdout.read()
        assert "secret" not in out and "TERM=xterm" in out


async def test_unenterable_home_falls_back_to_root_dir(
    make_bastion: Any, pki: Pki, tmp_path: Path
) -> None:
    home = tmp_path / "locked"
    home.mkdir(mode=0o000)
    b: Bastion = make_bastion(home=str(home), recording_flush_interval_s=0.2)
    try:
        async with await b.connect("h1", client_keys=[(pki.user, pki.cert())]) as conn:
            r = await conn.run("pwd", check=True)
        assert r.stdout == "/\n"
    finally:
        home.chmod(0o700)
        await b.gateway.close_all("test_end")  # type: ignore[union-attr]


@pytest.mark.parametrize("pty", [False, True])
async def test_spawn_failure_reported(make_bastion: Any, pki: Pki, pty: bool) -> None:
    b: Bastion = make_bastion(
        shell_command=["/nonexistent/shell"],
        recording_flush_interval_s=0.2,
        home="/tmp",  # noqa: S108
    )
    try:
        async with await b.connect("f1", client_keys=[(pki.user, pki.cert())]) as conn:
            if pty:
                async with conn.create_process(term_type="xterm") as p:
                    out = await p.stdout.read()
                    await p.wait()
                status = p.exit_status
            else:
                r = await conn.run("id", check=False)
                out, status = str(r.stderr), r.exit_status
        assert status == 127
        assert "cannot start shell (FileNotFoundError)" in out
        await b.wait_for(lambda: b.has_final("f1"))
        assert "cannot start shell" in b.output_text("f1")
    finally:
        await b.gateway.close_all("test_end")  # type: ignore[union-attr]


async def test_too_many_sessions(make_bastion: Any, pki: Pki) -> None:
    b: Bastion = make_bastion(max_sessions=1, recording_flush_interval_s=0.2)
    conn = await b.connect("a", client_keys=[(pki.user, pki.cert())])
    await b.gateway.on_open("b")  # type: ignore[union-attr]
    assert {"session_id": "b", "reason": "too_many_sessions"} in b.closes()
    assert b.gateway.active_sessions == 1  # type: ignore[union-attr]
    conn.abort()
    await b.gateway.close_all("done")  # type: ignore[union-attr]


async def test_forwarding_refused(bastion: Bastion, pki: Pki) -> None:
    async with await bastion.connect("f1", client_keys=[(pki.user, pki.cert())]) as conn:
        with pytest.raises(asyncssh.ChannelOpenError):
            await conn.open_connection("127.0.0.1", 22)
        with pytest.raises(asyncssh.ChannelOpenError):
            await conn.open_unix_connection("/tmp/x")  # noqa: S108
        with pytest.raises(asyncssh.ChannelListenError):
            await conn.forward_remote_port("", 0, "localhost", 22)
        with pytest.raises(asyncssh.ChannelOpenError):
            async with conn.start_sftp_client():
                pass
        r = await conn.run("echo ok", check=True)
        assert r.stdout == "ok\n"


async def test_platform_close_kills_child(make_bastion: Any, pki: Pki, tmp_path: Path) -> None:
    pidfile = tmp_path / "pid"
    b: Bastion = make_bastion(
        shell_command=["/bin/sh", "-c", f"echo $$ > {pidfile}; sleep 300"],
        recording_flush_interval_s=0.2,
    )
    conn = await b.connect("k1", client_keys=[(pki.user, pki.cert())])
    proc = await conn.create_process(term_type="xterm")
    await b.wait_for(lambda: pidfile.exists() and pidfile.read_text().strip() != "")
    pid = int(pidfile.read_text())
    await b.gateway.on_close("k1", "revoked")  # type: ignore[union-attr]
    await b.wait_for(lambda: not _alive(pid))
    header, _events, final = b.recording("k1")
    assert final and header["trishool"]["cert_key_id"] == "alice-req-1"
    assert b.gateway.active_sessions == 0  # type: ignore[union-attr]
    proc.close()
    conn.abort()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # zombie reaped by asyncio; treat still-present-but-not-ours as alive
    return True


async def test_recording_chunking(make_bastion: Any, pki: Pki) -> None:
    b: Bastion = make_bastion(recording_flush_bytes=2000, recording_flush_interval_s=60)
    async with await b.connect("c1", client_keys=[(pki.user, pki.cert())]) as conn:
        await conn.run("head -c 20000 /dev/zero | tr '\\0' 'a'", check=True)
    await b.wait_for(lambda: b.has_final("c1"))
    parts = [x for t, x in b.sent if t == "ssh_recording"]
    assert len(parts) > 2
    assert [p["final"] for p in parts] == [False] * (len(parts) - 1) + [True]
    assert b.output_text("c1").count("a") == 20000


async def test_idle_timeout(make_bastion: Any, pki: Pki) -> None:
    b: Bastion = make_bastion(idle_timeout_s=0.5, recording_flush_interval_s=0.2)
    conn = await b.connect("i1", client_keys=[(pki.user, pki.cert())])
    proc = await conn.create_process("sleep 30")
    await b.wait_for(lambda: {"session_id": "i1", "reason": "idle_timeout"} in b.closes())
    assert b.recording("i1")[2]
    proc.close()
    conn.abort()


async def test_unknown_session_ignored(bastion: Bastion) -> None:
    await bastion.gateway.on_data("nope", b"x")  # type: ignore[union-attr]
    await bastion.gateway.on_close("nope", None)  # type: ignore[union-attr]


async def test_logs_have_no_payload(
    bastion: Bastion, pki: Pki, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    async with await bastion.connect("l1", client_keys=[(pki.user, pki.cert())]) as conn:
        r = await conn.run('echo hello-pay""load-marker', check=True)
        assert "hello-payload-marker" in str(r.stdout)
    await bastion.wait_for(lambda: bastion.has_final("l1"))
    text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "hello-payload-marker" not in text
    assert "alice-req-1" in text and "l1" in text
