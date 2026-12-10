"""asyncssh server pieces: host key, certificate-only auth, scrubbed ops shell.

No listening socket: the gateway hands asyncssh one end of a socketpair per session
(``asyncssh.run_server``). Authentication is OpenSSH user certificates signed by our CA only.

Training (design §4a): while training access is open, a certificate naming `trishool-train` is also
accepted, and its shell runs in the training container through the relay, never here: a training
user must never get the agent's own shell (it can read the box key).
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import logging
import os
import pty
import signal
import struct
import termios
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import asyncssh
from asyncssh.public_key import decode_ssh_certificate

from trishool_miner.agent.ssh.config import SshConfig
from trishool_miner.agent.ssh.recording import Recorder
from trishool_miner.agent.training import relay_client
from trishool_miner.protocol.training import PRINCIPAL as TRAINING_PRINCIPAL

log = logging.getLogger("trishool_miner.agent.ssh.server")


def generate_host_key() -> asyncssh.SSHKey:
    """Fresh in-memory Ed25519 host key (never written to disk)."""
    return asyncssh.generate_private_key("ssh-ed25519")


def authorized_keys_text(config: SshConfig, training: bool = False) -> str:
    """One `cert-authority,principals="..."` line per CA key (and per principal)."""
    principals = [config.principal, TRAINING_PRINCIPAL] if training else [config.principal]
    lines = []
    for ca in config.ca_public_keys:
        parts = ca.strip().split()
        if len(parts) < 2:
            raise ValueError("invalid CA public key")
        for principal in principals:
            lines.append(f'cert-authority,principals="{principal}" {parts[0]} {parts[1]}')
    if not lines:
        raise ValueError("at least one CA public key is required")
    return "\n".join(lines) + "\n"


def scrubbed_env(config: SshConfig, term: str | None) -> dict[str, str]:
    """Environment for the ops shell. Never inherits the agent's environment."""
    env = {
        "PATH": config.path,
        "TERM": term or "xterm",
        "HOME": config.home,
        "LANG": config.lang,
    }
    for name in config.allowed_env:
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def kill_group(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


@dataclass
class ConnState:
    """Per-connection state shared between the gateway and the asyncssh callbacks."""

    config: SshConfig
    recorder: Recorder
    ca_keys: list[asyncssh.SSHKey]
    session_id: str
    host_key_fingerprint: str
    authenticated: bool = False
    fail_reason: str | None = None
    failures: int = 0
    pids: set[int] = field(default_factory=set)
    on_activity: Callable[[], None] = lambda: None
    conn: asyncssh.SSHServerConnection | None = None
    connected: bool = False
    lost: asyncio.Event = field(default_factory=asyncio.Event)
    # Training: the relay while access is open (fixed for this connection), and whether this
    # connection authenticated as a training user.
    training_relay: str | None = None
    is_training: bool = False
    on_training: Callable[[], None] = lambda: None

    def kill_all(self) -> None:
        for pid in list(self.pids):
            kill_group(pid)


def _classify(state: ConnState, key_data: bytes, signed: bool) -> str:
    try:
        cert: Any = decode_ssh_certificate(key_data)
    except Exception:
        log.debug("ssh_key_not_a_certificate", exc_info=True)
        return "plain_key_refused"
    now = time.time()
    if not any(cert.signing_key == ca for ca in state.ca_keys):
        return "untrusted_ca"
    if now < cert._valid_after:
        return "cert_not_yet_valid"
    if now >= cert._valid_before:
        return "cert_expired"
    if state.config.principal not in cert.principals:
        return "wrong_principal"
    return "bad_signature" if signed else "cert_invalid"


def _cert_meta(key_data: bytes) -> dict[str, Any] | None:
    try:
        cert: Any = decode_ssh_certificate(key_data)
    except Exception:
        log.debug("ssh_key_not_a_certificate", exc_info=True)
        return None
    return {
        "cert_key_id": cert._key_id,
        "cert_serial": cert._serial,
        "principals": list(cert.principals),
        "valid_after": cert._valid_after,
        "valid_before": cert._valid_before,
    }


class OpsServer(asyncssh.SSHServer):
    """Per-connection server hooks. Only certificate auth is ever offered."""

    def __init__(self, state: ConnState) -> None:
        self.state = state
        self._conn: asyncssh.SSHServerConnection | None = None

    def connection_made(self, conn: asyncssh.SSHServerConnection) -> None:
        self._conn = conn
        self.state.conn = conn
        self.state.connected = True
        orig = conn.validate_public_key
        state = self.state

        async def validate_public_key(
            username: str, key_data: bytes, msg: bytes, signature: bytes
        ) -> bool:
            ok = await orig(username, key_data, msg, signature)
            if ok:
                if msg:  # signature verified: this is the real, final decision
                    meta = _cert_meta(key_data)
                    if meta:
                        state.recorder.meta.update(meta)
                        # A training certificate always goes to the training container, even
                        # if it also names the engineers' principal.
                        if state.training_relay and TRAINING_PRINCIPAL in meta["principals"]:
                            state.is_training = True
                            state.on_training()
                return True
            reason = _classify(state, key_data, bool(msg))
            # clients retry with the bare key after a cert is refused; keep the specific reason
            if state.fail_reason is None or reason != "plain_key_refused":
                state.fail_reason = reason
            meta = _cert_meta(key_data)
            if meta:
                state.recorder.meta.update(meta)
            state.failures += 1
            log.info(
                "auth refused session=%s reason=%s attempt=%d",
                state.session_id,
                reason,
                state.failures,
            )
            if state.failures >= state.config.max_auth_attempts:
                asyncio.get_running_loop().call_soon(conn.abort)
            return False

        conn.validate_public_key = validate_public_key  # type: ignore[method-assign]

    def connection_lost(self, exc: Exception | None) -> None:
        self.state.kill_all()
        self.state.lost.set()
        if not self.state.authenticated:
            reason = self.state.fail_reason or "no_valid_credentials"
            self.state.recorder.marker(f"auth_failed: {reason}")
            log.info("auth_failed session=%s reason=%s", self.state.session_id, reason)

    def begin_auth(self, username: str) -> bool:
        return True  # auth required for every user name; principals come from the cert

    def auth_completed(self) -> None:
        self.state.authenticated = True
        meta = self.state.recorder.meta
        log.info(
            "auth ok session=%s key_id=%s serial=%s",
            self.state.session_id,
            meta.get("cert_key_id"),
            meta.get("cert_serial"),
        )

    # Everything below is refused: no password / kbdint / host-based / plain keys.
    def password_auth_supported(self) -> bool:
        return False

    def kbdint_auth_supported(self) -> bool:
        return False

    def host_based_auth_supported(self) -> bool:
        return False

    def public_key_auth_supported(self) -> bool:
        return True

    def validate_public_key(self, username: str, key: asyncssh.SSHKey) -> bool:
        return False  # plain keys never accepted

    def validate_ca_key(self, username: str, key: asyncssh.SSHKey) -> bool:
        return False  # CAs come only from authorized_client_keys

    def connection_requested(
        self, dest_host: str, dest_port: int, orig_host: str, orig_port: int
    ) -> Any:
        return False

    def server_requested(self, listen_host: str, listen_port: int) -> Any:
        return False

    def unix_connection_requested(self, dest_path: str) -> Any:
        return False

    def unix_server_requested(self, listen_path: str) -> Any:
        return False


def server_options(
    config: SshConfig, host_key: asyncssh.SSHKey, state: ConnState
) -> dict[str, Any]:
    async def process_factory(process: asyncssh.SSHServerProcess[bytes]) -> None:
        if state.is_training:
            await run_training_process(process, state)
        else:
            await run_ops_process(process, state)

    keys = authorized_keys_text(config, training=bool(state.training_relay))
    return {
        "server_factory": lambda: OpsServer(state),
        "server_host_keys": [host_key],
        "authorized_client_keys": asyncssh.import_authorized_keys(keys),
        "password_auth": False,
        "kbdint_auth": False,
        "host_based_auth": False,
        "public_key_auth": True,
        "login_timeout": config.login_timeout_s,
        "agent_forwarding": False,
        "x11_forwarding": False,
        "allow_scp": False,
        "sftp_factory": None,
        "allow_pty": True,
        "process_factory": process_factory,
        "encoding": None,
        "compression_algs": None,
        "tcp_keepalive": False,  # AF_UNIX socketpair: SO_KEEPALIVE is invalid
        "keepalive_interval": 0,
    }


def _set_winsize(fd: int, rows: int, cols: int) -> None:
    with contextlib.suppress(OSError):
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


def _become_ctty() -> None:  # runs in the child between fork and exec
    os.setsid()
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)


async def run_ops_process(process: asyncssh.SSHServerProcess[bytes], state: ConnState) -> None:
    config = state.config
    cmd = process.command
    argv = [*config.shell_command[:1], "-c", cmd] if cmd else list(config.shell_command)
    term = process.get_terminal_type()
    env = scrubbed_env(config, term)
    cwd = config.home if os.access(config.home, os.X_OK) else "/"
    log.info("process start session=%s pty=%s exec=%s", state.session_id, bool(term), bool(cmd))
    try:
        if term:
            status = await _run_pty(process, state, argv, env, cwd)
        else:
            status = await _run_pipes(process, state, argv, env, cwd)
    except OSError as exc:
        log.warning("process spawn failed session=%s error=%s", state.session_id, exc.errno)
        msg = f"trishool: cannot start shell ({type(exc).__name__})\r\n".encode()
        state.recorder.output(msg)
        (process.stdout if term else process.stderr).write(msg)
        status = 127
    process.exit(status)


async def run_training_process(process: asyncssh.SSHServerProcess[bytes], state: ConnState) -> None:
    """Bridge this session to a shell in the training container. Recorded like an ops session;
    if the relay cannot be reached the session ends: there is never a local fallback."""
    rec = state.recorder
    term = process.get_terminal_type()
    width, height, _, _ = process.get_terminal_size()
    if term:
        rec.set_size(width, height)
    log.info("training process start session=%s pty=%s", state.session_id, bool(term))
    assert state.training_relay is not None  # noqa: S101  (is_training implies it)
    try:
        session = await relay_client.open_session(
            state.training_relay, term, height or 24, width or 80, process.command
        )
    except relay_client.RelayError as exc:
        log.warning("training relay failed session=%s code=%s", state.session_id, exc.code)
        msg = b"trishool: training environment unavailable\r\n"
        rec.output(msg)
        (process.stdout if term else process.stderr).write(msg)
        process.exit(255)
        return

    async def feed_in() -> None:
        try:
            while True:
                try:
                    data = await process.stdin.read(65536)
                except asyncssh.TerminalSizeChanged as size:
                    rec.resize(size.width, size.height)
                    await session.resize(size.height, size.width)
                    continue
                except asyncssh.BreakReceived:
                    continue
                if not data:
                    await session.end_stdin()
                    return
                state.on_activity()
                rec.input(data)
                await session.send_stdin(data)
        except (asyncssh.Error, ConnectionError, OSError):
            session.close()

    async def emit(sink: Any, data: bytes) -> None:
        state.on_activity()
        rec.output(data)
        sink.write(data)
        await sink.drain()

    async def to_stdout(data: bytes) -> None:
        await emit(process.stdout, data)

    async def to_stderr(data: bytes) -> None:
        await emit(process.stderr, data)

    in_task = asyncio.create_task(feed_in())
    try:
        status = await session.pump(to_stdout, to_stderr)
    except relay_client.RelayError as exc:
        log.warning("training relay broke session=%s code=%s", state.session_id, exc.code)
        status = 255
    finally:
        in_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await in_task
        session.close()
    process.exit(status)


def _status(rc: int | None) -> int:
    if rc is None:
        return 1
    return rc if rc >= 0 else 128 + (-rc)


async def _run_pipes(
    process: asyncssh.SSHServerProcess[bytes],
    state: ConnState,
    argv: list[str],
    env: dict[str, str],
    cwd: str,
) -> int:
    rec = state.recorder
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
        cwd=cwd,
        start_new_session=True,
    )
    state.pids.add(proc.pid)

    async def feed_in() -> None:
        assert proc.stdin is not None  # noqa: S101
        try:
            while True:
                data = await process.stdin.read(65536)
                if not data:
                    break
                state.on_activity()
                rec.input(data)
                proc.stdin.write(data)
                await proc.stdin.drain()
        except (asyncssh.Error, ConnectionError, OSError):
            pass
        finally:
            with contextlib.suppress(Exception):
                proc.stdin.close()

    async def pump_out(reader: asyncio.StreamReader, sink: Any) -> None:
        while True:
            data = await reader.read(65536)
            if not data:
                return
            state.on_activity()
            rec.output(data)
            sink.write(data)
            await sink.drain()

    assert proc.stdout is not None and proc.stderr is not None  # noqa: S101
    tasks = [
        asyncio.create_task(feed_in()),
        asyncio.create_task(pump_out(proc.stdout, process.stdout)),
        asyncio.create_task(pump_out(proc.stderr, process.stderr)),
    ]
    try:
        await asyncio.gather(*tasks[1:])
        rc = await proc.wait()
    finally:
        kill_group(proc.pid)
        state.pids.discard(proc.pid)
        for t in tasks:
            t.cancel()
        for t in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        with contextlib.suppress(Exception):
            await proc.wait()
    return _status(rc)


async def _run_pty(
    process: asyncssh.SSHServerProcess[bytes],
    state: ConnState,
    argv: list[str],
    env: dict[str, str],
    cwd: str,
) -> int:
    rec = state.recorder
    loop = asyncio.get_running_loop()
    width, height, _, _ = process.get_terminal_size()
    rec.set_size(width, height)
    master, slave = pty.openpty()
    _set_winsize(master, height or 24, width or 80)
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            cwd=cwd,
            preexec_fn=_become_ctty,
        )
    except OSError:
        os.close(master)
        raise
    finally:
        os.close(slave)
    state.pids.add(proc.pid)
    os.set_blocking(master, False)

    async def feed_in() -> None:
        try:
            while True:
                try:
                    data = await process.stdin.read(65536)
                except asyncssh.TerminalSizeChanged as size:
                    _set_winsize(master, size.height, size.width)
                    rec.resize(size.width, size.height)
                    continue
                except asyncssh.BreakReceived:
                    continue
                if not data:
                    break
                state.on_activity()
                rec.input(data)
                view = memoryview(data)
                while view:
                    try:
                        n = os.write(master, view)
                        view = view[n:]
                    except BlockingIOError:
                        await asyncio.sleep(0.01)
        except (asyncssh.Error, ConnectionError, OSError):
            pass
        kill_group(proc.pid)  # client went away

    async def wait_readable() -> None:
        fut: asyncio.Future[None] = loop.create_future()

        def wake() -> None:
            if not fut.done():
                fut.set_result(None)

        loop.add_reader(master, wake)
        try:
            await fut
        finally:
            loop.remove_reader(master)

    async def emit(data: bytes) -> None:
        state.on_activity()
        rec.output(data)
        process.stdout.write(data)
        await process.stdout.drain()

    async def pump_out() -> None:
        while True:
            await wait_readable()
            try:
                data = os.read(master, 65536)
            except BlockingIOError:
                continue
            except OSError:  # EIO on Linux once the slave side is closed
                return
            if not data:
                return
            await emit(data)

    async def drain_rest() -> None:
        while True:
            try:
                data = os.read(master, 65536)
            except (BlockingIOError, OSError):
                return
            if not data:
                return
            await emit(data)

    in_task = asyncio.create_task(feed_in())
    out_task = asyncio.create_task(pump_out())
    try:
        rc = await proc.wait()
        # Child gone; flush what it wrote, but don't wait on stray grandchildren holding the pty.
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(out_task), timeout=0.3)
        out_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await out_task
        await drain_rest()
    finally:
        kill_group(proc.pid)
        state.pids.discard(proc.pid)
        in_task.cancel()
        out_task.cancel()
        for t in (in_task, out_task):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        with contextlib.suppress(Exception):
            await proc.wait()
        with contextlib.suppress(OSError):
            os.close(master)
    return _status(rc)
