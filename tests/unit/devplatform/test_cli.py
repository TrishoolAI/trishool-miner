from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import asyncssh
import httpx
import pytest

from devplatform import sshtools
from trishool_miner.protocol.signing import from_text as b64url_decode

ROOT = Path(__file__).resolve().parents[3]
ENV = {
    **os.environ,
    "PYTHONPATH": str(ROOT / "tests" / "support"),
}


def cast_any(x: Any) -> Any:
    return x


def run(*args: str) -> str:
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "devplatform", *args],
        capture_output=True,
        text=True,
        env=ENV,
        check=True,
        timeout=60,
    )
    return out.stdout.strip()


def test_keygen_ca_and_cert(tmp_path: Path) -> None:
    pub = run("keygen", "--out", str(tmp_path / "control.key"))
    assert len(b64url_decode(pub)) == 32
    assert (tmp_path / "control.key").stat().st_mode & 0o777 == 0o600

    ca_pub = run("ca-keygen", "--out", str(tmp_path / "ca"))
    assert ca_pub.startswith("ssh-ed25519 ")
    run("ca-keygen", "--out", str(tmp_path / "user"))
    cert_path = run(
        "issue-cert",
        "--ca",
        str(tmp_path / "ca"),
        "--user-key",
        str(tmp_path / "user"),
        "--principal",
        "trishool-ops",
        "--valid",
        "2h",
    )
    cert: Any = asyncssh.read_certificate(cert_path)
    assert cert.principals == ["trishool-ops"]
    cert.validate(1, "trishool-ops")  # valid now
    expired = run(
        "issue-cert",
        "--ca",
        str(tmp_path / "ca"),
        "--user-key",
        str(tmp_path / "user"),
        "--valid=-1h",
        "--start=-3h",
        "--out",
        str(tmp_path / "expired-cert.pub"),
    )
    with pytest.raises(ValueError):
        expired_cert: Any = asyncssh.read_certificate(expired)
        expired_cert.validate(1, "trishool-ops")
    assert sshtools.parse_duration("-1h") == -3600 and sshtools.parse_duration("90s") == 90


def test_serve_status_and_clean_exit(tmp_path: Path) -> None:
    run("keygen", "--out", str(tmp_path / "control.key"))
    (tmp_path / "devplatform.toml").write_text(
        'listen = "127.0.0.1:0"\nadmin_listen = "127.0.0.1:0"\nweights_listen = "127.0.0.1:0"\n'
        'control_key = "control.key"\nstate_dir = "state"\n'
        '[[miner]]\nkey = "trmk_x"\nminer_key_id = "mk-1"\nhotkey = "5Hot"\n'
    )
    proc = subprocess.Popen(  # noqa: S603
        [
            sys.executable,
            "-m",
            "devplatform",
            "serve",
            "--config",
            str(tmp_path / "devplatform.toml"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=ENV,
    )
    try:
        assert proc.stdout is not None
        lines = [proc.stdout.readline() for _ in range(4)]
        admin = next(ln for ln in lines if ln.startswith("admin:")).split()[1]
        status = httpx.get(admin + "/admin/status", timeout=10).json()
        assert status["servers"] == [] and status["release_id"] is None
        assert json.loads(httpx.get(admin + "/admin/timeline").text) == []
    finally:
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(15) == 0
