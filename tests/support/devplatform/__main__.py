"""python -m devplatform {serve,keygen,ca-keygen,issue-cert,ssh,declare,...}"""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
from pathlib import Path
from typing import Any

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.protocol.signing import public_key_text

from . import logs, sshtools
from .config import ConfigError, DevConfig, MinerEntry, load_config, write_key_file
from .core import Platform

DEFAULT_ADMIN = "http://127.0.0.1:8444"


def _miner(spec: str) -> MinerEntry:
    key, miner_key_id, hotkey = spec.split(":", 2)
    return MinerEntry(key, miner_key_id, hotkey)


async def _serve(cfg: DevConfig) -> int:
    plat = Platform(cfg)
    logs.configure(plat.state_dir / "devplatform.log")
    await plat.start()
    print(f"control pubkey (TRISHOOL_CONTROL_PUBKEY): {plat.control_pubkey}", flush=True)
    print(f"box line:  {plat.ws_url}", flush=True)
    print(f"admin:     {plat.admin_url}", flush=True)
    rid = plat.release.release_id if plat.release else None
    print(f"weights:   http://127.0.0.1:{plat.weights_port}/{rid or ''}", flush=True)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    await stop.wait()
    await plat.stop()
    return 0


def _cmd_serve(a: argparse.Namespace) -> int:
    over: dict[str, Any] = {
        "listen": a.listen,
        "admin_listen": a.admin_listen,
        "weights_listen": a.weights_listen,
        "weights_public_url": a.weights_public_url,
        "tls_cert": a.tls_cert,
        "tls_key": a.tls_key,
        "control_key": a.control_key,
        "state_dir": a.state_dir,
        "model_dir": a.model_dir,
        "data_key_file": a.data_key_file,
        "recheck_min_s": a.recheck_min,
        "recheck_max_s": a.recheck_max,
        "offline_after_s": a.offline_after,
        "auto_declare_model": True if a.auto_declare else None,
        "dstack_verifier_url": a.dstack_verifier,
    }
    cfg = load_config(a.config, over)
    if a.miner:
        cfg.miners = [_miner(m) for m in a.miner]
    if not cfg.miners:
        print("no miner keys configured (use [[miner]] in the config or --miner)", file=sys.stderr)
        return 2
    try:
        return asyncio.run(_serve(cfg))
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2


def _cmd_keygen(a: argparse.Namespace) -> int:
    key = Ed25519PrivateKey.generate()
    write_key_file(a.out, key)
    print(public_key_text(key))
    return 0


def _cmd_ca_keygen(a: argparse.Namespace) -> int:
    print(sshtools.generate_keypair(a.out, a.comment))
    return 0


def _cmd_issue_cert(a: argparse.Namespace) -> int:
    out = sshtools.issue_cert_files(
        a.ca, a.user_key, a.principal, a.valid, a.start, a.out, a.key_id
    )
    print(out)
    return 0


def _post(a: argparse.Namespace, path: str, body: dict[str, Any]) -> int:
    r = httpx.post(a.admin.rstrip("/") + path, json=body, timeout=30)
    print(json.dumps(r.json(), indent=2))
    return 0 if r.status_code == 200 else 1


def _cmd_ssh(a: argparse.Namespace) -> int:
    async def go() -> int:
        sid = a.server_id or _only_server(a.admin)
        sess = await sshtools.connect(a.admin, sid, a.user_key, a.cert, a.user)
        try:
            if a.cmd:
                out, code = await sshtools.run_command(sess, a.cmd)
                sys.stdout.write(out)
                return code
            return await sshtools.interactive(sess)
        finally:
            await sess.close()

    return asyncio.run(go())


def _only_server(admin: str) -> str:
    servers = httpx.get(admin.rstrip("/") + "/admin/status", timeout=10).json()["servers"]
    live = [s["server_id"] for s in servers if s["connection"] == "connected"]
    if len(live) != 1:
        raise SystemExit("pass <server_id> (zero or several connected boxes)")
    return str(live[0])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="devplatform")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the dev platform")
    s.add_argument("--config", type=Path)
    s.add_argument("--listen", help="box connector host:port (default 127.0.0.1:8443)")
    s.add_argument("--admin-listen")
    s.add_argument("--weights-listen")
    s.add_argument("--weights-public-url", help="URL the box uses for ciphertext")
    s.add_argument("--tls-cert")
    s.add_argument("--tls-key")
    s.add_argument("--control-key")
    s.add_argument("--state-dir")
    s.add_argument("--model-dir", help="output dir of trishool_miner.agent.weights.cli encrypt")
    s.add_argument("--data-key-file")
    s.add_argument("--miner", action="append", help="MINER_KEY:MINER_KEY_ID:HOTKEY (repeatable)")
    s.add_argument("--auto-declare", action="store_true")
    s.add_argument("--recheck-min", type=float)
    s.add_argument("--recheck-max", type=float)
    s.add_argument("--offline-after", type=float)
    s.add_argument("--dstack-verifier")
    s.set_defaults(fn=_cmd_serve)

    k = sub.add_parser("keygen", help="platform control key; prints TRISHOOL_CONTROL_PUBKEY")
    k.add_argument("--out", type=Path, required=True)
    k.set_defaults(fn=_cmd_keygen)

    for name in ("ca-keygen", "user-keygen"):
        c = sub.add_parser(name, help="OpenSSH ed25519 keypair (CA or engineer); prints pubkey")
        c.add_argument("--out", type=Path, required=True)
        c.add_argument("--comment", default="")
        c.set_defaults(fn=_cmd_ca_keygen)

    ic = sub.add_parser("issue-cert", help="sign an engineer certificate with the CA key")
    ic.add_argument("--ca", type=Path, required=True)
    ic.add_argument("--user-key", type=Path, required=True)
    ic.add_argument("--principal", default="trishool-ops")
    ic.add_argument("--valid", default="2h", help="validity from now (e.g. 2h; negative = expired)")
    ic.add_argument("--start", default="-1m", help="valid-after relative to now")
    ic.add_argument("--key-id", default="dev-engineer")
    ic.add_argument("--out", type=Path)
    ic.set_defaults(fn=_cmd_issue_cert)

    sh = sub.add_parser("ssh", help="engineer shell on a box through the platform bastion")
    sh.add_argument("server_id", nargs="?")
    sh.add_argument("--admin", default=DEFAULT_ADMIN)
    sh.add_argument("--user-key", type=Path, required=True)
    sh.add_argument("--cert", type=Path)
    sh.add_argument("--user", default="trishool-ops")
    sh.add_argument("--cmd")
    sh.set_defaults(fn=_cmd_ssh)

    for name, path in (
        ("declare", "/admin/declare"),
        ("drain", "/admin/drain"),
        ("restart-engine", "/admin/restart_engine"),
        ("recheck", "/admin/recheck"),
    ):
        d = sub.add_parser(name, help=f"POST {path}")
        d.add_argument("server_id", nargs="?")
        d.add_argument("--admin", default=DEFAULT_ADMIN)
        d.set_defaults(fn=lambda a, p=path: _post(a, p, {"server_id": a.server_id}))

    st = sub.add_parser("status", help="show servers / states")
    st.add_argument("--admin", default=DEFAULT_ADMIN)
    st.set_defaults(
        fn=lambda a: print(json.dumps(httpx.get(a.admin + "/admin/status").json(), indent=2)) or 0
    )

    args = ap.parse_args(argv)
    try:
        return int(args.fn(args))
    except (httpx.ConnectError, ConnectionError, OSError) as exc:
        print(
            f"cannot reach the platform admin port ({type(exc).__name__}); is `serve` running?",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
