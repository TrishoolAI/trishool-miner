"""Operator tool for launcher orders.
- `keygen --out FILE`: a new order key (file mode 0600); prints its public key for the compose.
- `sign --key FILE --kind K --seq N --to ID [--release-id R --image REF] [--ttl-s S]`: a signed
  order on stdout (`--ttl-s` 1 to 900, the launcher's limit). Run on the admin's machine; the
  private key never goes to the box.
- `sign-list --key FILE --list FILE`: an admin list or engine list (JSON, without its signature)
  signed with the root key, on stdout. The launcher takes it only inside an order the platform
  signed.
- `send` (stdin: a signed order) and `state`: run inside the agent container, the launcher's
  only peer (`docker exec <agent> python -m trishool_miner.launcher.tool send < order.json`)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.launcher.lists import (
    ENGINE_LIST,
    check_admin_list_shape,
    check_engine_list_shape,
)
from trishool_miner.launcher.orders import MAX_TTL_MS, OrderError, make_order
from trishool_miner.protocol import signing
from trishool_miner.protocol.messages import canonical_json

LAUNCHER_URL = "http://launcher:8080"


def _keygen(out: Path) -> None:
    key = signing.new_private_key()
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(signing.to_text(signing.private_key_bytes(key)) + "\n")
    sys.stdout.write(signing.public_key_text(key) + "\n")


def _read_key(path: str) -> Ed25519PrivateKey:
    return signing.private_key_from_bytes(signing.from_text(Path(path).read_text().strip()))


def _sign_list(args: argparse.Namespace) -> None:
    """Refuses a list no launcher would take, before the root key touches it."""
    key = _read_key(args.key)
    unsigned = json.loads(Path(args.list).read_text())
    if not isinstance(unsigned, dict):
        raise OrderError("bad_order")
    if unsigned.get("kind") == ENGINE_LIST:
        check_engine_list_shape(unsigned)
        signed = signing.sign(key, unsigned)
    else:
        check_admin_list_shape(unsigned)
        signed = unsigned | {
            "signed_by": {"root": signing.sign_bytes(key, canonical_json(unsigned))}
        }
    sys.stdout.write(json.dumps(signed) + "\n")


def _sign(args: argparse.Namespace) -> None:
    key = _read_key(args.key)
    body = {
        "kind": args.kind,
        "seq": args.seq,
        "to": args.to,
        "expires_at": int(time.time() * 1000) + args.ttl_s * 1000,
    }
    if args.release_id:
        body |= {"release_id": args.release_id, "image": args.image}
    if args.ready_timeout_s:
        body["ready_timeout_s"] = args.ready_timeout_s
    sys.stdout.write(json.dumps(make_order(key, body)) + "\n")


def _call(method: str, path: str, body: bytes | None = None) -> None:
    url = os.environ.get("TRISHOOL_LAUNCHER_URL", LAUNCHER_URL) + path
    response = httpx.request(method, url, content=body, timeout=20.0)
    sys.stdout.write(f"{response.status_code} {response.text}\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="launcher-tool")
    sub = parser.add_subparsers(dest="command", required=True)
    keygen = sub.add_parser("keygen")
    keygen.add_argument("--out", required=True)
    sign = sub.add_parser("sign")
    sign.add_argument("--key", required=True)
    sign.add_argument("--kind", required=True)
    sign.add_argument("--seq", type=int, required=True)
    sign.add_argument("--to", required=True)
    sign.add_argument("--release-id")
    sign.add_argument("--image")
    sign.add_argument("--ready-timeout-s", type=int)
    sign.add_argument("--ttl-s", type=int, default=600)
    sign_list = sub.add_parser("sign-list")
    sign_list.add_argument("--key", required=True)
    sign_list.add_argument("--list", required=True)
    sub.add_parser("send")
    sub.add_parser("state")
    args = parser.parse_args(argv)
    max_ttl_s = MAX_TTL_MS // 1000
    if args.command == "sign" and not 1 <= args.ttl_s <= max_ttl_s:
        # The launcher refuses an order that expires further ahead (`expired`), so say it here.
        parser.error(f"--ttl-s must be 1 to {max_ttl_s} seconds (the launcher's limit)")
    if args.command == "keygen":
        _keygen(Path(args.out))
    elif args.command == "sign":
        _sign(args)
    elif args.command == "sign-list":
        _sign_list(args)
    elif args.command == "send":
        _call("POST", "/order", sys.stdin.buffer.read())
    else:
        _call("GET", "/state")


if __name__ == "__main__":
    main()
