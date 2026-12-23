"""Deploy a box on the platform's dstack KMS: render, check, then boot.

The KMS gives keys only to an app-compose hash on its allow-list. A box's app-compose is a
listed release with its own `name` and `salt`, so its hash is new. Before anything boots this
command renders that app-compose, hashes the exact bytes (what dstack measures), and sends them
to the platform with the Miner Key. The platform lists the hash only when the content matches a
listed release (only name and salt differ); otherwise it refuses and nothing boots.

    python -m trishool_miner.bootstrap.own_deploy check  --release R --name N --out F ...
    python -m trishool_miner.bootstrap.own_deploy deploy --release R --name N --out F ... -- CMD

`check` stops after the platform's answer; `deploy` then waits for the KMS to take the hash and
runs CMD (the deploy tool, given the written app-compose). The Miner Key is read from a file and
never printed.
"""

from __future__ import annotations

import argparse
import json
import secrets
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx

from trishool_miner.bootstrap.release import canonical_json, compose_hash

ROUTE = "/v1/miner/kms/composes"
TIMEOUT_S = 30
# The platform copies its list into the KMS every 30 s: one full round and a margin.
KMS_SYNC_WAIT_S = 45
BOX_NAME_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-"


class DeployError(RuntimeError):
    """Stops the deploy before anything boots; the message says what to do."""


def render(release_app_compose: bytes, name: str, salt: str) -> bytes:
    """The box's app-compose: the release's, with only `name` and `salt` set."""
    try:
        app = json.loads(release_app_compose)
    except ValueError as error:
        raise DeployError("the release app-compose is not JSON") from error
    if not isinstance(app, dict) or "docker_compose_file" not in app:
        raise DeployError("the release file is not a dstack app-compose")
    return canonical_json({**app, "name": name, "salt": salt})


def check_box_name(name: str) -> str:
    if not (0 < len(name) <= 63 and name[0] != "-" and set(name) <= set(BOX_NAME_CHARS)):
        raise DeployError("the box name must be 1-63 lower-case letters, digits or '-'")
    return name


def ask_platform(
    platform_url: str,
    miner_key: str,
    app_compose: bytes,
    box_name: str,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """The platform's answer for these exact bytes. Anything but a listing of this very hash
    is a DeployError (fail closed)."""
    wanted = compose_hash(app_compose)
    try:
        with httpx.Client(base_url=platform_url, timeout=TIMEOUT_S, transport=transport) as client:
            response = client.post(
                ROUTE,
                json={"app_compose": app_compose.decode(), "box_name": box_name},
                headers={"Authorization": f"Bearer {miner_key}"},
            )
    except httpx.HTTPError as error:
        raise DeployError(f"the platform could not be reached: {error}") from error
    if response.status_code != 200:
        raise DeployError(_refusal(response))
    answer = response.json()
    if answer.get("compose_hash") != wanted:
        raise DeployError(
            f"the platform listed {answer.get('compose_hash')}, not this app-compose ({wanted})"
        )
    return answer


def _refusal(response: httpx.Response) -> str:
    try:
        error = response.json()["error"]
    except (ValueError, KeyError, TypeError):
        return f"the platform refused ({response.status_code})"
    field = f" (field: {error['param']})" if error.get("param") else ""
    return f"the platform refused: {error.get('code')}{field}: {error.get('message')}"


def _say(answer: dict[str, Any], out: Path) -> None:
    how = "a listed release" if answer["listed_as"] == "release" else "content"
    print(f"app-compose: {out}")
    print(f"compose hash: {answer['compose_hash']}")
    print(f"listed by {how} (release {answer['reference_hash']})")
    if answer.get("join_by"):
        print(f"the box must join by {answer['join_by']} or the listing ends")


def _boot(command: Sequence[str]) -> int:
    # The operator's own boot command, typed by them on their machine: no shell, as given.
    return subprocess.run(command, check=False).returncode  # noqa: S603


def run(
    args: argparse.Namespace,
    *,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
    boot: Callable[[Sequence[str]], int] | None = None,
) -> int:
    command = list(getattr(args, "command", []))
    if command[:1] == ["--"]:
        command = command[1:]
    if args.cmd == "deploy" and not command:
        raise DeployError("give the boot command after `--`")
    box_name = check_box_name(args.name)
    app_compose = render(args.release.read_bytes(), box_name, args.salt or secrets.token_hex(16))
    args.out.write_bytes(app_compose)
    miner_key = args.miner_key_file.read_text().strip()
    answer = ask_platform(args.platform, miner_key, app_compose, box_name, transport)
    _say(answer, args.out)
    if args.cmd == "check":
        return 0
    if answer["listed_as"] == "content":
        print(f"waiting {args.wait}s for the KMS to take the hash")
        sleep(args.wait)
    return (boot or _boot)(command)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="own_deploy", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, text in (
        ("check", "render and ask the platform; boot nothing"),
        ("deploy", "render, ask the platform, then run the boot command"),
    ):
        command = sub.add_parser(name, help=text)
        command.add_argument("--release", type=Path, required=True, help="release app-compose")
        command.add_argument("--name", required=True, help="this box's name (the VM's)")
        command.add_argument("--salt", default="", help="default: 32 random hex characters")
        command.add_argument("--out", type=Path, required=True, help="where to write it")
        command.add_argument("--platform", required=True, help="platform API base URL")
        command.add_argument("--miner-key-file", type=Path, required=True)
        if name == "deploy":
            command.add_argument("--wait", type=int, default=KMS_SYNC_WAIT_S)
            command.add_argument("command", nargs=argparse.REMAINDER)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return run(args)
    except DeployError as error:
        print(f"not deployed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
