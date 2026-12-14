"""The training container's OpenSSH on a real Docker, reached the way a person reaches it (training
design §6.2, P6/P8/P9 at the box): `ssh -J door` from a real OpenSSH client, through a stand-in
door, the agent's pass-through and the compose's own training service (hardened, as the training
user). The training image is built on a small Debian base instead of the engine's (no GPU)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tests.integration.test_hardened_restart import ROOT, docker, rel
from tests.integration.training.door import HUB_BUFFER_CAP, Door
from trishool_miner.agent.ssh.training_files import TrainingFiles
from trishool_miner.agent.ssh.training_logins import SshdLogins, close_cut_sessions
from trishool_miner.bootstrap import hardening
from trishool_miner.protocol.training import ssh_fingerprint

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("docker") is None, reason="needs docker"),
    pytest.mark.skipif(shutil.which("ssh") is None, reason="needs an OpenSSH client"),
]

BOX = "trishool-test"
_PINNED = re.search(r"ARG PYTHON_BASE=(\S+)", (ROOT / "image" / "agent.Dockerfile").read_text())
# The agent's pinned Debian base; another local one when the registry cannot be reached.
BASE = os.environ.get("TRISHOOL_TRAINING_TEST_BASE") or (_PINNED.group(1) if _PINNED else "")


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, timeout=60, check=True)  # noqa: S603


@pytest.fixture(scope="module")
def image() -> Iterator[str]:
    tag = f"trishool-training-test:{uuid.uuid4().hex[:8]}"
    built = docker(
        "build", "-q", "-f", str(ROOT / "image" / "training.Dockerfile"),
        "--build-arg", f"ENGINE_IMAGE={BASE}",
        "-t", tag, str(ROOT),
    )  # fmt: skip
    assert built.returncode == 0, built.stderr
    yield tag
    docker("rmi", "-f", tag)


@dataclass
class Laptop:
    """Keys and an ssh config, as the Connect panel gives a person."""

    folder: Path
    door_port: int

    def key(self, name: str) -> Path:
        return self.folder / name

    def public(self, name: str) -> str:
        return " ".join(self.key(f"{name}.pub").read_text().split()[:2])

    def fingerprint(self, name: str) -> str:
        return ssh_fingerprint(base64.b64decode(self.public(name).split()[1]))

    def command(self, name: str, *remote: str, user: str = "trishool-train") -> list[str]:
        return ["ssh", *self.options(name), f"{user}@{BOX}", *remote]

    def options(self, name: str) -> list[str]:
        # The jump is `ssh -J door` written out: the test door's own host key is new each run,
        # while the box's is checked strictly, by its certificate.
        jump = (
            f"ssh -F none -i {self.key(name)} -o StrictHostKeyChecking=no "
            f"-o UserKnownHostsFile=/dev/null -p {self.door_port} -W %h:%p door@127.0.0.1"
        )
        return [
            "-F", "none", "-i", str(self.key(name)), "-o", "IdentitiesOnly=yes",
            "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", f"UserKnownHostsFile={self.folder / 'known_hosts'}",
            "-o", "ConnectTimeout=10", "-o", f"ProxyCommand={jump}",
        ]  # fmt: skip


@pytest.fixture
async def box(
    image: str, tmp_path: Path
) -> AsyncIterator[tuple[Laptop, Door, Path, TrainingFiles]]:
    """The box: the hardened training service with the agent's files and pass-through; the
    laptop: two people's keys (ada listed, bo not) and the host CA's one known_hosts line."""
    laptop_dir, access, logs, project_dir = (tmp_path / n for n in ("laptop", "acc", "log", "c"))
    for folder in (laptop_dir, access, logs, project_dir):
        folder.mkdir()
    logs.chmod(0o777)  # the training user writes sshd's log here
    for name in ("ca", "ada", "bo"):
        run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", str(laptop_dir / name))
    ca_public = (laptop_dir / "ca.pub").read_text().split()[:2]
    (laptop_dir / "known_hosts").write_text(f"@cert-authority trishool-* {' '.join(ca_public)}\n")

    files = TrainingFiles(access)
    (tmp_path / "host.pub").write_text(files.new_host_key() + "\n")
    run(
        "ssh-keygen", "-q", "-s", str(laptop_dir / "ca"), "-I", "test", "-h", "-n", BOX,
        "-V", "-5m:+1h", str(tmp_path / "host.pub"),
    )  # fmt: skip
    files.write_cert((tmp_path / "host-cert.pub").read_text().split("\n")[0])

    project = f"trishool-training-{uuid.uuid4().hex[:8]}"
    service = rel.operator_compose_dict(gpu=False)["services"][rel.TRAINING]
    service.update(
        image=image,
        volumes=[f"{access}:{rel.ACCESS_DIR}:ro", f"{logs}:{rel.SSHD_LOG_DIR}", "scratch:/scratch"],
        ports=["127.0.0.1::2222"],  # the agent runs on this machine, not on training_net
    )
    del service["networks"]
    compose = {"name": project, "services": {rel.TRAINING: service}, "volumes": {"scratch": {}}}
    (project_dir / "docker-compose.yml").write_text(json.dumps(compose))
    (project_dir / hardening.SECCOMP_FILE_NAME).write_text(rel.strict_seccomp_text())
    up = docker("compose", "--project-directory", str(project_dir), "up", "-d")
    assert up.returncode == 0, up.stderr
    port = docker("compose", "--project-directory", str(project_dir), "port", rel.TRAINING, "2222")
    door = Door(BOX, port.stdout.strip())
    laptop = Laptop(laptop_dir, await door.start())
    pubs = {laptop.fingerprint("ada"): {"key": laptop.public("ada"), "person": "ada"}}
    files.write_keys(pubs)
    try:
        await wait_for_log(logs / "sshd.log", "Server listening")
        yield laptop, door, logs / "sshd.log", files
    finally:
        await door.stop()
        docker("compose", "--project-directory", str(project_dir), "down", "-v", "-t", "1")


def _log_shows(log: Path, text: str) -> bool:
    return log.exists() and text in log.read_text()


async def wait_for_log(log: Path, text: str) -> None:
    end = time.monotonic() + 30
    while time.monotonic() < end:
        if _log_shows(log, text):
            return
        await asyncio.sleep(0.2)
    raise AssertionError(f"sshd never logged {text!r}")


async def ssh(command: list[str], timeout: float = 60) -> tuple[int, str, str]:  # noqa: ASYNC109
    process = await asyncio.create_subprocess_exec(
        *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    async with asyncio.timeout(timeout):
        out, err = await process.communicate()
    return process.returncode or 0, out.decode(), err.decode()


async def test_a_listed_key_logs_in_as_the_training_user_on_a_certified_host(box: Any) -> None:
    laptop, _door, _log, _files = box

    code, out, err = await ssh(laptop.command("ada", "id -u; echo $HOME; test -w /scratch/home"))

    assert (code, out.split()) == (0, ["20001", "/scratch/home"]), err


async def test_a_key_not_on_the_list_is_refused(box: Any) -> None:
    laptop, _door, _log, _files = box

    code, _out, err = await ssh(laptop.command("bo", "true"))

    assert code == 255
    assert "Permission denied" in err


async def test_root_and_other_users_are_refused_even_with_a_listed_key(box: Any) -> None:
    laptop, _door, _log, _files = box

    root = await ssh(laptop.command("ada", "true", user="root"))
    other = await ssh(laptop.command("ada", "true", user="nobody"))

    assert (root[0], other[0]) == (255, 255)


async def test_a_host_without_a_good_certificate_is_not_trusted(box: Any) -> None:
    laptop, _door, _log, _files = box
    (laptop.folder / "known_hosts").write_text("")

    code, _out, err = await ssh(laptop.command("ada", "true"))

    assert code == 255
    assert "Host key verification failed" in err


async def test_a_big_copy_off_the_box_arrives_whole_and_the_door_never_holds_past_its_cap(
    box: Any,
) -> None:
    """P8 in small: 64 MiB by default (TRISHOOL_TRAINING_COPY_MIB=1024 for P8's 1 GiB), 8 times
    the hub's hard stop, copied off the box with scp."""
    laptop, door, _log, _files = box
    size = int(os.environ.get("TRISHOOL_TRAINING_COPY_MIB", "64")) << 20
    made = await ssh(laptop.command("ada", f"head -c {size} /dev/urandom > /scratch/home/big"))
    assert made[0] == 0, made[2]
    target = laptop.folder / "big"
    scp = ["scp", *laptop.options("ada"), f"trishool-train@{BOX}:/scratch/home/big", str(target)]

    started = time.monotonic()
    code, _out, err = await ssh(scp, timeout=900)
    took = time.monotonic() - started

    assert code == 0, err
    assert target.stat().st_size == size
    print(f"copied {size >> 20} MiB in {took:.1f} s")
    assert door.most_held <= HUB_BUFFER_CAP


async def test_cutting_a_key_ends_its_open_session_within_two_seconds_and_refuses_it_again(
    box: Any,
) -> None:
    """P6 at the box: a long session for a key that leaves the list is closed by the agent at
    once; sshd refuses that key from then on."""
    laptop, door, log, files = box
    session = await asyncio.create_subprocess_exec(
        *laptop.command("ada", "sleep 120"),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    await wait_for_log(log, "Accepted publickey")

    started = time.monotonic()
    files.write_keys({})
    cut = await close_cut_sessions(door.pipe, SshdLogins(log), allowed=set())
    async with asyncio.timeout(2):
        await session.wait()
    took = time.monotonic() - started
    again = await ssh(laptop.command("ada", "true"))

    assert len(cut) == 1
    assert took <= 2
    assert door.closes[-1]["reason"] == "access_cut"
    assert again[0] == 255


async def test_a_slow_laptop_slows_the_box_instead_of_filling_the_door(box: Any) -> None:
    """The case flow control is for: the laptop reads far slower than the box sends. Every byte
    arrives and the door never holds past the hub's hard stop. (Measured: with OpenSSH's own
    end-to-end window the backlog stays in the laptop's ssh and the door holds nothing; the box's
    credit is the stop for a client with a bigger window.)"""
    laptop, door, _log, _files = box
    size = 32 << 20
    process = await asyncio.create_subprocess_exec(
        *laptop.command("ada", f"head -c {size} /dev/zero"),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=1 << 16,
    )
    assert process.stdout is not None
    received = 0

    async with asyncio.timeout(300):
        while chunk := await process.stdout.read(1 << 16):
            received += len(chunk)
            await asyncio.sleep(0.002)  # a slow link: about 30 MiB/s at most
        await process.wait()

    assert received == size
    assert door.most_held <= HUB_BUFFER_CAP
