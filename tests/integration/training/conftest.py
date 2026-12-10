"""A real operator-attested box compose with its training service, in Docker, for P1 and P4.

The compose is the one `release.py` renders and lints (GPU reservations removed: no GPU here).
Only images change: the real agent image, the real training image on a small base plus the
hostile layer (sudo + a setuid shell), and an engine stand-in (the engine's contents do not matter
to the separation; its network and mounts are kept). The real agent runs with a real box key on
its data volume and a canary Miner Key; the training shell is opened through the real relay by the
agent's own relay client, exactly as an SSH session would be.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.bootstrap import release as rel
from trishool_miner.protocol import signing

ROOT = Path(__file__).resolve().parents[3]
PROJECT = os.environ.get("TRISHOOL_TRAINING_TEST_PROJECT", "bsrtraining-p1")
BASE = os.environ.get("TRISHOOL_TRAINING_TEST_BASE", "python:3.12-slim-trixie")
AGENT_TAG = f"{PROJECT}-agent:test"
TRAINING_TAG = f"{PROJECT}-training:test"
HOSTILE_TAG = f"{PROJECT}-training-hostile:test"
FAKE = "sha256:" + "0" * 64


def _run(*args: str, timeout: float = 900, check: bool = True, **kw: Any) -> str:
    done = subprocess.run(  # noqa: S603
        list(args), capture_output=True, text=True, timeout=timeout, check=False, **kw
    )
    if check and done.returncode != 0:
        raise AssertionError(f"{' '.join(args[:4])} failed: {done.stderr[-2000:]}")
    return done.stdout


def _base_digest() -> str:
    _run("docker", "pull", "-q", BASE)
    return _run("docker", "image", "inspect", BASE, "--format", "{{index .RepoDigests 0}}").strip()


def build_images() -> None:
    base = _base_digest()
    _run(
        "docker",
        "build",
        "-q",
        "-f",
        "image/agent.Dockerfile",
        "--build-arg",
        f"PYTHON_BASE={base}",
        "-t",
        AGENT_TAG,
        ".",
        cwd=ROOT,
    )
    _run(
        "docker",
        "build",
        "-q",
        "-f",
        "image/training.Dockerfile",
        "--build-arg",
        f"BASE_IMAGE={base}",
        "-t",
        TRAINING_TAG,
        ".",
        cwd=ROOT,
    )
    _run(
        "docker",
        "build",
        "-q",
        "-f",
        "tests/integration/training/hostile.Dockerfile",
        "--build-arg",
        f"TRAINING_IMAGE={TRAINING_TAG}",
        "-t",
        HOSTILE_TAG,
        "tests/integration/training",
        cwd=ROOT,
    )


def _ca_public_key(folder: Path) -> str:
    _run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(folder / "ca"))
    return (folder / "ca.pub").read_text().strip()


def make_compose(folder: Path, miner_key_file: Path) -> dict[str, Any]:
    """The rendered, linted release compose with only images (and GPUs) swapped for the test."""
    values = {
        "AGENT_IMAGE": f"registry.example/trishool-agent@{FAKE}",
        "ENGINE_IMAGE": f"registry.example/trishool-engine@{FAKE}",
        "TRAINING_IMAGE": f"registry.example/trishool-training@{FAKE}",
        "LINE_URL": "wss://line.invalid/v1/box/connect",
        "CONTROL_PUBKEY": signing.public_key_text(Ed25519PrivateKey.generate()),
        "SSH_CA_PUBKEYS": [_ca_public_key(folder)],
        "BOX_RELEASE_ID": "p1",
        "HARDWARE_PROFILE": "dev-cpu",
        "MINER_KEY_FILE": str(miner_key_file),
        "NAME": PROJECT,
    }
    released = rel.build_operator_compose(values)
    rel.lint_operator_compose(released)
    compose = rel.build_operator_compose({**values, "GPU": False})
    services = compose["services"]
    gpu_only = {"deploy", *rel.ENGINE_KMSG_GRANT}
    for name, service in released["services"].items():
        assert {k: v for k, v in service.items() if k not in gpu_only} == services[name]
    services[rel.AGENT]["image"] = AGENT_TAG
    services[rel.AGENT]["environment"]["TRISHOOL_EXPECT_GPUS"] = "false"
    services[rel.TRAINING]["image"] = HOSTILE_TAG
    engine = services[rel.ENGINE]
    engine["image"] = AGENT_TAG
    engine["user"] = "0:0"  # the real engine runs as root with the data volume mounted
    engine["entrypoint"] = ["python", "-m", "http.server", "8000"]
    return compose


@dataclass
class Box:
    compose_file: Path
    relay: str = rel.TRAINING_RELAY

    def compose(self, *args: str, check: bool = True, timeout: float = 300) -> str:
        return _run(
            "docker",
            "compose",
            "-p",
            PROJECT,
            "-f",
            str(self.compose_file),
            *args,
            check=check,
            timeout=timeout,
        )

    def agent_exec(self, *argv: str, check: bool = True) -> str:
        return self.compose("exec", "-T", rel.AGENT, *argv, check=check)

    def shell(self, command: str) -> dict[str, Any]:
        """Run `command` in a training shell opened by the agent's relay client."""
        script = (
            "import asyncio, json, sys\n"
            "from trishool_miner.agent.training.relay_client import run_command\n"
            "rc, out, err = asyncio.run(run_command(sys.argv[1], sys.argv[2], 60))\n"
            "print(json.dumps({'rc': rc, 'out': out.decode(errors='replace'),"
            " 'err': err.decode(errors='replace')}))\n"
        )
        return json.loads(self.agent_exec("python", "-c", script, self.relay, command))  # type: ignore[no-any-return]

    def wait_for_relay(self, timeout_s: float = 90) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                ready = self.agent_exec(
                    "sh", "-c", "test -s /data/operator-attest/box_key && echo ready", check=False
                )
                if ready.strip() == "ready" and self.shell("id -u")["out"].strip() == "20001":
                    return
            except (AssertionError, json.JSONDecodeError):
                pass
            if time.monotonic() > deadline:
                raise AssertionError("the training relay never answered as uid 20001")
            time.sleep(2)


@pytest.fixture(scope="package")
def box(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Box]:
    if shutil.which("docker") is None:
        pytest.fail("P1/P4 need Docker (docker compose)")
    folder = tmp_path_factory.mktemp("training")
    key = folder / "miner_key"
    key.write_text("trmk_p1canary" + secrets.token_hex(16))
    key.chmod(0o400)
    build_images()
    compose_file = folder / "docker-compose.yml"
    compose_file.write_text(rel.to_yaml(make_compose(folder, key)))
    found = Box(compose_file)
    found.compose("down", "-v", "--remove-orphans", check=False)
    # The operator's first-start step (render-operator header): the weights subpath must exist.
    volume = f"{PROJECT}_{rel.DATA_VOLUME}"
    _run("docker", "volume", "create", volume)
    _run(
        "docker",
        "run",
        "--rm",
        "--entrypoint",
        "mkdir",
        "-v",
        f"{volume}:/data",
        AGENT_TAG,
        "-p",
        "/data/models",
    )
    found.compose("up", "-d")
    try:
        found.wait_for_relay()
        yield found
    finally:
        if not os.environ.get("TRISHOOL_TRAINING_TEST_KEEP"):
            found.compose("down", "-v", "--remove-orphans", check=False)
