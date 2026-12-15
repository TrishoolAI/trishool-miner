"""Hardened non-TEE boxes on a real Docker: on a clean host the operator compose's `prepare` step
makes the engine's weights folder before the engine is created, and every scratch folder is still
writable by its user after `docker restart` (Docker 29 brings a tmpfs with no options back as root
755). The agent and engine images are stood in for by a small image from the agent's own base."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.engine import supervisor
from trishool_miner.bootstrap import hardening

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("docker") is None, reason="needs docker"),
]

ROOT = Path(__file__).resolve().parents[2]
# release.py is release tooling run from the repository, loaded by path as in the unit tests.
_spec = importlib.util.spec_from_file_location(
    "trishool_miner.bootstrap_release", ROOT / "src" / "trishool_miner" / "bootstrap" / "release.py"
)
assert _spec and _spec.loader
rel: Any = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rel)
BASE = re.search(r"ARG PYTHON_BASE=(\S+)", (ROOT / "image" / "agent.Dockerfile").read_text())
# The agent image's /data is owned by the box user; a fresh data volume copies that owner.
STAND_IN = f"FROM {BASE.group(1) if BASE else ''}\nRUN mkdir /data && chown 10001:10001 /data\n"
BOX_USER = "10001:10001"


def docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=300)  # noqa: S603, S607


@pytest.fixture(scope="module")
def image(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    folder = tmp_path_factory.mktemp("stand-in")
    (folder / "Dockerfile").write_text(STAND_IN)
    tag = f"trishool-hardening-test:{uuid.uuid4().hex[:8]}"
    built = docker("build", "-q", "-t", tag, str(folder))
    assert built.returncode == 0, built.stderr
    yield tag
    docker("rmi", "-f", tag)


def stand_in_compose(image: str, project: str) -> dict[str, Any]:
    compose = rel.operator_compose_dict(gpu=False)
    services = compose["services"]
    del services[rel.AGENT]
    services[rel.PREPARE]["image"] = image
    engine = services[rel.ENGINE]
    engine["image"] = image
    engine["entrypoint"] = ["sleep", "infinity"]
    engine.pop("restart")
    return {
        "name": project,
        "services": services,
        "networks": {"box": compose["networks"]["box"]},
        "volumes": compose["volumes"],
    }


@pytest.fixture
def compose_dir(tmp_path: Path, image: str) -> Iterator[Path]:
    project = f"trishool-hardening-{uuid.uuid4().hex[:8]}"
    (tmp_path / "docker-compose.yml").write_text(json.dumps(stand_in_compose(image, project)))
    (tmp_path / hardening.SECCOMP_FILE_NAME).write_text(rel.strict_seccomp_text())
    yield tmp_path
    docker("compose", "--project-directory", str(tmp_path), "down", "-v", "-t", "1")


def compose(folder: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return docker("compose", "--project-directory", str(folder), *args)


def engine_writes(folder: Path) -> list[str]:
    """Each folder the engine must write, as its own user; the ones it cannot."""
    paths = ["/tmp", rel.ENGINE_HOME, str(Path(supervisor.ENGINE_FILE).parent)]  # noqa: S108
    return [
        path
        for path in paths
        if compose(folder, "exec", "-T", rel.ENGINE, "touch", f"{path}/probe").returncode != 0
    ]


def test_a_clean_host_starts_the_engine_and_it_still_writes_after_a_restart(
    compose_dir: Path,
) -> None:
    started = compose(compose_dir, "up", "-d", rel.ENGINE)
    assert started.returncode == 0, started.stderr
    owner = compose(compose_dir, "exec", "-T", rel.ENGINE, "stat", "-c", "%u:%g", "/data/models")
    assert owner.stdout.strip() == BOX_USER
    assert engine_writes(compose_dir) == []

    restarted = compose(compose_dir, "restart", rel.ENGINE)

    assert restarted.returncode == 0, restarted.stderr
    assert engine_writes(compose_dir) == []


def box_tmpfs_flags() -> list[str]:
    readme = (ROOT / "README.md").read_text()
    mounts = re.findall(r"--tmpfs (\S+)", readme.split("docker run -d --name trishool-box")[1])
    return [flag for mount in mounts for flag in ("--tmpfs", mount)]


def test_the_one_container_box_scratch_folders_survive_a_restart(image: str) -> None:
    name = f"trishool-hardening-box-{uuid.uuid4().hex[:8]}"
    started = docker(
        "run", "-d", "--name", name, "--read-only", *box_tmpfs_flags(), image, "sleep", "infinity"
    )
    assert started.returncode == 0, started.stderr
    try:
        assert docker("restart", "-t", "1", name).returncode == 0

        agent_tmp = docker("exec", "-u", BOX_USER, name, "touch", "/tmp/probe")  # noqa: S108
        root_run = docker("exec", name, "touch", "/run/trishool/probe")

        assert agent_tmp.returncode == 0, agent_tmp.stderr
        assert root_run.returncode == 0, root_run.stderr
    finally:
        docker("rm", "-f", name)
