"""The box launcher on a real Docker: swap by digest with the old engine kept,
rollback of a release that never answers, engine-only restart, training open/close with the
scratch wiped, D27 and replay refusals, and the counter surviving a new launcher process. The
engine is a tiny stand-in that answers /v1/models and /v1/completions; images go through a local
registry so they have real digests."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.launcher.box import Launcher
from trishool_miner.launcher.counter import Counter
from trishool_miner.launcher.docker_api import DockerApi
from trishool_miner.launcher.orders import make_order
from trishool_miner.launcher.orders_v2 import Pins
from trishool_miner.launcher.server import Api
from trishool_miner.protocol import signing

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("docker") is None, reason="needs docker"),
]

BASE = "python:3.12-slim"
FAKE_ENGINE = r"""
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def _send(self, body):
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self): self._send({"data": [{"id": "stand-in"}]})
    def do_POST(self): self._send({"choices": [{"text": " Paris"}]})
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", 8000), H).serve_forever()
"""
SERVES = f'FROM {BASE}\nCOPY engine.py /engine.py\nCMD ["python3", "/engine.py"]\n'
ADMIN = signing.private_key_from_bytes(bytes(range(32)))


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def docker(*args: str) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=300)  # noqa: S603, S607
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.fixture(scope="module")
def images(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, str]]:
    run_id = uuid.uuid4().hex[:8]
    # Docker Desktop's daemon reaches a fixed published port on localhost, not an ephemeral one.
    port = str(free_port())
    registry = docker(
        "run", "-d", "--rm", "-p", f"{port}:5000", f"--name=launcher-reg-{run_id}", "registry:2"
    )
    for _ in range(50):  # the registry takes a moment to listen
        ready = subprocess.run(["curl", "-sf", f"http://localhost:{port}/v2/"], capture_output=True)  # noqa: S603, S607
        if ready.returncode == 0:
            break
        time.sleep(0.2)
    refs: dict[str, str] = {}
    folder: Path = tmp_path_factory.mktemp("fake-engine")
    (folder / "engine.py").write_text(FAKE_ENGINE)
    recipes = {
        "v1": f"{SERVES}ENV RELEASE=v1\n",
        "v2": f"{SERVES}ENV RELEASE=v2\n",
        "v3": f"{SERVES}ENV RELEASE=v3\n",
        "broken": f'FROM {BASE}\nCMD ["python3", "-c", "raise SystemExit(1)"]\n',
    }
    try:
        for name, recipe in recipes.items():
            (folder / "Dockerfile").write_text(recipe)
            tag = f"localhost:{port}/launcher-test-engine:{name}-{run_id}"
            docker("build", "-q", "-t", tag, str(folder))
            docker("push", "-q", tag)
            refs[name] = docker("inspect", "--format", "{{index .RepoDigests 0}}", tag)
        yield refs
    finally:
        docker("rm", "-f", registry)
        for ref in refs.values():
            subprocess.run(["docker", "rmi", "-f", ref], capture_output=True)  # noqa: S603, S607


@pytest.fixture
def box(images: dict[str, str]) -> Iterator[str]:
    project = f"lt{uuid.uuid4().hex[:8]}"
    docker("network", "create", "--internal", f"{project}_box")
    docker("volume", "create", f"{project}_training-scratch")
    docker(
        "run",
        "-d",
        "--name",
        f"{project}-engine-1",
        "--network",
        f"{project}_box",
        "--network-alias",
        "engine",
        "--restart",
        "always",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--label",
        f"com.docker.compose.project={project}",
        images["v1"],
    )
    docker(
        "run",
        "-d",
        "--name",
        f"{project}-training-1",
        "--network",
        "none",
        "--restart",
        "always",
        "-v",
        f"{project}_training-scratch:/scratch",
        "--entrypoint",
        "sleep",
        BASE,
        "infinity",
    )
    yield project
    names = docker("ps", "-aq", "--filter", f"name={project}-")
    markers = docker("ps", "-aq", "--filter", f"label=trishool.launcher.state={project}")
    for cid in {*names.split(), *markers.split()}:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)  # noqa: S603, S607
    subprocess.run(  # noqa: S603
        ["docker", "volume", "rm", "-f", f"{project}_training-scratch"],  # noqa: S607
        capture_output=True,
    )
    subprocess.run(["docker", "network", "rm", f"{project}_box"], capture_output=True)  # noqa: S603, S607


def api(project: str) -> Api:
    dock = DockerApi()
    launcher = Launcher(dock, Counter(dock, project, BASE), project, BASE, ready_timeout_s=60)
    return Api(launcher, Pins((signing.public_key_text(ADMIN),)), spawn=lambda work: work())


def order(a: Api, kind: str, seq: int, **extra: Any) -> bytes:
    body = {
        "kind": kind,
        "seq": seq,
        "to": a.launcher.counter.memory.launcher_id,
        "expires_at": int(time.time() * 1000) + 60_000,
        **extra,
    }
    return json.dumps(make_order(ADMIN, body)).encode()


def inspect(name: str) -> dict[str, Any]:
    return dict(json.loads(docker("inspect", name))[0])


def test_swap_keeps_the_old_engine_and_rolls_back_a_broken_release(
    box: str, images: dict[str, str]
) -> None:
    a = api(box)

    assert (
        a.handle(
            "POST", "/order", order(a, "engine_release", 1, release_id="v2", image=images["v2"])
        )[0]
        == 202
    )
    engine = inspect(f"{box}-engine-1")
    assert engine["Config"]["Image"] == images["v2"]
    assert engine["HostConfig"]["RestartPolicy"]["Name"] == "always"
    assert engine["HostConfig"]["ReadonlyRootfs"] is True  # the compose's hardening carried over
    assert inspect(f"{box}-engine-1-prev")["State"]["Status"] == "created"  # never started

    a.handle(
        "POST", "/order", order(a, "engine_release", 2, release_id="broken", image=images["broken"])
    )

    assert a.launcher.events[-1]["event"] == "rolled_back"
    engine = inspect(f"{box}-engine-1")
    assert (engine["Config"]["Image"], engine["State"]["Status"]) == (images["v2"], "running")


def test_engine_restart_and_training_open_close(box: str) -> None:
    a = api(box)
    before = inspect(f"{box}-engine-1")["State"]["StartedAt"]

    a.handle("POST", "/engine/restart", b"")
    assert inspect(f"{box}-engine-1")["State"]["StartedAt"] != before
    assert a.launcher.events[-1]["event"] == "engine_restarted"

    a.handle("POST", "/order", order(a, "training_open", 1))
    assert inspect(f"{box}-engine-1")["State"]["Status"] == "exited"
    docker("exec", f"{box}-training-1", "sh", "-c", "echo secret > /scratch/notes.txt")
    old_training = inspect(f"{box}-training-1")["Id"]

    a.handle("POST", "/order", order(a, "training_close", 2))

    assert inspect(f"{box}-training-1")["Id"] != old_training
    closed = next(e for e in a.launcher.events if e["event"] == "training_closed")
    assert closed["scratch_files"] == 0
    assert docker("exec", f"{box}-training-1", "ls", "-A", "/scratch") == ""
    assert inspect(f"{box}-engine-1")["State"]["Status"] == "running"


class Died(BaseException):
    """The launcher process ended here."""


def test_a_wipe_cut_off_after_its_container_went_is_restored_and_wiped_again(
    box: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = api(box)
    before = inspect(f"{box}-training-1")
    docker("exec", f"{box}-training-1", "sh", "-c", "echo secret > /scratch/notes.txt")

    def die(*_: object) -> None:
        raise Died

    with monkeypatch.context() as patch:
        patch.setattr(a.launcher.docker, "remove_volume", die)
        with pytest.raises(Died):
            a.launcher.run({"kind": "training_wipe", "seq": 1})
    assert f"{box}-training-1" not in docker("ps", "-a", "--format", "{{.Names}}").split()

    again = api(box)
    again.launcher.recover()

    back = inspect(f"{box}-training-1")
    assert back["State"]["Status"] == "running"
    assert back["Config"]["Cmd"] == before["Config"]["Cmd"]
    assert back["Mounts"][0]["Name"] == before["Mounts"][0]["Name"]
    assert set(back["NetworkSettings"]["Networks"]) == set(before["NetworkSettings"]["Networks"])
    assert again.launcher.state()["wipe_failed"] == {"job_id": "", "scratch_files": -1}

    again.launcher.run({"kind": "training_wipe", "seq": 2})

    assert docker("exec", f"{box}-training-1", "ls", "-A", "/scratch") == ""
    assert again.launcher.state()["wipe_failed"] is None


def test_wiping_again_empties_scratch_beside_a_running_engine(box: str) -> None:
    a = api(box)
    before = inspect(f"{box}-engine-1")["State"]["StartedAt"]
    docker("exec", f"{box}-training-1", "sh", "-c", "echo secret > /scratch/notes.txt")

    a.launcher.run({"kind": "training_wipe", "seq": 1})

    assert docker("exec", f"{box}-training-1", "ls", "-A", "/scratch") == ""
    assert a.launcher.events[-1]["event"] == "training_closed"
    engine = inspect(f"{box}-engine-1")["State"]
    assert (engine["Status"], engine["StartedAt"]) == ("running", before)


def test_d27_and_replay_hold_across_a_new_launcher_process(
    box: str, images: dict[str, str]
) -> None:
    a = api(box)
    opened = order(a, "training_open", 1)
    a.handle("POST", "/order", opened)

    again = api(box)  # the launcher restarted (or compose recreated it)

    swap = order(again, "engine_release", 2, release_id="v2", image=images["v2"])
    assert again.handle("POST", "/order", swap)[0] == 409
    assert again.handle("POST", "/engine/restart", b"")[0] == 409
    assert again.handle("POST", "/order", opened)[1]["error"]["code"] == "replay"
    forged = json.loads(order(again, "training_close", 3))
    forged["seq"] = 4
    assert again.handle("POST", "/order", json.dumps(forged).encode())[0] == 403
