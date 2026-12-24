"""An in-memory Docker for the launcher's unit tests: containers with names, labels, status,
restart policy and a start count; images; volumes. `ready` decides what the engine probe sees."""

import copy
import itertools
from collections.abc import Callable
from typing import Any

from trishool_miner.launcher.docker_api import DockerError

_ids = itertools.count(1)


class FakeDocker:
    def __init__(self) -> None:
        self.containers_by_id: dict[str, dict[str, Any]] = {}
        self.images: dict[str, dict[str, Any]] = {}
        self.volumes: dict[str, dict[str, Any]] = {}
        self.pulled: list[str] = []
        self.stop_grace_s: list[int] = []  # each stop's grace before Docker kills, in order
        self.calls: list[tuple[str, str]] = []
        # image ref -> True (probe answers), False (probe fails), "exit" (container exits)
        self.engine_health: dict[str, Any] = {}
        self.scratch_files = 0
        self.left_after_wipe = 0  # what the check finds in the fresh volume; more is a failed wipe
        # What the engine's control file says: "model" (a start file names one), "none" (stop
        # file or no file: an emptied box), or None (the check cannot run).
        self.engine_model: str | None = "model"
        self.fail_pull = False
        self.created: list[dict[str, Any]] = []
        # (call, start of its container's or volume's name) that raises `error`, or None.
        self.breaks_at: tuple[str, str] | None = None
        self.error: BaseException = DockerError("broken")
        self.on_call: Callable[[], None] = lambda: None  # what another thread does meanwhile

    # ---- helpers for tests ----
    def _reach(self, call: str, name: str) -> None:
        self.on_call()
        if self.breaks_at and call == self.breaks_at[0] and name.startswith(self.breaks_at[1]):
            raise self.error

    def add_image(self, ref: str, env: list[str] | None = None) -> None:
        self.images[ref] = {"Id": "img-" + ref[-6:], "Config": {"Env": env or [], "Labels": {}}}

    def add_container(
        self,
        name: str,
        image: str,
        labels: dict[str, str] | None = None,
        status: str = "running",
        networks: list[str] | None = None,
    ) -> str:
        cid = f"c{next(_ids)}"
        self.containers_by_id[cid] = {
            "Id": cid,
            "Name": "/" + name,
            "Image": self.images[image]["Id"],
            "Config": {"Image": image, "Env": ["A=1"], "Labels": dict(labels or {})},
            "HostConfig": {"RestartPolicy": {"Name": "always"}},
            "NetworkSettings": {
                "Networks": {n: {"Aliases": [name]} for n in (networks or ["box"])}
            },
            "State": {"Status": status, "StartedAt": f"t{next(_ids)}"},
        }
        return cid

    def by_name(self, name: str) -> dict[str, Any] | None:
        for c in self.containers_by_id.values():
            if c["Name"] == "/" + name:
                return c
        return None

    def names(self) -> list[str]:
        return sorted(c["Name"][1:] for c in self.containers_by_id.values())

    def _get(self, ref: str) -> dict[str, Any]:
        found = self.containers_by_id.get(ref) or self.by_name(ref)
        if found is None:
            raise DockerError(f"no such container {ref}")
        return found

    # ---- the DockerApi surface ----
    def inspect(self, name: str) -> dict[str, Any] | None:
        found = self.containers_by_id.get(name) or self.by_name(name)
        return copy.deepcopy(found) if found else None

    def image(self, ref: str) -> dict[str, Any] | None:
        return copy.deepcopy(self.images.get(ref))

    def pull(self, ref: str) -> None:
        if self.fail_pull:
            raise DockerError("pull: denied")
        self.pulled.append(ref)
        self.add_image(ref)

    def create(self, name: str, body: dict[str, Any]) -> str:
        if self.by_name(name):
            raise DockerError("name in use")
        self._reach("create", name)
        self.created.append(copy.deepcopy(body))
        image = body["Image"]
        cid = f"c{next(_ids)}"
        nets = body.get("NetworkingConfig", {}).get("EndpointsConfig", {}) or {"none": {}}
        self.containers_by_id[cid] = {
            "Id": cid,
            "Name": "/" + name,
            "Image": self.images.get(image, {"Id": "img-x"})["Id"],
            "Config": {
                "Image": image,
                "Env": body.get("Env", []),
                "Labels": dict(body.get("Labels") or {}),
            },
            "HostConfig": copy.deepcopy(body.get("HostConfig") or {}),
            "NetworkSettings": {"Networks": {n: dict(v) for n, v in nets.items()}},
            "State": {"Status": "created", "StartedAt": ""},
            "Body": copy.deepcopy(body),
        }
        return cid

    def connect(self, network: str, container: str, aliases: list[str]) -> None:
        self._reach("connect", self._get(container)["Name"][1:])
        self._get(container)["NetworkSettings"]["Networks"][network] = {"Aliases": aliases}

    def _started(self, c: dict[str, Any]) -> None:
        health = self.engine_health.get(c["Config"]["Image"], True)
        c["State"] = {
            "Status": "exited" if health == "exit" else "running",
            "StartedAt": f"t{next(_ids)}",
        }

    def start(self, container: str) -> None:
        self._reach("start", self._get(container)["Name"][1:])
        self.calls.append(("start", self._get(container)["Name"][1:]))
        self._started(self._get(container))

    def stop(self, container: str, timeout_s: int) -> None:
        self._reach("stop", self._get(container)["Name"][1:])
        self.calls.append(("stop", self._get(container)["Name"][1:]))
        self.stop_grace_s.append(timeout_s)
        self._get(container)["State"]["Status"] = "exited"

    def restart(self, container: str, timeout_s: int) -> None:
        self.calls.append(("restart", self._get(container)["Name"][1:]))
        self._started(self._get(container))

    def remove(self, container: str) -> None:
        c = self.containers_by_id.get(container) or self.by_name(container)
        if c:
            self._reach("remove", c["Name"][1:])
            del self.containers_by_id[c["Id"]]

    def rename(self, container: str, name: str) -> None:
        if self.by_name(name):
            raise DockerError("name in use")
        self._get(container)["Name"] = "/" + name

    def set_restart(self, container: str, policy: str) -> None:
        self._get(container)["HostConfig"]["RestartPolicy"] = {"Name": policy}

    def exec(self, container: str, cmd: list[str], timeout_s: float) -> tuple[int, str]:
        c = self._get(container)
        if c["State"]["Status"] != "running":
            raise DockerError("not running")
        if "start.json" in cmd[-1]:
            return (0, self.engine_model + "\n") if self.engine_model else (1, "no control dir")
        ok = self.engine_health.get(c["Config"]["Image"], True) is True
        return (0, '{"model": "m", "ms": 5, "answer": " Paris"}') if ok else (1, "refused")

    def containers(self, label: str) -> list[dict[str, Any]]:
        key, _, value = label.partition("=")
        return [
            {"Id": c["Id"], "Names": [c["Name"]], "Labels": dict(c["Config"]["Labels"])}
            for c in self.containers_by_id.values()
            if c["Config"]["Labels"].get(key) == value
        ]

    def remove_volume(self, name: str) -> None:
        self._reach("remove_volume", name)
        if self.by_name("box-scratch-check"):
            raise DockerError("volume is in use")
        self.volumes.pop(name, None)

    def create_volume(self, name: str, labels: dict[str, str]) -> None:
        self._reach("create_volume", name)
        self.volumes[name] = {"Labels": labels}
        self.scratch_files = self.left_after_wipe

    def run_once(self, name: str, body: dict[str, Any], timeout_s: float) -> tuple[int, str]:
        self.calls.append(("run_once", name))
        self._reach("run_once", name)
        return 0, f"{self.scratch_files}\n"
