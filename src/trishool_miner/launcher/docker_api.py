"""The few Docker Engine API calls the launcher makes, over the Docker socket with httpx (no
Docker SDK). Every call has a timeout; a failed call raises DockerError with a short reason."""

import json
import re
import struct
import time
from typing import Any
from urllib.parse import quote

import httpx

HOST = "http://docker"
# The daemon's own version, asked once: Docker 29 refuses clients older than API 1.44, so a pinned
# version breaks on new hosts (#202, 14 Dec).
API_VERSION_RE = re.compile(r"^1\.\d{1,3}$")
CALL_TIMEOUT_S = 60.0
# A pull of a ~10 GB engine image; Docker's own pull may take this long (dstack fix, 14 Dec).
PULL_TIMEOUT_S = 1800.0
# Docker answers only once every file is gone, and a training scratch may hold terabytes.
VOLUME_REMOVE_TIMEOUT_S = 1800.0


class DockerError(RuntimeError):
    pass


def demux(raw: bytes) -> str:
    """The text of Docker's multiplexed stdout/stderr stream (8-byte frame headers)."""
    out, at = bytearray(), 0
    while at + 8 <= len(raw):
        (size,) = struct.unpack(">I", raw[at + 4 : at + 8])
        out += raw[at + 8 : at + 8 + size]
        at += 8 + size
    return out.decode(errors="replace")


class DockerApi:
    def __init__(
        self,
        socket_path: str = "/var/run/docker.sock",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._http = httpx.Client(
            transport=transport or httpx.HTTPTransport(uds=socket_path), timeout=CALL_TIMEOUT_S
        )
        self._api: str | None = None

    def _base(self) -> str:
        if self._api is None:
            try:
                version = self._http.get(HOST + "/_ping").headers.get("Api-Version", "")
            except httpx.HTTPError as error:
                raise DockerError(f"GET /_ping: {type(error).__name__}") from error
            if not API_VERSION_RE.match(version):
                raise DockerError(f"GET /_ping: unusable API version {version[:20]!r}")
            self._api = f"{HOST}/v{version}"
        return self._api

    def _call(
        self, method: str, path: str, *, ok: tuple[int, ...] = (200, 201, 204), **kw: Any
    ) -> httpx.Response:
        try:
            response = self._http.request(method, self._base() + path, **kw)
        except httpx.HTTPError as error:
            raise DockerError(f"{method} {path.split('?')[0]}: {type(error).__name__}") from error
        if response.status_code not in ok:
            message = response.text[:200]
            raise DockerError(f"{method} {path.split('?')[0]}: {response.status_code} {message}")
        return response

    def inspect(self, name: str) -> dict[str, Any] | None:
        response = self._call("GET", f"/containers/{quote(name)}/json", ok=(200, 404))
        return None if response.status_code == 404 else response.json()

    def image(self, ref: str) -> dict[str, Any] | None:
        response = self._call("GET", f"/images/{quote(ref, safe='')}/json", ok=(200, 404))
        return None if response.status_code == 404 else response.json()

    def pull(self, ref: str) -> None:
        repo, _, digest = ref.partition("@")
        params = {"fromImage": repo, "tag": digest}
        with self._http.stream(
            "POST", self._base() + "/images/create", params=params, timeout=PULL_TIMEOUT_S
        ) as response:
            if response.status_code != 200:
                raise DockerError(f"pull: {response.status_code}")
            for line in response.iter_lines():
                if line and "error" in json.loads(line):
                    raise DockerError("pull: " + str(json.loads(line)["error"])[:200])

    def create(self, name: str, body: dict[str, Any]) -> str:
        response = self._call("POST", "/containers/create", params={"name": name}, json=body)
        return str(response.json()["Id"])

    def connect(self, network: str, container: str, aliases: list[str]) -> None:
        body = {"Container": container, "EndpointConfig": {"Aliases": aliases}}
        self._call("POST", f"/networks/{quote(network)}/connect", json=body)

    def start(self, container: str) -> None:
        self._call("POST", f"/containers/{container}/start", ok=(204, 304))

    def stop(self, container: str, timeout_s: int) -> None:
        self._call(
            "POST",
            f"/containers/{container}/stop?t={timeout_s}",
            ok=(204, 304),
            timeout=CALL_TIMEOUT_S + timeout_s,
        )

    def restart(self, container: str, timeout_s: int) -> None:
        self._call(
            "POST",
            f"/containers/{container}/restart?t={timeout_s}",
            timeout=CALL_TIMEOUT_S + timeout_s,
        )

    def remove(self, container: str) -> None:
        self._call("DELETE", f"/containers/{container}?force=1", ok=(204, 404))

    def rename(self, container: str, name: str) -> None:
        self._call("POST", f"/containers/{container}/rename", params={"name": name})

    def set_restart(self, container: str, policy: str) -> None:
        self._call(
            "POST", f"/containers/{container}/update", json={"RestartPolicy": {"Name": policy}}
        )

    def exec(self, container: str, cmd: list[str], timeout_s: float) -> tuple[int, str]:
        body = {"Cmd": cmd, "AttachStdout": True, "AttachStderr": True}
        exec_id = self._call("POST", f"/containers/{container}/exec", json=body).json()["Id"]
        raw = self._call(
            "POST",
            f"/exec/{exec_id}/start",
            json={"Detach": False, "Tty": False},
            timeout=timeout_s,
        ).content
        code = self._call("GET", f"/exec/{exec_id}/json").json()["ExitCode"]
        return int(code if code is not None else -1), demux(raw)

    def engine_started(self, project: str, service: str, wait_s: float) -> bool:
        """Whether a container of this compose service started within the next `wait_s`. Docker
        ends the event stream at `until`, so the call never outlasts the wait."""
        since = int(time.time())
        filters = {
            "type": ["container"],
            "event": ["start"],
            "label": [
                f"com.docker.compose.project={project}",
                f"com.docker.compose.service={service}",
            ],
        }
        params = {"since": since, "until": since + int(wait_s), "filters": json.dumps(filters)}
        url = self._base() + "/events"
        try:
            with self._http.stream("GET", url, params=params, timeout=CALL_TIMEOUT_S + wait_s) as r:
                if r.status_code != 200:
                    raise DockerError(f"GET /events: {r.status_code}")
                return any(line.strip() for line in r.iter_lines())
        except httpx.HTTPError as error:
            raise DockerError(f"GET /events: {type(error).__name__}") from error

    def containers(self, label: str) -> list[dict[str, Any]]:
        filters = json.dumps({"label": [label]})
        return list(
            self._call("GET", "/containers/json", params={"all": 1, "filters": filters}).json()
        )

    def remove_volume(self, name: str) -> None:
        self._call(
            "DELETE",
            f"/volumes/{quote(name)}?force=1",
            ok=(204, 404),
            timeout=VOLUME_REMOVE_TIMEOUT_S,
        )

    def create_volume(self, name: str, labels: dict[str, str]) -> None:
        self._call("POST", "/volumes/create", json={"Name": name, "Labels": labels})

    def run_once(self, name: str, body: dict[str, Any], timeout_s: float) -> tuple[int, str]:
        """Create, run to its end, read its output and remove a short-lived container."""
        container = self.create(name, body)
        try:
            self.start(container)
            waited = self._call("POST", f"/containers/{container}/wait", timeout=timeout_s)
            logs = self._call("GET", f"/containers/{container}/logs?stdout=1&stderr=1").content
            return int(waited.json()["StatusCode"]), demux(logs)
        finally:
            self.remove(container)
