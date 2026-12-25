"""The launcher's container work (rebuilt from the 14 Dec v1-box research launcher). It owns:
- engine swap by digest, rolling back when the new one fails its first real request (no
  `restart: always` until then). The previous engine's image, and the compose's own, stay on the
  box in never-started containers outside the compose project: dstack's boot (`compose up
  --remove-orphans`, then `image prune -af`) then keeps the swapped engine serving and both
  images, so a rollback or a boot downloads nothing;
- engine-only restart (auto-fix);
- training open (engine stopped) and close (training container recreated, scratch deleted and
  checked empty, engine started again); a wipe again does the same with the engine left alone.
D27: no engine swap or restart while training is open. The launcher never re-sends the engine's
start file: after each engine container start the agent does (F4); the launcher only waits for
a real answer, read by exec inside the engine (it has no network path to the engine)."""

import contextlib
import json
import logging
import secrets
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any, Protocol

from trishool_miner.launcher.counter import Counter
from trishool_miner.launcher.docker_api import DockerError
from trishool_miner.launcher.lists import ADMIN_LIST, ENGINE_LIST, version_of
from trishool_miner.launcher.orders import (
    ENGINE_RELEASE,
    ENGINE_RESTART,
    TRAINING_CLOSE,
    TRAINING_OPEN,
    TRAINING_WIPE,
)

log = logging.getLogger(__name__)

RELEASE_LABEL = "trishool.release"
STOP_TIMEOUT_S = 30
# An engine started beside open training (dstack's boot) gets this long to exit, then Docker
# kills it: it must not share the box (and its GPU) with training any longer than that.
HOLD_STOP_TIMEOUT_S = 5
PROBE_TIMEOUT_S = 150.0
PROBE_EVERY_S = 3.0
SCRATCH_CHECK_TIMEOUT_S = 60.0
UNKNOWN_FILES = -1  # the wipe broke, or its check could not count
TRAINING_SPEC_LABEL = "trishool.launcher.training-spec"
HISTORY = 50
COMPOSE_LABEL_PREFIX = "com.docker.compose."
# Image-level settings a recreate leaves to the new image when the compose did not set them.
IMAGE_KEYS = ("Cmd", "Entrypoint", "WorkingDir", "User", "Healthcheck", "ExposedPorts", "Volumes")

# One short real request, from inside the engine to itself: the release counts as good only
# when it answers (dstack fix B, 14 Dec).
PROBE = r"""
import json,time,urllib.request as u
t=time.time()
m=json.load(u.urlopen("http://127.0.0.1:8000/v1/models",timeout=5))["data"][0]["id"]
p="The capital of France is"
b=json.dumps({"model":m,"prompt":p,"max_tokens":8,"temperature":0}).encode()
h={"Content-Type":"application/json"}
r=json.load(u.urlopen(u.Request("http://127.0.0.1:8000/v1/completions",b,h),timeout=120))
print(json.dumps({"model":m,"ms":round((time.time()-t)*1000)}))
"""
# Whether the agent's start file (engine control dir, controlfile.py) names a model: "none" for a
# stop file or no file (an emptied box), "model" otherwise. Unreadable: exit 1.
MODEL_CHECK = r"""
import json,os
d=os.environ.get("TRISHOOL_CONTROL_DIR") or os.path.join(
    os.environ.get("TRISHOOL_DATA_DIR","/data"),"engine","control")
try:
    s=json.load(open(os.path.join(d,"start.json")))
except FileNotFoundError:
    s={}
print("none" if s.get("stop") or not s.get("model_dir") else "model")
"""
SCRATCH_COUNT = "import os;print(len(os.listdir('/scratch')))"


class Docker(Protocol):
    def inspect(self, name: str) -> dict[str, Any] | None: ...
    def image(self, ref: str) -> dict[str, Any] | None: ...
    def pull(self, ref: str) -> None: ...
    def create(self, name: str, body: dict[str, Any]) -> str: ...
    def connect(self, network: str, container: str, aliases: list[str]) -> None: ...
    def start(self, container: str) -> None: ...
    def stop(self, container: str, timeout_s: int) -> None: ...
    def restart(self, container: str, timeout_s: int) -> None: ...
    def remove(self, container: str) -> None: ...
    def rename(self, container: str, name: str) -> None: ...
    def set_restart(self, container: str, policy: str) -> None: ...
    def exec(self, container: str, cmd: list[str], timeout_s: float) -> tuple[int, str]: ...
    def remove_volume(self, name: str) -> None: ...
    def create_volume(self, name: str, labels: dict[str, str]) -> None: ...
    def run_once(self, name: str, body: dict[str, Any], timeout_s: float) -> tuple[int, str]: ...


class RefusedError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def digest_of(image_ref: str) -> str:
    return image_ref.partition("@")[2]


def recreate_body(
    attrs: dict[str, Any], old_image: dict[str, Any], new_image: dict[str, Any], image_ref: str
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """A create body that keeps everything the compose set on `attrs` (env, mounts, user, limits,
    security options, networks) and lets the new image bring its own defaults. Returns the body
    and the extra networks to connect after create (the API takes only one at create)."""
    config = dict(attrs["Config"])
    old_config = old_image.get("Config") or {}
    new_config = new_image.get("Config") or {}
    old_env = set(old_config.get("Env") or [])
    env = [e for e in (config.get("Env") or []) if e not in old_env] + list(
        new_config.get("Env") or []
    )
    merged: dict[str, str] = {}
    for entry in env:  # the compose's own env wins over the new image's
        merged.setdefault(entry.split("=", 1)[0], entry)
    config["Env"] = list(merged.values())
    for key in IMAGE_KEYS:
        if config.get(key) == old_config.get(key):
            config.pop(key, None)
    image_labels = old_config.get("Labels") or {}
    config["Labels"] = {
        key: value for key, value in (config.get("Labels") or {}).items() if key not in image_labels
    }
    for key in ("Hostname", "Domainname"):
        config.pop(key, None)
    config["Image"] = image_ref
    config["HostConfig"] = dict(attrs["HostConfig"])
    networks = attrs["NetworkSettings"]["Networks"] or {}
    names = list(networks)
    if names:
        first = names[0]
        config["NetworkingConfig"] = {
            "EndpointsConfig": {first: {"Aliases": networks[first].get("Aliases") or []}}
        }
    return config, {name: networks[name].get("Aliases") or [] for name in names[1:]}


class Launcher:
    def __init__(
        self,
        docker: Docker,
        counter: Counter,
        project: str,
        self_image: str,
        *,
        engine_service: str = "engine",
        training_service: str = "training",
        scratch_volume: str = "training-scratch",
        ready_timeout_s: float = 1800.0,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        now_ms: Callable[[], int] = lambda: int(time.time() * 1000),
    ) -> None:
        self.docker = docker
        self.counter = counter
        self.project = project
        self.self_image = self_image
        self.engine_service = engine_service
        self.engine_name = f"{project}-{engine_service}-1"
        self.training_name = f"{project}-{training_service}-1"
        self.training_spec_name = f"{project}-training-spec"
        self.scratch_check_name = f"{project}-scratch-check"
        self.scratch_volume = f"{project}_{scratch_volume}"
        self.scratch_volume_short = scratch_volume
        self.ready_timeout_s = ready_timeout_s
        self._sleep = sleep
        self._monotonic = monotonic
        self._now_ms = now_ms
        # The last finished wipe's failure. The counter already says "unknown" while one runs.
        self.wipe_failed = counter.memory.wipe_failed
        self.phase = "idle"
        # Events are numbered per launcher process; `boot` tells the agent the numbering restarted.
        self.boot = secrets.token_hex(4)
        self.events: list[dict[str, Any]] = []
        self._event_n = 0
        self._holds = 0  # engines stopped because training is open, since this launcher started

    # ---- state ----------------------------------------------------------------------------

    def log(self, event: str, **detail: Any) -> None:
        self._event_n += 1
        line = {"n": self._event_n, "at_ms": self._now_ms(), "event": event, **detail}
        print("LAUNCHER " + json.dumps(line), flush=True)
        self.events.append(line)
        del self.events[:-HISTORY]

    @property
    def training_open(self) -> bool:
        return self.counter.memory.training_open

    def state(self) -> dict[str, Any]:
        """Read beside a running order, so the order of the reads matters: a wipe sets
        `wipe_failed`, then closes training, then logs its event. Read backwards, a failed wipe's
        event or closed training never shows without its failure."""
        engine = self._find_engine()
        kept = self.docker.inspect(self.engine_name + "-prev")
        events = self.events[-12:]
        training = "open" if self.training_open else "closed"
        wipe_failed = self.wipe_failed
        return {
            "launcher_id": self.counter.memory.launcher_id,
            "boot": self.boot,
            "seq": self.counter.memory.seq,
            "phase": self.phase,
            "training": training,
            "engine": _container_view(engine),
            "kept_release": _release(kept) if kept else None,
            "admin_list_version": version_of(self.counter.memory.admin_list),
            "engine_list_version": version_of(self.counter.memory.engine_list),
            "wipe_failed": wipe_failed,
            "events": events,
        }

    def check_allowed(self, kind: str, *, ends_job: bool = False) -> None:
        """D27 and step order, checked before an order is accepted. A close that ends its job for
        good is taken even when training is not open: the job must still never open again."""
        if kind in (ENGINE_RELEASE, ENGINE_RESTART) and self.training_open:
            raise RefusedError("training_open")
        if kind == TRAINING_OPEN and self.training_open:
            raise RefusedError("training_open")
        if kind == TRAINING_WIPE and self.training_open:
            raise RefusedError("training_open_now")
        if kind == TRAINING_CLOSE and not self.training_open and not ends_job:
            raise RefusedError("training_not_open")

    def run(self, order: dict[str, Any]) -> None:
        kind = order["kind"]
        self.phase = kind
        try:
            {
                ENGINE_RELEASE: self.engine_release,
                ENGINE_RESTART: self.engine_restart,
                TRAINING_OPEN: self.training_open_now,
                TRAINING_CLOSE: self.training_close_now,
                TRAINING_WIPE: self.training_wipe_now,
                ADMIN_LIST: self.list_taken,
                ENGINE_LIST: self.list_taken,
            }[kind](order)
        finally:
            self.phase = "idle"

    def list_taken(self, order: dict[str, Any]) -> None:
        """The list was stored with the order's seq; no container changes."""
        self.log("list_taken", kind=order["kind"], version=order["list"]["version"])

    # ---- engine -----------------------------------------------------------------------------

    def _find_engine(self) -> dict[str, Any] | None:
        """The engine container. A box whose kept engine an older launcher parked with the
        compose's labels can have `compose up` remove the serving engine and start the kept one
        under its `-prev` name: a running `-prev` with no engine beside it is the engine."""
        engine = self.docker.inspect(self.engine_name)
        if engine is not None:
            return engine
        kept = self.docker.inspect(self.engine_name + "-prev")
        if kept is None or kept["State"]["Status"] != "running":
            return None
        self.docker.rename(kept["Id"], self.engine_name)
        self.log(
            "engine_adopted", release_id=_release(kept), digest=digest_of(kept["Config"]["Image"])
        )
        return self.docker.inspect(self.engine_name)

    def _engine(self) -> dict[str, Any]:
        engine = self._find_engine()
        if engine is None:
            raise DockerError(f"no engine container {self.engine_name}")
        return engine

    def _probe(self, container: str) -> dict[str, Any] | None:
        try:
            code, out = self.docker.exec(container, ["python3", "-c", PROBE], PROBE_TIMEOUT_S)
        except DockerError:
            return None
        if code != 0:
            return None
        try:
            return dict(json.loads(out.strip().splitlines()[-1]))
        except (ValueError, IndexError):
            return None

    def _engine_model(self, container: str) -> str:
        """ "model", "none" or "unknown" (the check could not run: treat as a model, and wait)."""
        try:
            code, out = self.docker.exec(container, ["python3", "-c", MODEL_CHECK], PROBE_TIMEOUT_S)
        except DockerError:
            return "unknown"
        answer = out.strip().splitlines()[-1] if code == 0 and out.strip() else ""
        return answer if answer in ("model", "none") else "unknown"

    def wait_ready(self, container: str, timeout_s: float) -> tuple[bool, str]:
        """Until the engine answers a real request (the agent re-sends its start file), it
        exits, or the time is up."""
        deadline = self._monotonic() + timeout_s
        while True:
            attrs = self.docker.inspect(container)
            status = (attrs or {}).get("State", {}).get("Status")
            if status in (None, "exited", "dead"):
                return False, "engine_exited"
            if self._probe(container) is not None:
                return True, ""
            if self._monotonic() >= deadline:
                return False, "ready_timeout"
            self._sleep(PROBE_EVERY_S)

    def _prefetch(self, image_ref: str) -> bool:
        """True when the image had to be downloaded."""
        if self.docker.image(image_ref) is not None:
            return False
        started = self._monotonic()
        self.docker.pull(image_ref)
        self.log("image_pulled", digest=digest_of(image_ref), seconds=self._took(started))
        return True

    def _took(self, started: float) -> float:
        return round(self._monotonic() - started, 1)

    def engine_release(self, order: dict[str, Any]) -> None:
        release_id, image_ref = order["release_id"], order["image"]
        timeout = float(order.get("ready_timeout_s", self.ready_timeout_s))
        pulled = self._prefetch(
            image_ref
        )  # before the old engine stops: no download in the downtime
        current = self._engine()
        old_release = _release(current)
        swap_name = self.engine_name + "-swap"
        started = self._monotonic()
        self.log("swap_started", release_id=release_id, digest=digest_of(image_ref))
        self.docker.set_restart(current["Id"], "no")
        self.docker.stop(current["Id"], STOP_TIMEOUT_S)
        self.docker.remove(swap_name)
        self.docker.rename(current["Id"], swap_name)
        new_id = self._create_like(current, image_ref, self.engine_name, release_id)
        self.docker.start(new_id)
        self.log("engine_container_started", release_id=release_id, reused=not pulled)
        ok, why = self.wait_ready(new_id, timeout)
        if ok:
            self.docker.set_restart(new_id, "always")
            self._keep(current)
            self.docker.remove(current["Id"])
            self.log(
                "swap_serving",
                release_id=release_id,
                digest=digest_of(image_ref),
                kept_release=old_release,
                seconds=self._took(started),
            )
            return
        self.log("swap_failed", release_id=release_id, why=why, seconds=self._took(started))
        self.docker.stop(new_id, 10)
        self.docker.remove(new_id)
        self.docker.rename(current["Id"], self.engine_name)
        self.docker.start(current["Id"])
        back, why_back = self.wait_ready(current["Id"], self.ready_timeout_s)
        if back:
            self.docker.set_restart(current["Id"], "always")
            self.log(
                "rolled_back",
                release_id=release_id,
                running_release=old_release,
                digest=digest_of(current["Config"]["Image"]),
                seconds=self._took(started),
            )
        else:
            self.log("rollback_failed", release_id=release_id, why=why_back)

    def _keep(self, engine: dict[str, Any]) -> None:
        """Hold the replaced engine's image as `-prev`; the compose's own engine, when it leaves
        `-prev`, moves to `-base`. Neither is ever started nor carries a compose label, so
        `compose up` sees one engine (the serving one) and `image prune` keeps both images."""
        kept_name, base_name = self.engine_name + "-prev", self.engine_name + "-base"
        kept = self.docker.inspect(kept_name)
        if kept is not None:
            if _release(kept) == "compose" and self.docker.inspect(base_name) is None:
                self.docker.rename(kept["Id"], base_name)
            else:
                self.docker.remove(kept["Id"])
        labels = {
            key: value
            for key, value in (engine["Config"].get("Labels") or {}).items()
            if not key.startswith(COMPOSE_LABEL_PREFIX)
        }
        self.docker.create(
            kept_name,
            {
                "Image": engine["Config"]["Image"],
                "Labels": labels,
                "HostConfig": {"NetworkMode": "none", "RestartPolicy": {"Name": "no"}},
            },
        )

    def _create_like(
        self, current: dict[str, Any], image_ref: str, name: str, release_id: str
    ) -> str:
        old_image = self.docker.image(current["Image"]) or {}
        new_image = self.docker.image(image_ref) or {}
        body, extra = recreate_body(current, old_image, new_image, image_ref)
        body["Labels"][RELEASE_LABEL] = release_id
        body["HostConfig"]["RestartPolicy"] = {"Name": "no"}  # fix B: none until it answered
        new_id = self.docker.create(name, body)
        for network, aliases in extra.items():
            self.docker.connect(network, new_id, aliases)
        return new_id

    def engine_restart(self, order: dict[str, Any]) -> None:
        engine = self._engine()
        started = self._monotonic()
        self.docker.restart(engine["Id"], STOP_TIMEOUT_S)
        self.log("engine_container_started", release_id=_release(engine), reused=True)
        ok, why = self.wait_ready(engine["Id"], self.ready_timeout_s)
        self.log(
            "engine_restarted" if ok else "engine_restart_failed",
            seconds=self._took(started),
            why=why,
            by=order.get("by", "order"),
        )

    # ---- training ---------------------------------------------------------------------------

    def training_open_now(self, order: dict[str, Any]) -> None:
        self.counter.open_training()  # D27 holds from here, also across a launcher restart
        engine = self._engine()
        self.docker.set_restart(engine["Id"], "no")  # stays stopped across a host reboot
        self.docker.stop(engine["Id"], STOP_TIMEOUT_S)
        training = self.docker.inspect(self.training_name)
        if training is None:
            raise DockerError(f"no training container {self.training_name}")
        if training["State"]["Status"] != "running":
            self.docker.start(training["Id"])
        self.log("training_opened")

    def training_close_now(self, order: dict[str, Any]) -> None:
        if not self.training_open:
            self.log("training_job_ended", job_id=order["job_id"])
            return
        # A hand-signed close names no job.
        self._wipe_training(order.get("job_id", ""))
        if self.training_open:
            return  # D27: the engine never runs beside users who may still be inside
        engine = self._engine()
        started = self._monotonic()
        self.docker.start(engine["Id"])
        self.log("engine_container_started", release_id=_release(engine), reused=True)
        if self._engine_model(engine["Id"]) == "none":
            # F10: an emptied box's engine never answers; the next window must not wait for it.
            self.docker.set_restart(engine["Id"], "always")
            self.log("engine_back", seconds=self._took(started), why="", model="none")
            return
        ok, why = self.wait_ready(engine["Id"], self.ready_timeout_s)
        if ok:
            self.docker.set_restart(engine["Id"], "always")
        self.log(
            "engine_back" if ok else "engine_back_failed", seconds=self._took(started), why=why
        )

    def training_wipe_now(self, order: dict[str, Any]) -> None:
        """Wipes even with no failure on record: that wipe may have failed on a release that kept
        none, or its report was lost. `again` tells the agent that no engine start follows."""
        failed = self.wipe_failed or {"job_id": ""}
        self._wipe_training(failed["job_id"], again=True)

    def _wipe_training(self, job_id: str, **detail: Any) -> None:
        """A new training container on an emptied scratch volume, and how that went. A wipe that
        breaks anywhere counts as failed with an unknown number of files left. Training stays open
        only when it broke before the old container was gone: its users may still be inside."""
        unknown = {"job_id": job_id, "scratch_files": UNKNOWN_FILES}
        are_users_gone = False
        try:
            self.counter.wipe_started(unknown)
            training = self.docker.inspect(self.training_name)
            spec = self._keep_training_spec(training)
            if training is not None:
                self.docker.stop(training["Id"], 10)
                self.docker.remove(training["Id"])  # ends every process the users left (D26)
            are_users_gone = True
            files = self._empty_scratch()
            self._create_training(spec)
            self._settle_wipe({"job_id": job_id, "scratch_files": files} if files else None)
            self.docker.remove(self.training_spec_name)
        except Exception as error:  # whatever broke, the wipe is not proven
            log.exception("training_wipe_broke")
            files, detail["why"] = UNKNOWN_FILES, str(error)[:300]
            self.wipe_failed = unknown
            if are_users_gone:
                with contextlib.suppress(DockerError):  # the mark written first still stands
                    self._settle_wipe(unknown)
            if self.training_open:
                detail["still_open"] = True
        event = "training_closed" if files == 0 else "training_wipe_failed"
        self.log(event, scratch_files=files, **detail)

    def _settle_wipe(self, failure: dict[str, Any] | None) -> None:
        """The result shows before training reads closed: state() reads them the other way round."""
        self.wipe_failed = failure
        self.counter.close_training(failure)

    def _keep_training_spec(self, training: dict[str, Any] | None) -> dict[str, Any]:
        """How to make the training container, kept in a never-started container (which also keeps
        its image) until the new one runs. A wipe cut off in between left only that, or a new
        container that never started."""
        kept = self.docker.inspect(self.training_spec_name)
        if training is None or (kept is not None and training["State"]["Status"] == "created"):
            if kept is None:
                raise DockerError(f"no training container {self.training_name}")
            return dict(json.loads(kept["Config"]["Labels"][TRAINING_SPEC_LABEL]))
        image = self.docker.image(training["Image"]) or {}
        body, networks = recreate_body(training, image, image, training["Config"]["Image"])
        body["HostConfig"]["RestartPolicy"] = {"Name": "always"}
        spec = {"body": body, "networks": networks}
        self.docker.remove(self.training_spec_name)
        self.docker.create(
            self.training_spec_name,
            {
                "Image": body["Image"],
                "Entrypoint": ["true"],
                "Labels": {TRAINING_SPEC_LABEL: json.dumps(spec)},
                "HostConfig": {"NetworkMode": "none"},
            },
        )
        return spec

    def _create_training(self, spec: dict[str, Any]) -> None:
        fresh = self.docker.create(self.training_name, spec["body"])
        for network, aliases in spec["networks"].items():
            self.docker.connect(network, fresh, aliases)
        self.docker.start(fresh)

    def _empty_scratch(self) -> int:
        """A new scratch volume, and how many files it holds."""
        self.docker.remove(self.scratch_check_name)  # one a crash left would hold the volume
        self.docker.remove_volume(self.scratch_volume)
        self.docker.create_volume(
            self.scratch_volume,
            {
                "com.docker.compose.project": self.project,
                "com.docker.compose.volume": self.scratch_volume_short,
            },
        )
        return self._scratch_files()

    def _scratch_files(self) -> int:
        """How many entries the fresh scratch volume holds, read by a throw-away container from
        the launcher's own image: no network, read-only, no capabilities."""
        code, out = self.docker.run_once(
            self.scratch_check_name,
            {
                "Image": self.self_image,
                "Entrypoint": ["python3", "-c", SCRATCH_COUNT],
                "User": "10001",
                "HostConfig": {
                    "Binds": [f"{self.scratch_volume}:/scratch:ro"],
                    "NetworkMode": "none",
                    "ReadonlyRootfs": True,
                    "CapDrop": ["ALL"],
                    "SecurityOpt": ["no-new-privileges:true"],
                },
            },
            SCRATCH_CHECK_TIMEOUT_S,
        )
        try:
            return int(out.strip()) if code == 0 else UNKNOWN_FILES
        except ValueError:
            return UNKNOWN_FILES

    # ---- start-up ---------------------------------------------------------------------------

    def recover(self) -> None:
        """After the launcher (or the host) restarted: a closed box's engine runs again, an open
        training keeps it stopped, and stops it if the boot started it (fix C: the agent then
        re-sends start and the platform's ready check sees a real answer)."""
        self._undo_cut_off_swap()
        engine = self._find_engine()
        status = (engine or {}).get("State", {}).get("Status")
        self.log(
            "launcher_up",
            launcher_id=self.counter.memory.launcher_id,
            seq=self.counter.memory.seq,
            training="open" if self.training_open else "closed",
            engine=status,
            release_id=_release(engine) if engine else None,
        )
        if engine and not self.training_open and status in ("exited", "created"):
            self.docker.start(engine["Id"])
            self.docker.set_restart(engine["Id"], "always")
            self.log("engine_container_started", release_id=_release(engine), reused=True)
        self.hold_engine_for_training()
        self._finish_cut_off_wipe()

    def _finish_cut_off_wipe(self) -> None:
        """A wipe stopped mid-way by a launcher or host restart (or one that broke) leaves its
        spec: the training container comes back, so that a wipe can be ordered again. Nothing
        proves the scratch clean, so that wipe is said to have failed."""
        if self.docker.inspect(self.training_spec_name) is None:
            return
        try:
            training = self.docker.inspect(self.training_name)
            if training is None or training["State"]["Status"] == "created":
                spec = self._keep_training_spec(training)
                self.docker.remove(self.training_name)
                self._create_training(spec)
            elif training["State"]["Status"] != "running":
                self.docker.start(training["Id"])
            self.docker.remove(self.training_spec_name)
        except DockerError as error:  # the next wipe tries again from the same spec
            self.log("training_restore_failed", why=str(error)[:300])
        if (self.wipe_failed or {}).get("scratch_files") == UNKNOWN_FILES:
            how = {"still_open": True} if self.training_open else {"again": True}
            self.log("training_wipe_failed", scratch_files=UNKNOWN_FILES, why="wipe_cut_off", **how)

    def hold_engine_for_training(self) -> bool:
        """While training is open the engine stays stopped (D23), whoever started it: dstack's
        boot `docker compose up` may run after recover() and start it again. Called at start-up,
        on every engine start event and on a short re-check. True when it stopped the engine."""
        if not self.training_open:
            return False
        engine = self._find_engine()
        if engine is None or engine["State"]["Status"] != "running":
            return False
        self.docker.set_restart(engine["Id"], "no")
        self.docker.stop(engine["Id"], HOLD_STOP_TIMEOUT_S)
        self._holds += 1
        self.log("engine_held_for_training", release_id=_release(engine), count=self._holds)
        return True

    def _undo_cut_off_swap(self) -> None:
        """A swap stopped mid-way by a launcher or host restart leaves the old engine parked as
        `-swap`. The new engine never answered a real request, so it goes and the old one comes
        back (fix B: nothing unproven gets restart `always`)."""
        parked = self.docker.inspect(self.engine_name + "-swap")
        if parked is None:
            return
        unproven = self.docker.inspect(self.engine_name)
        if unproven is not None:
            self.docker.remove(unproven["Id"])
        self.docker.rename(parked["Id"], self.engine_name)
        self.log(
            "rolled_back",
            release_id=_release(unproven) if unproven else None,
            running_release=_release(parked),
            digest=digest_of(parked["Config"]["Image"]),
            why="swap_cut_off",
        )


def _release(attrs: dict[str, Any] | None) -> str:
    return str(((attrs or {}).get("Config") or {}).get("Labels", {}).get(RELEASE_LABEL, "compose"))


def _container_view(attrs: dict[str, Any] | None) -> dict[str, Any] | None:
    if attrs is None:
        return None
    return {
        "container_id": attrs["Id"],
        "status": attrs["State"]["Status"],
        "started_at": attrs["State"].get("StartedAt", ""),
        "started_epoch": started_epoch(attrs["State"].get("StartedAt", "")),
        "release_id": _release(attrs),
        "digest": digest_of(attrs["Config"]["Image"]),
    }


def started_epoch(started_at: str) -> float | None:
    """Docker's RFC 3339 start time (nanoseconds, Z) as Unix seconds; None before any start."""
    if not started_at or started_at.startswith("0001-"):
        return None
    head, _, fraction = started_at.rstrip("Z").partition(".")
    try:
        whole = datetime.fromisoformat(head + "+00:00").timestamp()
    except ValueError:
        return None
    return whole + (float("0." + fraction) if fraction.isdigit() else 0.0)
