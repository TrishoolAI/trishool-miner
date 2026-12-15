"""Start the launcher: read its settings from the environment, remember where it left off, bring
a stopped engine back if training is closed, keep it stopped while training is open, then serve
the API on launcher_net. On a sealed
(dstack) box the compose names no project: dstack picks it (and records it in
/run/dstack/app-compose-runtime.json), and Compose labels every container it creates with it, so
the launcher reads its own container's label."""

import os
import socket
import threading
from collections.abc import Mapping
from typing import Any

from trishool_miner.launcher.box import Launcher
from trishool_miner.launcher.counter import Counter
from trishool_miner.launcher.docker_api import DockerApi
from trishool_miner.launcher.hold_watch import watch_hold
from trishool_miner.launcher.known_test_keys import trusted_order_keys
from trishool_miner.launcher.server import Api, serve

PORT = 8080
PROJECT_LABEL = "com.docker.compose.project"


def project_name(environ: Mapping[str, str], me: Mapping[str, Any]) -> str:
    """The compose project: named in the environment on an operator box, else its own label."""
    labels = (me.get("Config") or {}).get("Labels") or {}
    project = environ.get("TRISHOOL_LAUNCHER_PROJECT") or labels.get(PROJECT_LABEL) or ""
    if not project:
        raise SystemExit("launcher: no compose project (environment or own container label)")
    return project


def main() -> None:
    # Fail at start, not at the first order: a bad list, or one with a key anyone can sign with.
    public_keys = trusted_order_keys(os.environ["TRISHOOL_LAUNCHER_ORDER_PUBKEY"])
    docker = DockerApi()
    me = docker.inspect(socket.gethostname())
    if me is None:
        raise SystemExit("launcher: cannot find its own container")
    project = project_name(os.environ, me)
    self_image = me["Config"]["Image"]
    launcher = Launcher(docker, Counter(docker, project, self_image), project, self_image)
    launcher.recover()
    # recover() holds the engine once; dstack's boot `compose up` may start it later (D23).
    threading.Thread(target=watch_hold, args=(launcher, docker), daemon=True).start()
    serve(Api(launcher, public_keys), PORT)


if __name__ == "__main__":
    main()
