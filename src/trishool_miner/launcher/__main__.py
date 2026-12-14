"""Start the launcher: read its settings from the environment, remember where it left off, bring
a stopped engine back if training is closed, then serve the API on launcher_net."""

import os
import socket

from trishool_miner.launcher.box import Launcher
from trishool_miner.launcher.counter import Counter
from trishool_miner.launcher.docker_api import DockerApi
from trishool_miner.launcher.server import Api, serve
from trishool_miner.protocol import signing

PORT = 8080


def main() -> None:
    public_key = os.environ["TRISHOOL_LAUNCHER_ORDER_PUBKEY"]
    signing.load_public_key(public_key)  # fail at start, not at the first order
    project = os.environ["TRISHOOL_LAUNCHER_PROJECT"]
    docker = DockerApi()
    me = docker.inspect(socket.gethostname())
    if me is None:
        raise SystemExit("launcher: cannot find its own container")
    self_image = me["Config"]["Image"]
    launcher = Launcher(docker, Counter(docker, project, self_image), project, self_image)
    launcher.recover()
    serve(Api(launcher, public_key), PORT)


if __name__ == "__main__":
    main()
