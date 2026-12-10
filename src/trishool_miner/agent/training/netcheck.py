"""The training network check (review B1): run inside the training container, before any user is
let in, it tries cloud metadata and the host (the container's default gateway) on the ports that
matter. Anything that answers refuses the claim or the opening. Docker cannot block these inside
the compose; the host firewall does, and this proves it per job.

The check runs where no user has been since the last reboot (claim) or where the user may have
been (re-open after close): a lying relay can only make the box refuse, never let a user in
early, because the agent decides and an empty or garbled answer counts as open.
"""

from __future__ import annotations

import json

from trishool_miner.agent.training import relay_client

TIMEOUT_S = 30.0
METADATA = ("169.254.169.254", "metadata.google.internal", "metadata")
HOST_PORTS = (22, 80, 443, 2375, 2376, 10250)
MARK = "trishool-netcheck:"

# Python 3 is in the training image (vLLM). No user input reaches this text.
COMMAND = (
    "python3 - <<'PY'\n"
    "import json, socket, struct\n"
    "def gateway():\n"
    "    for line in open('/proc/net/route').read().splitlines()[1:]:\n"
    "        f = line.split()\n"
    "        if f[1] == '00000000':\n"
    "            return socket.inet_ntoa(struct.pack('<L', int(f[2], 16)))\n"
    f"targets = [(h, 80) for h in {list(METADATA)!r}]\n"
    "gw = gateway()\n"
    f"targets += [(gw, p) for p in {list(HOST_PORTS)!r}] if gw else []\n"
    "open_ = []\n"
    "for host, port in targets:\n"
    "    try:\n"
    "        socket.create_connection((host, port), 2).close()\n"
    "        open_.append(f'{host}:{port}')\n"
    "    except OSError:\n"
    "        pass\n"
    f"print({MARK!r} + json.dumps(open_))\n"
    "PY"
)


def parse(output: bytes) -> list[str]:
    """The reachable targets; a missing or garbled answer is one entry (counts as open)."""
    for line in output.decode(errors="replace").splitlines():
        if line.startswith(MARK):
            try:
                found = json.loads(line[len(MARK) :])
            except ValueError:
                break
            if isinstance(found, list) and all(isinstance(t, str) for t in found):
                return found
            break
    return ["no_answer"]


async def reachable(relay: str) -> list[str]:
    status, out, _ = await relay_client.run_command(relay, COMMAND, TIMEOUT_S)
    found = parse(out)
    return found if status == 0 else [*found, f"status_{status}"]
