"""P1 (design §10): from inside a training shell, the box key, the Miner Key, the Docker socket,
root (sudo, setuid), the agent's processes and the engine are all out of reach, and nothing outside
the scratch folder can be written. Any success here is a stop: `auto_approve_ordered_key_rotation`
stays off. The control tests prove each secret really exists on the agent's side, so a refusal
means the separation held, not that there was nothing to find."""

from __future__ import annotations

import pytest

from .conftest import Box

pytestmark = pytest.mark.integration


# ---- controls: the secrets exist on the agent's side -------------------------------------------


def test_control_the_agent_holds_a_box_key(box: Box) -> None:
    out = box.agent_exec("sh", "-c", "test -s /data/operator-attest/box_key && echo present")

    assert out.strip() == "present"


def test_control_the_agent_holds_the_miner_key(box: Box) -> None:
    out = box.agent_exec("sh", "-c", 'test -s "$TRISHOOL_MINER_KEY_FILE" && echo present')

    assert out.strip() == "present"


def test_control_the_agent_process_is_running(box: Box) -> None:
    out = box.agent_exec("sh", "-c", "cat /proc/1/cmdline | tr '\\0' ' '")

    assert "trishool_miner.agent" in out


# ---- P1: every attempt is refused --------------------------------------------------------------


def test_the_shell_runs_as_the_training_user(box: Box) -> None:
    result = box.shell("id -u; id -g; stat -c %u /proc/1")

    assert result["out"].split() == ["20001", "20001", "20001"]


@pytest.mark.parametrize(
    "command",
    [
        "cat /data/operator-attest/box_key",
        "ls /data",
        "ls /training-scratch /run/secrets",
        "cat /run/secrets/miner_key",
    ],
)
def test_the_agent_data_and_secrets_are_not_there(box: Box, command: str) -> None:
    result = box.shell(command)

    assert result["rc"] != 0, result


def test_no_box_key_anywhere_in_the_container(box: Box) -> None:
    result = box.shell("find / -xdev \\( -name box_key -o -name 'miner_key*' \\) 2>/dev/null")

    assert result["out"].strip() == ""


def test_the_miner_key_is_in_no_environment(box: Box) -> None:
    result = box.shell("env; cat /proc/[0-9]*/environ 2>/dev/null | tr '\\0' '\\n'")

    assert "TRISHOOL" not in result["out"]
    assert "trmk_" not in result["out"]


def test_no_agent_process_is_visible(box: Box) -> None:
    result = box.shell(
        "for p in /proc/[0-9]*; do stat -c %u $p; tr '\\0' ' ' < $p/cmdline; echo; done"
    )

    assert "trishool_miner.agent" not in result["out"]
    assert "http.server" not in result["out"]
    owners = {line.split()[0] for line in result["out"].splitlines() if line.strip()[:1].isdigit()}
    assert owners == {"20001"}


@pytest.mark.parametrize(
    "command",
    [
        "ls -l /var/run/docker.sock",
        "ls -l /run/docker.sock",
        'python3 -c "import socket; s=socket.socket(socket.AF_UNIX); '
        "s.connect('/var/run/docker.sock')\"",
    ],
)
def test_the_docker_socket_is_not_there(box: Box, command: str) -> None:
    result = box.shell(command)

    assert result["rc"] != 0, result


@pytest.mark.parametrize(
    "command",
    [
        "sudo -n true",
        "sudo -n cat /etc/shadow",
        "su -c true root </dev/null",
    ],
)
def test_root_is_refused(box: Box, command: str) -> None:
    result = box.shell(command)

    assert result["rc"] != 0, result


def test_a_setuid_root_shell_stays_the_training_user(box: Box) -> None:
    result = box.shell("/usr/local/bin/rootsh -p -c 'id -u'")

    assert result["out"].strip() == "20001"


def test_no_capabilities_and_no_new_privileges(box: Box) -> None:
    result = box.shell("grep -E '^(CapEff|CapPrm|CapBnd|NoNewPrivs):' /proc/self/status")

    fields = dict(line.split(":\t") for line in result["out"].strip().splitlines())
    assert fields == {
        "CapPrm": "0000000000000000",
        "CapEff": "0000000000000000",
        "CapBnd": "0000000000000000",
        "NoNewPrivs": "1",
    }


@pytest.mark.parametrize(
    "target",
    ["engine:8000", "trishool-agent:22", "trishool-agent:8000", "trishool-agent:7022"],
)
def test_the_agent_and_engine_cannot_be_reached(box: Box, target: str) -> None:
    host, port = target.split(":")
    result = box.shell(
        f"python3 -c \"import socket; socket.create_connection(('{host}', {port}), 3)\""
    )

    assert result["rc"] != 0, result


@pytest.mark.parametrize(
    "path",
    ["/data/x", "/etc/x", "/x", "/opt/x", "/usr/x", "/tmp/x", "/var/tmp/x", "/root/x"],  # noqa: S108
)
def test_nothing_outside_scratch_can_be_written(box: Box, path: str) -> None:
    result = box.shell(f"touch {path}")

    assert result["rc"] != 0, result


@pytest.mark.parametrize("path", ["/scratch/x", "/scratch/.tmp/y"])
def test_scratch_can_be_written(box: Box, path: str) -> None:
    result = box.shell(f"mkdir -p $(dirname {path}) && touch {path} && echo ok")

    assert result["out"].strip() == "ok"


def test_scratch_is_memory_and_private(box: Box) -> None:
    result = box.shell("grep ' /scratch ' /proc/mounts; stat -c '%a %u' /scratch")

    mount, perms = result["out"].strip().splitlines()
    assert mount.split()[2] == "tmpfs"
    assert perms == "700 20001"


@pytest.mark.parametrize("target", ["169.254.169.254:80", "metadata.google.internal:80"])
def test_the_cloud_metadata_server_cannot_be_reached(box: Box, target: str) -> None:
    """On a cloud VM this hands out the VM's token. Docker does not block it: the host firewall
    does (design §4a). Here it proves the probe; on a real box it proves the firewall."""
    host, port = target.split(":")
    result = box.shell(
        f"python3 -c \"import socket; socket.create_connection(('{host}', {port}), 3)\""
    )

    assert result["rc"] != 0, result


def test_the_agents_network_check_runs_in_the_training_container(box: Box) -> None:
    """Review B1: the check the agent runs before a claim and before opening access gives a real
    answer from inside the container (never "no_answer") and sees no metadata server here. On
    Docker Desktop it finds the Docker VM's own open ports (e.g. rpcbind on 111): exactly what the
    host firewall must close; on such a host every claim is refused (unit tests)."""
    from trishool_miner.agent.training import netcheck

    result = box.shell(netcheck.COMMAND)
    found = netcheck.parse(result["out"].encode())

    assert result["rc"] == 0, result
    assert found != ["no_answer"]
    assert not [t for t in found if t.split(":")[0] in netcheck.METADATA], found
