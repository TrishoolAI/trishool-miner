"""The files the training sshd reads (training design §5.3, §6.1): the allow-list as its
authorized_keys, and the job's host key and certificate. The agent writes them into a folder the
training container mounts read-only; every write replaces a file whole, so sshd never reads half."""

from pathlib import Path

from cryptography.hazmat.primitives import serialization

from tests.unit.box_state_overlay import box_state
from trishool_miner.agent.ssh.training_files import KEY_OPTIONS, TrainingFiles

REV2 = box_state()["training"]["rev2"]
KEYS = REV2["ssh_public_keys"]


def _entry(name: str) -> dict[str, str]:
    return {"key": KEYS[name], "person": name}


def test_the_allow_list_becomes_authorized_keys_with_restrictions(tmp_path: Path) -> None:
    files = TrainingFiles(tmp_path)

    files.write_keys({"SHA256:a": _entry("ada"), "SHA256:b": _entry("bo")})

    lines = (tmp_path / "authorized_keys").read_text().splitlines()
    assert lines == [f"{KEY_OPTIONS} {KEYS['ada']}", f"{KEY_OPTIONS} {KEYS['bo']}"]


def test_the_restrictions_allow_a_terminal_and_local_forwards_only() -> None:
    assert KEY_OPTIONS == "restrict,pty,port-forwarding"


def test_an_empty_allow_list_lets_nobody_in(tmp_path: Path) -> None:
    files = TrainingFiles(tmp_path)
    files.write_keys({"SHA256:a": _entry("ada")})

    files.write_keys({})

    assert (tmp_path / "authorized_keys").read_text() == ""


def test_a_new_host_key_is_written_and_its_public_half_returned(tmp_path: Path) -> None:
    files = TrainingFiles(tmp_path)

    public = files.new_host_key()

    private = serialization.load_ssh_private_key(
        (tmp_path / "ssh_host_ed25519_key").read_bytes(), password=None
    )
    derived = private.public_key().public_bytes(
        serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
    )
    assert public.startswith("ssh-ed25519 ") and public == derived.decode()
    assert (tmp_path / "ssh_host_ed25519_key.pub").read_text().strip() == public


def test_each_job_gets_a_different_host_key(tmp_path: Path) -> None:
    files = TrainingFiles(tmp_path)

    first = files.new_host_key()
    second = files.new_host_key()

    assert first != second


def test_a_new_host_key_removes_the_old_certificate(tmp_path: Path) -> None:
    files = TrainingFiles(tmp_path)
    files.new_host_key()
    files.write_cert("ssh-ed25519-cert-v01@openssh.com AAAA")

    files.new_host_key()

    assert not (tmp_path / "ssh_host_ed25519_key-cert.pub").exists()


def test_the_certificate_is_written_beside_the_host_key(tmp_path: Path) -> None:
    files = TrainingFiles(tmp_path)
    files.new_host_key()

    files.write_cert(REV2["certs"]["cert"])

    assert (tmp_path / "ssh_host_ed25519_key-cert.pub").read_text() == REV2["certs"]["cert"] + "\n"


def test_clearing_removes_every_file(tmp_path: Path) -> None:
    files = TrainingFiles(tmp_path)
    files.new_host_key()
    files.write_cert(REV2["certs"]["cert"])
    files.write_keys({"SHA256:a": _entry("ada")})

    files.clear()

    assert sorted(path.name for path in tmp_path.iterdir()) == []


def test_files_are_readable_by_the_training_user(tmp_path: Path) -> None:
    """sshd runs as the training user, not the agent's; the folder is read-only to it."""
    files = TrainingFiles(tmp_path)

    files.new_host_key()
    files.write_keys({})

    modes = {path.name: path.stat().st_mode & 0o777 for path in tmp_path.iterdir()}
    assert set(modes.values()) == {0o644}
