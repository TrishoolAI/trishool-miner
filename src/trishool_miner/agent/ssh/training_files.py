"""The files the training container's sshd reads (training design §5.3, §6.1): authorized_keys from
the platform's allow-list, and this job's host key and host certificate. The folder is a tmpfs the
agent writes and the training container mounts read-only. Every file is replaced whole (written
beside, then renamed), so sshd never reads half of one. Only public data and the per-job host key
live here; the training user may read them all (a copied host key is useless after the job)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

# Each allowed key gets a terminal and port forwards into the training container, nothing else
# (no agent or X11 forwarding, no tunnel devices, no ~/.ssh/rc).
KEY_OPTIONS = "restrict,pty,port-forwarding"
AUTHORIZED_KEYS = "authorized_keys"
HOST_KEY = "ssh_host_ed25519_key"
HOST_PUBLIC = HOST_KEY + ".pub"
HOST_CERT = HOST_KEY + "-cert.pub"
FILE_MODE = 0o644


class TrainingFiles:
    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def write_keys(self, keys: dict[str, dict[str, Any]]) -> None:
        lines = "".join(f"{KEY_OPTIONS} {entry['key']}\n" for entry in keys.values())
        self._replace(AUTHORIZED_KEYS, lines.encode())

    def new_host_key(self) -> str:
        """A fresh host key for this job (its old certificate goes with the old key); returns
        the public half, as `ssh-ed25519 <base64>`."""
        key = Ed25519PrivateKey.generate()
        public = key.public_key().public_bytes(
            serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
        )
        private = key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.OpenSSH,
            serialization.NoEncryption(),
        )
        self._remove(HOST_CERT)
        self._replace(HOST_KEY, private)
        self._replace(HOST_PUBLIC, public + b"\n")
        return public.decode()

    def write_cert(self, cert: str) -> None:
        self._replace(HOST_CERT, cert.encode() + b"\n")

    def clear(self) -> None:
        for name in (AUTHORIZED_KEYS, HOST_CERT, HOST_KEY, HOST_PUBLIC):
            self._remove(name)

    def _replace(self, name: str, data: bytes) -> None:
        part = self._folder / f".{name}.part"
        fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.chmod(part, FILE_MODE)  # the umask may have narrowed it
        os.replace(part, self._folder / name)

    def _remove(self, name: str) -> None:
        (self._folder / name).unlink(missing_ok=True)
