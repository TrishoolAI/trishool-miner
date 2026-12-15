"""What the box does with a well-formed, correctly signed training access message
(box_protocol_v1.md "Training access", training_rev 2): which allow-list and host certificate it
keeps, and when it refuses a training session. Fails closed: anything unexpected is ignored, and a
training session opens only while the job is open and its allow-list has arrived.

The training job itself (target_gen and step) is set by the training order's handler; until that
is built nothing calls set_job, so every training session is refused."""

from __future__ import annotations

from typing import Any

from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.serialization import ssh

OPEN_STEPS = frozenset({"access_open", "in_use"})


class TrainingAccess:
    def __init__(self, session_key: str) -> None:
        self._session_key = session_key
        self._job_gen: int | None = None
        self._step = ""
        self._list_seq: int | None = None
        self.allowed_keys: dict[str, dict[str, str]] = {}
        self._host_key: str | None = None
        self.host_cert: str | None = None

    @property
    def job_gen(self) -> int | None:
        return self._job_gen

    @staticmethod
    def wants_training(ssh_open: dict[str, Any]) -> bool:
        return ssh_open.get("to", "ops") == "training"

    def set_job(self, target_gen: int, step: str) -> None:
        if target_gen != self._job_gen:
            self.clear_job()
            self._job_gen = target_gen
        self._step = step

    def clear_job(self) -> None:
        self._job_gen, self._step, self._list_seq = None, "", None
        self.allowed_keys, self._host_key, self.host_cert = {}, None, None

    def open_refusal(self) -> str | None:
        """The ssh_close reason for an `ssh_open {to: training}` now, or None to open it."""
        if self._job_gen is None or self._step not in OPEN_STEPS:
            return "training_closed"
        if self._list_seq is None:
            return "no_access_list"
        return None

    def take_keys(self, body: dict[str, Any]) -> str | None:
        """Replace the allow-list with this one; else the reason it is ignored."""
        why = self._for_this_job(body)
        if why is None and self._list_seq is not None and body["list_seq"] <= self._list_seq:
            why = "old_list_seq"
        if why is None:
            self._list_seq = body["list_seq"]
            self.allowed_keys = dict(body["keys"])
        return why

    def host_key_sent(self, target_gen: int, host_key: str) -> None:
        if target_gen == self._job_gen:
            self._host_key, self.host_cert = host_key, None

    def take_cert(self, body: dict[str, Any]) -> str | None:
        """Keep this host certificate; else the reason it is ignored."""
        why = self._for_this_job(body)
        if why is None and self._host_key is None:
            why = "no_host_key"
        if why is None:
            why = self._cert_problem(body["cert"])
        if why is None:
            self.host_cert = body["cert"]
        return why

    def _for_this_job(self, body: dict[str, Any]) -> str | None:
        if body["to"] != self._session_key:
            return "not_this_box"
        if self._job_gen is None:
            return "no_training_job"
        if body["target_gen"] != self._job_gen:
            return "other_target_gen"
        return None

    def _cert_problem(self, text: str) -> str | None:
        try:
            cert = ssh.load_ssh_public_identity(text.encode())
        except (ValueError, UnsupportedAlgorithm):
            return "not_a_host_cert"
        if not isinstance(cert, ssh.SSHCertificate) or cert.type != ssh.SSHCertificateType.HOST:
            return "not_a_host_cert"
        certified = cert.public_key().public_bytes(
            serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
        )
        if certified.decode() != self._host_key:
            return "cert_key_mismatch"
        return None
