"""Training access messages (box_protocol_v1.md "Training access", training_rev 2, and "Training
flow control", training_rev 3): the shapes of `ssh_open.to`, `training_keys`, `training_host_key`,
`training_host_cert` and `ssh_window`.

Only shape here, the same checks the hub runs: a frame that fails one is refused before its
signature is checked. What the box does with a good frame is agent/ssh/training_access.py."""

import base64
import binascii
import hashlib
import re
from typing import Any

from trishool_miner.protocol.errors import ProtocolError

TRAINING_REV = 2
SSH_OPEN_TO = frozenset({"ops", "training"})
KEY_TYPES = frozenset({"ssh-ed25519", "ecdsa-sha2-nistp256", "ssh-rsa"})
HOST_KEY_TYPE = "ssh-ed25519"
HOST_CERT_TYPE = "ssh-ed25519-cert-v01@openssh.com"
MAX_KEYS = 64
MAX_KEY_TEXT = 2048
MAX_CERT_TEXT = 8192
# training_rev 3: a training session starts with this much box-to-laptop credit; each
# ssh_window adds 1 to MAX_WINDOW_GRANT bytes.
WINDOW_INITIAL = 4 << 20
MAX_WINDOW_GRANT = 64 << 20
# What a box that keeps the credit rule declares as `hello.declared.training`.
WINDOW_LEVEL = 3

_FINGERPRINT = re.compile(r"^SHA256:[A-Za-z0-9+/]{43}\Z")
_PERSON = re.compile(r"^[A-Za-z0-9_-]{1,64}\Z")
_KEY_TEXT = re.compile(r"^([a-z0-9@.-]+) ([A-Za-z0-9+/]+={0,2})\Z")


def check(message_type: str, body: dict[str, Any]) -> None:
    """Raise bad_field when a training message's fields break their shape."""
    if message_type == "ssh_open":
        if "to" in body and body["to"] not in SSH_OPEN_TO:
            raise ProtocolError("bad_field", "to")
        return
    if message_type == "ssh_window":
        if not 1 <= body["bytes"] <= MAX_WINDOW_GRANT:
            raise ProtocolError("bad_field", "bytes")
        return
    if body["target_gen"] < 1:
        raise ProtocolError("bad_field", "target_gen")
    if message_type == "training_keys":
        if body["list_seq"] < 1:
            raise ProtocolError("bad_field", "list_seq")
        if not keys_ok(body["keys"]):
            raise ProtocolError("bad_field", "keys")
    elif message_type == "training_host_key":
        if key_blob(body["host_key"], {HOST_KEY_TYPE}, MAX_KEY_TEXT) is None:
            raise ProtocolError("bad_field", "host_key")
    elif (
        message_type == "training_host_cert"
        and key_blob(body["cert"], {HOST_CERT_TYPE}, MAX_CERT_TEXT) is None
    ):
        raise ProtocolError("bad_field", "cert")


def keys_ok(keys: dict[str, Any]) -> bool:
    if len(keys) > MAX_KEYS:
        return False
    for fingerprint, entry in keys.items():
        if not _FINGERPRINT.fullmatch(fingerprint):
            return False
        if not isinstance(entry, dict) or set(entry) != {"key", "person"}:
            return False
        if not isinstance(entry["person"], str) or not _PERSON.fullmatch(entry["person"]):
            return False
        blob = key_blob(entry["key"], KEY_TYPES, MAX_KEY_TEXT)
        if blob is None or ssh_fingerprint(blob) != fingerprint:
            return False
    return True


def key_blob(text: Any, types: set[str] | frozenset[str], limit: int) -> bytes | None:
    """The binary form of `<type> <base64>` when the type is allowed and the binary form names
    the same type; None for anything else (options, comments, bad base64, a lying type)."""
    if not isinstance(text, str) or len(text) > limit:
        return None
    match = _KEY_TEXT.fullmatch(text)
    if match is None or match.group(1) not in types:
        return None
    try:
        blob = base64.b64decode(match.group(2), validate=True)
    except (binascii.Error, ValueError):
        return None
    if len(blob) < 4:
        return None
    size = int.from_bytes(blob[:4], "big")
    if blob[4 : 4 + size] != match.group(1).encode():
        return None
    return blob


def ssh_fingerprint(blob: bytes) -> str:
    """OpenSSH's SHA-256 fingerprint of a key's binary form."""
    return "SHA256:" + base64.b64encode(hashlib.sha256(blob).digest()).decode().rstrip("=")
