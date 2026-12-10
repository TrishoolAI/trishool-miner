"""The operator-attested box key (TRISHOOL_TEE_MODE=operator only): one Ed25519 key per box, made on
first start and kept on the data disk. It signs the box's operator-attestation statements. It is
never logged, sent, copied or put in repr. A key file that is unreadable, the wrong size or
readable by others stops the agent: the box never makes a second key over a bad one.

After a training job (design §4a/§4b) the agent makes the NEXT key beside it (`box_key.next`) and
hands it over signed by the current one. It is swapped in only once the platform acknowledged the
hand-over (`box_key.next.ack`, written on its signed `reboot` order) AND the host really rebooted
(a new boot id): an agent restart is not a reboot, the user's container may still run. A next key
never acknowledged is deleted at start. The training user's container never mounts this folder."""

from __future__ import annotations

import contextlib
import json
import os
import stat
from pathlib import Path
from typing import Any, Literal, NoReturn

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.agent.config import ConfigError
from trishool_miner.protocol import signing, training

KEY_DIR = "operator-attest"
KEY_FILE = "box_key"
NEXT_FILE = "box_key.next"
ACK_FILE = "box_key.next.ack"
# Left by a swap until the open job is cleared (review: crash between the swap and the clear).
SWAPPED_FILE = "box_key.swapped"
Outcome = Literal["kept", "swapped", "discarded", "pending_reboot"]
SEED_BYTES = 32


class BoxKeyError(ConfigError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class BoxKey:
    __slots__ = ("_private", "_public_text")

    def __init__(self, private: Ed25519PrivateKey) -> None:  # gitleaks:allow
        self._private = private
        self._public_text = signing.public_key_text(private)

    @classmethod
    def from_seed(cls, seed: bytes) -> BoxKey:
        if len(seed) != SEED_BYTES:
            raise BoxKeyError("box_key_bad_size")
        return cls(signing.private_key_from_bytes(seed))

    @classmethod
    def load_or_create(cls, data_dir: Path) -> BoxKey:
        """The key at `<data_dir>/operator-attest/box_key`; made (0600 in 0700) if absent. A next
        key is never swapped in here (no boot id): see `load_after_training`."""
        return cls.load_after_training(data_dir, None)[0]

    @classmethod
    def load_after_training(cls, data_dir: Path, boot_id: str | None) -> tuple[BoxKey, Outcome]:
        """The box key at start, settling a training hand-over: swapped in only when acknowledged
        and the boot id (None = unknown) differs from the one at the acknowledgement."""
        folder = Path(data_dir) / KEY_DIR
        path = folder / KEY_FILE
        if not _present(folder):
            try:
                folder.mkdir(mode=0o700, parents=True)
            except OSError as exc:
                raise BoxKeyError("box_key_unwritable") from exc
        _check_private(folder, stat.S_ISDIR)
        upcoming, ack = folder / NEXT_FILE, folder / ACK_FILE
        outcome: Outcome = "kept"
        if _present(upcoming):
            next_key = cls.from_seed(_read_seed(upcoming))  # a bad next key stops the agent
            acked = _read_ack(ack)
            if acked is None or acked["new_box_key"] != next_key.public_text:
                cls.discard_next(data_dir)
                outcome = "discarded"
            elif boot_id is None or acked["boot_id"] == boot_id:
                outcome = "pending_reboot"
            else:
                os.replace(ack, folder / SWAPPED_FILE)
                os.replace(upcoming, path)
                return next_key, "swapped"
        else:
            _remove(ack)
            swapped = _read_ack(folder / SWAPPED_FILE)
            if swapped is not None and _present(path):
                current = cls.from_seed(_read_seed(path))
                if swapped["new_box_key"] == current.public_text:
                    return current, "swapped"  # the job's clear did not happen yet
                _remove(folder / SWAPPED_FILE)
        if _present(path):
            return cls.from_seed(_read_seed(path)), outcome
        key = Ed25519PrivateKey.generate()
        try:
            _write_seed(path, signing.private_key_bytes(key))
        except OSError as exc:
            raise BoxKeyError("box_key_unwritable") from exc
        return cls(key), outcome

    @staticmethod
    def acknowledge_next(data_dir: Path, new_box_key: str, boot_id: str) -> bool:
        """Record the platform's acknowledgement of `new_box_key` (its signed `reboot` order) and
        the boot it came in. False when the next key is absent or another key."""
        folder = Path(data_dir) / KEY_DIR
        upcoming = folder / NEXT_FILE
        if not _present(upcoming):
            return False
        if BoxKey.from_seed(_read_seed(upcoming)).public_text != new_box_key:
            return False
        body = json.dumps({"new_box_key": new_box_key, "boot_id": boot_id}).encode()
        try:
            _write_seed(folder / ACK_FILE, body)
        except OSError as exc:
            raise BoxKeyError("key_rotation_failed") from exc
        return True

    @staticmethod
    def swap_settled(data_dir: Path) -> None:
        """The open job was cleared after a swap: forget the swap."""
        _remove(Path(data_dir) / KEY_DIR / SWAPPED_FILE)

    @staticmethod
    def next_public(data_dir: Path) -> str | None:
        """The public half of the next key, if one is waiting."""
        upcoming = Path(data_dir) / KEY_DIR / NEXT_FILE
        if not _present(upcoming):
            return None
        return BoxKey.from_seed(_read_seed(upcoming)).public_text

    @staticmethod
    def discard_next(data_dir: Path) -> None:
        """Forget a next key whose hand-over failed: the box keeps its current key."""
        folder = Path(data_dir) / KEY_DIR
        _remove(folder / NEXT_FILE)
        _remove(folder / ACK_FILE)

    def make_next(self, data_dir: Path) -> BoxKey:
        """The key the box joins with after its next start; the same one if already made."""
        path = Path(data_dir) / KEY_DIR / NEXT_FILE
        if _present(path):
            return BoxKey.from_seed(_read_seed(path))
        key = Ed25519PrivateKey.generate()
        try:
            _write_seed(path, signing.private_key_bytes(key))
        except OSError as exc:
            raise BoxKeyError("key_rotation_failed") from exc
        return BoxKey(key)

    def key_rotated_body(
        self, new_box_key: str, session_key: str, target_gen: int
    ) -> dict[str, Any]:
        """The `key_rotated` body: the hand-over of `new_box_key`, signed by this (old) key."""
        return training.key_rotated_body(self._private, new_box_key, session_key, target_gen)

    @property
    def public_text(self) -> str:
        return self._public_text

    def sign_object(self, statement: dict[str, Any]) -> dict[str, Any]:
        """`statement` plus `sig` over its canonical bytes."""
        return signing.sign(self._private, statement)

    def sign_bytes(self, data: bytes) -> str:
        return signing.sign_bytes(self._private, data)

    def __repr__(self) -> str:
        return f"BoxKey(public={self._public_text!r})"

    def __reduce__(self) -> NoReturn:
        raise TypeError("BoxKey cannot be serialized")

    def __copy__(self) -> NoReturn:
        raise TypeError("BoxKey cannot be copied")

    def __deepcopy__(self, memo: Any) -> NoReturn:
        raise TypeError("BoxKey cannot be copied")


def _remove(path: Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        path.unlink()


def _read_ack(path: Path) -> dict[str, str] | None:
    """The acknowledgement, or None when absent, unreadable, open to others or garbled."""
    try:
        _check_private(path, stat.S_ISREG)
        ack = json.loads(path.read_bytes())
    except (BoxKeyError, OSError, ValueError):
        return None
    if not isinstance(ack, dict) or set(ack) != {"new_box_key", "boot_id"}:
        return None
    if not all(isinstance(ack[k], str) and ack[k] for k in ack):
        return None
    return ack


def _present(path: Path) -> bool:
    """True if anything (a symlink too) is at `path`; only "no such file" means absent. A path
    that cannot be looked at is an error, never a reason to make a new key."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise BoxKeyError("box_key_unreadable") from exc
    return True


def _check_private(path: Path, is_kind: Any) -> None:
    """Refuse a symlink, the wrong kind of file, or one that group or others can reach."""
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise BoxKeyError("box_key_unreadable") from exc
    if not is_kind(info.st_mode):
        raise BoxKeyError("box_key_not_a_file")
    if info.st_mode & 0o077:
        raise BoxKeyError("box_key_too_open")


def _read_seed(path: Path) -> bytes:
    _check_private(path, stat.S_ISREG)
    try:
        seed = path.read_bytes()
    except OSError as exc:
        raise BoxKeyError("box_key_unreadable") from exc
    if len(seed) != SEED_BYTES:
        raise BoxKeyError("box_key_bad_size")
    return seed


def _write_seed(path: Path, seed: bytes) -> None:
    """Write beside the key and rename, so a crash never leaves a short key file behind."""
    partial = path.with_name(path.name + ".partial")
    with contextlib.suppress(FileNotFoundError):
        partial.unlink()
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, seed)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(partial, path)
