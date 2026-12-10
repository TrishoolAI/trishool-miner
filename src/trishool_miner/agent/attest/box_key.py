"""The operator-attested box key (TRISHOOL_TEE_MODE=operator only): one Ed25519 key per box, made on
first start and kept on the data disk. It signs the box's operator-attestation statements. It is
never logged, sent, copied or put in repr. A key file that is unreadable, the wrong size or
readable by others stops the agent: the box never makes a second key over a bad one.

After a training job (design §4a/§4b) the agent makes the NEXT key beside it (`box_key.next`),
hands it over signed by the current one, and the next start swaps it in. The training user's
container never mounts this folder."""

from __future__ import annotations

import contextlib
import os
import stat
from pathlib import Path
from typing import Any, NoReturn

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.agent.config import ConfigError
from trishool_miner.protocol import signing, training

KEY_DIR = "operator-attest"
KEY_FILE = "box_key"
NEXT_FILE = "box_key.next"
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
        """The key at `<data_dir>/operator-attest/box_key`; made (0600 in 0700) if absent."""
        folder = Path(data_dir) / KEY_DIR
        path = folder / KEY_FILE
        if not _present(folder):
            try:
                folder.mkdir(mode=0o700, parents=True)
            except OSError as exc:
                raise BoxKeyError("box_key_unwritable") from exc
        _check_private(folder, stat.S_ISDIR)
        upcoming = folder / NEXT_FILE
        if _present(upcoming):
            seed = _read_seed(upcoming)  # refuses a bad next key before touching the current one
            os.replace(upcoming, path)
            return cls.from_seed(seed)
        if _present(path):
            return cls.from_seed(_read_seed(path))
        key = Ed25519PrivateKey.generate()
        try:
            _write_seed(path, signing.private_key_bytes(key))
        except OSError as exc:
            raise BoxKeyError("box_key_unwritable") from exc
        return cls(key)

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
