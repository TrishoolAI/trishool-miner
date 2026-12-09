"""Operator-attested box key: refused when its file is unreadable, the wrong size or open to others;
made once (0600 in a 0700 folder) and the same key on every later boot; never in repr."""

import copy
import os
import pickle
from pathlib import Path

import pytest

from trishool_miner.agent.attest.box_key import BoxKey, BoxKeyError
from trishool_miner.agent.config import ConfigError

from .conftest import OPERATOR_VECTORS

SEED = bytes.fromhex(OPERATOR_VECTORS["box_private_seed_hex"])


def key_file(data_dir: Path) -> Path:
    return data_dir / "operator-attest" / "box_key"


def write_key(data_dir: Path, seed: bytes, mode: int = 0o600, dir_mode: int = 0o700) -> Path:
    path = key_file(data_dir)
    path.parent.mkdir(parents=True, mode=dir_mode)
    path.parent.chmod(dir_mode)
    path.write_bytes(seed)
    path.chmod(mode)
    return path


@pytest.mark.parametrize("size", [0, 31, 33, 64])
def test_refuses_a_key_file_of_the_wrong_size(tmp_path: Path, size: int) -> None:
    write_key(tmp_path, b"\x01" * size)

    with pytest.raises(BoxKeyError, match="box_key_bad_size"):
        BoxKey.load_or_create(tmp_path)


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604, 0o660])
def test_refuses_a_key_file_others_can_read(tmp_path: Path, mode: int) -> None:
    write_key(tmp_path, SEED, mode=mode)

    with pytest.raises(BoxKeyError, match="box_key_too_open"):
        BoxKey.load_or_create(tmp_path)


def test_refuses_a_key_folder_others_can_enter(tmp_path: Path) -> None:
    write_key(tmp_path, SEED, dir_mode=0o755)

    with pytest.raises(BoxKeyError, match="box_key_too_open"):
        BoxKey.load_or_create(tmp_path)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_refuses_an_unreadable_key_file(tmp_path: Path) -> None:
    path = write_key(tmp_path, SEED, mode=0o000)

    with pytest.raises(BoxKeyError, match="box_key_unreadable"):
        BoxKey.load_or_create(tmp_path)
    path.chmod(0o600)


def test_refuses_a_symlinked_key_file(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.write_bytes(SEED)
    target.chmod(0o600)
    folder = tmp_path / "data" / "operator-attest"
    folder.mkdir(parents=True, mode=0o700)
    (folder / "box_key").symlink_to(target)

    with pytest.raises(BoxKeyError, match="box_key_not_a_file"):
        BoxKey.load_or_create(tmp_path / "data")


def test_a_key_error_stops_the_agent_like_a_config_error() -> None:
    assert issubclass(BoxKeyError, ConfigError)


def test_first_start_makes_a_private_key_file(tmp_path: Path) -> None:
    key = BoxKey.load_or_create(tmp_path / "data")

    path = key_file(tmp_path / "data")
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    assert len(path.read_bytes()) == 32
    assert not path.with_name("box_key.partial").exists()
    assert BoxKey.from_seed(path.read_bytes()).public_text == key.public_text


def test_every_later_boot_reuses_the_same_key(tmp_path: Path) -> None:
    first = BoxKey.load_or_create(tmp_path)

    second = BoxKey.load_or_create(tmp_path)

    assert second.public_text == first.public_text


def test_an_existing_seed_gives_the_vector_key(tmp_path: Path) -> None:
    write_key(tmp_path, SEED)

    key = BoxKey.load_or_create(tmp_path)

    assert key.public_text == OPERATOR_VECTORS["customer_attest"]["box_key"]


def test_the_key_stays_out_of_repr_and_cannot_be_copied_or_pickled() -> None:
    key = BoxKey.from_seed(SEED)

    assert SEED.hex() not in repr(key)
    assert repr(key) == f"BoxKey(public={key.public_text!r})"
    with pytest.raises(TypeError):
        pickle.dumps(key)
    with pytest.raises(TypeError):
        copy.copy(key)
    with pytest.raises(TypeError):
        copy.deepcopy(key)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any folder")
def test_a_key_folder_the_agent_cannot_search_is_a_clear_error_not_a_crash(
    tmp_path: Path,
) -> None:
    folder = key_file(tmp_path).parent
    folder.mkdir(mode=0o700)
    folder.chmod(0o600)  # private, but no search bit: the key file cannot be looked at

    try:
        with pytest.raises(BoxKeyError, match="box_key_unreadable"):
            BoxKey.load_or_create(tmp_path)
    finally:
        folder.chmod(0o700)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes any folder")
def test_a_data_disk_the_agent_cannot_write_is_a_clear_error_not_a_crash(
    tmp_path: Path,
) -> None:
    tmp_path.chmod(0o500)

    try:
        with pytest.raises(BoxKeyError, match="box_key_unwritable"):
            BoxKey.load_or_create(tmp_path)
    finally:
        tmp_path.chmod(0o700)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes any folder")
def test_a_key_folder_the_agent_cannot_write_is_a_clear_error_not_a_crash(
    tmp_path: Path,
) -> None:
    folder = key_file(tmp_path).parent
    folder.mkdir(mode=0o700)
    folder.chmod(0o500)

    try:
        with pytest.raises(BoxKeyError, match="box_key_unwritable"):
            BoxKey.load_or_create(tmp_path)
    finally:
        folder.chmod(0o700)
    assert not key_file(tmp_path).exists()
