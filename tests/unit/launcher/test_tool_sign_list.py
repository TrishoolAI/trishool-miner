"""`launcher.tool sign-list`: the root key's holder signs an admin list or an engine list from a
file, and the launcher takes what it prints. A list no launcher would take is not signed."""

import json
from pathlib import Path
from typing import Any

import pytest

from tests.unit.launcher.test_order_v2_vectors import WRITER
from trishool_miner.launcher import tool
from trishool_miner.launcher.lists import check_admin_list, check_engine_list
from trishool_miner.launcher.orders import OrderError

ADMINS = WRITER["admin_list"](1, ["ann", "bob"])
ENGINES = {
    "kind": "engine_list",
    "version": 1,
    "engines": [{"release_id": WRITER["RELEASE"], "image": WRITER["IMAGE"]}],
}


@pytest.fixture
def root(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> str:
    tool.main(["keygen", "--out", str(tmp_path / "root.key")])
    return capsys.readouterr().out.strip()


def sign(folder: Path, unsigned: Any) -> None:
    (folder / "list.json").write_text(json.dumps(unsigned))
    paths = ["--key", str(folder / "root.key"), "--list", str(folder / "list.json")]
    tool.main(["sign-list", *paths])


def test_signs_an_admin_list_the_launcher_takes(
    root: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sign(tmp_path, ADMINS)

    signed = json.loads(capsys.readouterr().out)

    check_admin_list(signed, None, root)
    assert signed | {"signed_by": None} == ADMINS | {"signed_by": None}


def test_signs_an_engine_list_the_launcher_takes(
    root: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sign(tmp_path, ENGINES)

    check_engine_list(json.loads(capsys.readouterr().out), None, root)


@pytest.mark.parametrize(
    "unsigned",
    [ADMINS | {"admins": "ann"}, ENGINES | {"version": 0}, {"kind": "training_open"}, []],
)
def test_does_not_sign_a_misshapen_list(
    root: str, tmp_path: Path, capsys: pytest.CaptureFixture[str], unsigned: Any
) -> None:
    with pytest.raises(OrderError, match="bad_order"):
        sign(tmp_path, unsigned)

    assert capsys.readouterr().out == ""
