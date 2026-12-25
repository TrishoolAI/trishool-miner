"""No values file and no compose this repo ships trusts the tests' order key. Its private half is
bytes(range(32)), written out in the tests, so anyone can sign launcher orders a box trusting it
would obey (an engine swap, a training window)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trishool_miner.protocol import signing

from .test_release import rel

ROOT = Path(__file__).resolve().parents[3]
PUBLIC_TEST_KEY = signing.public_key_text(signing.private_key_from_bytes(bytes(range(32))))
VALUES_FILES = sorted(
    path.relative_to(ROOT).as_posix()
    for path in ROOT.rglob("values*.json")
    if not {".venv", "node_modules", ".git"} & set(path.parts)
)
COMPOSE_FILES = sorted(path.relative_to(ROOT).as_posix() for path in ROOT.glob("image/**/*.yml"))


def test_the_repo_has_values_and_compose_files_to_check() -> None:
    assert VALUES_FILES
    assert COMPOSE_FILES


@pytest.mark.parametrize("name", VALUES_FILES)
def test_no_values_file_names_the_public_test_key(name: str) -> None:
    assert PUBLIC_TEST_KEY not in (ROOT / name).read_text()


@pytest.mark.parametrize("name", VALUES_FILES)
def test_no_compose_rendered_from_a_values_file_trusts_the_public_test_key(name: str) -> None:
    given = json.loads((ROOT / name).read_text())
    given["LAUNCHER_PLATFORM_PUBKEY"] = signing.public_key_text(signing.new_private_key())
    compose = rel.build_compose(given, allow_tags=True)

    trusted = compose["services"][rel.LAUNCHER]["environment"]["TRISHOOL_LAUNCHER_ORDER_PUBKEY"]

    assert PUBLIC_TEST_KEY not in trusted.split(",")


@pytest.mark.parametrize("name", COMPOSE_FILES)
def test_no_committed_compose_names_the_public_test_key(name: str) -> None:
    assert PUBLIC_TEST_KEY not in (ROOT / name).read_text()
