"""The register object names the dstack OS image a release boots on our own KMS (`os_image`, the
hex in that OS release's digest.txt), so the same one approval admits a release on a new OS. It
comes from DSTACK_OS_IMAGE (a known release name, or the hash itself); an unknown name gives no
register object and says why, rather than a register that admits the wrong OS. "No" cases first."""

from __future__ import annotations

import pytest

from trishool_miner.bootstrap import release_register as reg

from .test_release import rel, values
from .test_release_register import sources

OS_067 = "e6cd2f2dad00b90830f6e4b647d98056e580590adbf70b3449830c6e69de7ca5"


def record(**over: object) -> dict:
    return rel.build_release(values(**over), sources=sources())["record"]


def test_an_unknown_os_release_name_gives_no_register_and_says_why() -> None:
    result = record(DSTACK_OS_IMAGE="dstack-9.9.9")

    assert result["register"] is None
    assert any("dstack-9.9.9" in reason for reason in result["register_missing"])


def test_no_os_named_leaves_os_image_out() -> None:
    register = record()["register"]

    assert "os_image" not in register


@pytest.mark.parametrize(
    "named",
    ["dstack-0.6.7", OS_067, f"0x{OS_067.upper()}"],
)
def test_a_known_os_release_or_its_hash_fills_os_image(named: str) -> None:
    register = record(DSTACK_OS_IMAGE=named)["register"]

    assert register["os_image"] == OS_067


def test_the_known_hashes_are_the_published_digests() -> None:
    assert reg.DSTACK_OS_IMAGES == {
        "dstack-0.6.6": "5aa762ee7cddc62174c13e1081d56f7ab2a9aebc513973a1d63b3775fda250ec",
        "dstack-0.6.7": OS_067,
    }


def test_a_phala_release_names_no_os_image() -> None:
    result = rel.build_release(
        values(DSTACK_OS_IMAGE="dstack-0.6.7"), sources=sources(host="phala")
    )["record"]

    assert "os_image" not in result["register"]
