"""The training network check's answer (review B1): only a well-formed empty list means closed;
anything missing, garbled or with a bad exit status counts as open."""

from __future__ import annotations

import pytest

from trishool_miner.agent.training import netcheck


def test_an_empty_list_means_closed() -> None:
    assert netcheck.parse(b"noise\ntrishool-netcheck:[]\n") == []


def test_reachable_targets_are_returned() -> None:
    out = b'trishool-netcheck:["169.254.169.254:80", "172.17.0.1:22"]\n'

    assert netcheck.parse(out) == ["169.254.169.254:80", "172.17.0.1:22"]


@pytest.mark.parametrize(
    "out", [b"", b"[]", b"trishool-netcheck:{", b"trishool-netcheck:{}", b"trishool-netcheck:[1]"]
)
def test_a_missing_or_garbled_answer_counts_as_open(out: bytes) -> None:
    assert netcheck.parse(out) == ["no_answer"]


def test_the_check_tries_metadata_and_the_host() -> None:
    assert "169.254.169.254" in netcheck.COMMAND
    assert "/proc/net/route" in netcheck.COMMAND
    assert "2375" in netcheck.COMMAND
