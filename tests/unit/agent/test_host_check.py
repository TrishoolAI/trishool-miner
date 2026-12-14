"""The host check before a training claim (TS6): containers share the host's kernel, so a kernel
older than the minimum refuses the claim (fail closed, an unreadable version too); whether the
box runs in a remapped user namespace is reported, never required."""

from __future__ import annotations

import pytest

from trishool_miner.agent import host_check

NO_REMAP = "         0          0 4294967295\n"
REMAPPED = "         0     100000      65536\n"


@pytest.mark.parametrize(
    "release",
    ["4.19.0-26-amd64", "5.10.0-35-cloud-amd64", "5.14.0-503.el9.x86_64", "", "garbage", "5"],
)
def test_refuses_a_claim_on_an_old_or_unreadable_kernel(release: str) -> None:
    with pytest.raises(host_check.HostRefusedError) as refused:
        host_check.require_training_host(release, NO_REMAP)

    assert refused.value.code == "host_kernel_too_old"
    assert release in str(refused.value) or not release


@pytest.mark.parametrize(
    "release", ["5.15.0-130-generic", "6.1.0-28-cloud-amd64", "6.8.0-1019-gcp", "10.0.0"]
)
def test_allows_a_claim_on_a_new_enough_kernel(release: str) -> None:
    result = host_check.require_training_host(release, NO_REMAP)

    assert result.kernel == release
    assert result.kernel_ok is True


def test_reports_a_remapped_user_namespace() -> None:
    result = host_check.require_training_host("6.8.0-1019-gcp", REMAPPED)

    assert result.user_namespace_remapped is True


@pytest.mark.parametrize("uid_map", [NO_REMAP, "", "not a map"])
def test_reports_no_remap_when_root_is_host_root_or_the_map_is_unreadable(uid_map: str) -> None:
    result = host_check.require_training_host("6.8.0-1019-gcp", uid_map)

    assert result.user_namespace_remapped is False


def test_the_minimum_is_a_supported_long_term_kernel() -> None:
    assert host_check.MIN_TRAINING_KERNEL == (5, 15)


def test_reads_this_machine_when_given_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host_check, "_kernel_release", lambda: "6.8.0-1019-gcp")
    monkeypatch.setattr(host_check, "_uid_map", lambda: REMAPPED)

    result = host_check.require_training_host()

    assert (result.kernel, result.user_namespace_remapped) == ("6.8.0-1019-gcp", True)
