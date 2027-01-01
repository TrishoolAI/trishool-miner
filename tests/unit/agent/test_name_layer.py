"""The served-name layer's rules: which manifests differ only in their served name, the public
name a manifest gives, and when served aliases end."""

from __future__ import annotations

from typing import Any

import pytest

from trishool_miner.agent.name_layer import (
    Aliases,
    differs_only_in_name,
    differs_only_live,
    served_name_of,
)

LOADED: dict[str, Any] = {
    "model_release_id": "rel-1",
    "files": [{"path": "a.bin", "size": 1, "sha256": "ab" * 32, "chunks": 1}],
    "chunk_size": 1024,
    "ciphertext_base_url": "https://cdn.test/rel-1",
    "engine_settings": {"toploc_layer": 64, "served_model_name": "old"},
}


def with_settings(**settings: Any) -> dict[str, Any]:
    return {**LOADED, "engine_settings": settings}


@pytest.mark.parametrize(
    "new",
    [
        with_settings(toploc_layer=64, served_model_name="new"),
        with_settings(toploc_layer=64),  # the name back to the release id
        LOADED,
    ],
)
def test_a_new_served_name_alone_is_a_name_only_change(new: dict[str, Any]) -> None:
    assert differs_only_in_name(LOADED, new)


@pytest.mark.parametrize(
    "new",
    [
        with_settings(toploc_layer=32, served_model_name="new"),
        with_settings(served_model_name="new"),
        {**LOADED, "chunk_size": 2048},
        {**LOADED, "model_release_id": "rel-2"},
    ],
)
def test_any_other_difference_is_not(new: dict[str, Any]) -> None:
    assert not differs_only_in_name(LOADED, new)


def test_the_public_name_is_the_served_name_else_the_release_id() -> None:
    assert served_name_of(LOADED) == "old"
    assert served_name_of(with_settings(toploc_layer=64)) == "rel-1"


def test_aliases_are_accepted_only_before_their_end() -> None:
    aliases = Aliases(("old",), until=1_000)

    assert aliases.accepted(999) == ("old",)
    assert aliases.accepted(1_000) == ()
    assert Aliases(("old",)).accepted(10**15) == ("old",)


def test_a_new_admission_table_is_a_live_change_but_not_a_name_change() -> None:
    new = with_settings(toploc_layer=64, served_model_name="old", admission={"detail": True})

    assert differs_only_live(LOADED, new)
    assert not differs_only_in_name(LOADED, new)


def test_an_engine_setting_beside_the_admission_table_is_not_live() -> None:
    new = with_settings(toploc_layer=32, admission={"detail": True})

    assert not differs_only_live(LOADED, new)


@pytest.mark.parametrize(
    "setting",
    [
        {"reasoning_effort_map": {"low": "low", "medium": "high", "high": "max"}},
        {"reasoning_effort_default": "high"},
        {"can_disable_thinking": False},
    ],
)
def test_an_effort_setting_is_a_live_change(setting: dict[str, Any]) -> None:
    new = with_settings(toploc_layer=64, served_model_name="old", **setting)

    assert differs_only_live(LOADED, new)
    assert not differs_only_in_name(LOADED, new)
