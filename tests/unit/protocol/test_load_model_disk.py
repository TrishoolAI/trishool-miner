"""(box protocol): `load_model` carries how the box makes room for the new model. Missing
`disk` means keep, so orders from an older platform behave as before."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from trishool_miner.protocol.objects import LoadModelArgs

MANIFEST = {
    "model_release_id": "rel-2",
    "files": [],
    "chunk_size": 1024,
    "ciphertext_base_url": "https://cdn.test/rel",
    "engine_settings": {},
}


def args(**extra: Any) -> dict[str, Any]:
    return {
        "model_release_id": "rel-2",
        "manifest": MANIFEST,
        "manifest_sig": "c2ln",
        "nonce": "n",
        **extra,
    }


def test_an_order_without_disk_keeps_the_old_model() -> None:
    parsed = LoadModelArgs.model_validate(args())

    assert parsed.disk == "keep" and parsed.protect == []


@pytest.mark.parametrize("mode", ["keep", "replace"])
def test_keep_and_replace_are_accepted(mode: str) -> None:
    assert LoadModelArgs.model_validate(args(disk=mode)).disk == mode


def test_any_other_disk_mode_is_refused() -> None:
    with pytest.raises(ValidationError):
        LoadModelArgs.model_validate(args(disk="wipe"))


@pytest.mark.parametrize("name", ["rel-1", "hf-" + "a" * 64])
def test_protect_names_model_folders(name: str) -> None:
    assert LoadModelArgs.model_validate(args(protect=[name])).protect == [name]


@pytest.mark.parametrize("name", ["../etc", "a/b", "", ".hidden"])
def test_protect_refuses_anything_that_is_not_a_plain_folder_name(name: str) -> None:
    with pytest.raises(ValidationError):
        LoadModelArgs.model_validate(args(protect=[name]))


# ---- served_aliases: the other names a sealed body may give the model (box protocol) ---------


def test_an_order_without_served_aliases_has_none() -> None:
    assert LoadModelArgs.model_validate(args()).served_aliases == []


def test_served_aliases_are_served_names() -> None:
    parsed = LoadModelArgs.model_validate(args(served_aliases=["qwen3.8-27b-cyber-int4"]))
    assert parsed.served_aliases == ["qwen3.8-27b-cyber-int4"]


@pytest.mark.parametrize(
    "aliases",
    [[""], ["-dash-first"], ["a b"], ["x" * 129], ["a", "b", "c", "d", "e"], "one", [1]],
)
def test_served_aliases_refuse_anything_that_is_not_a_short_list_of_names(aliases: Any) -> None:
    with pytest.raises(ValidationError):
        LoadModelArgs.model_validate(args(served_aliases=aliases))
