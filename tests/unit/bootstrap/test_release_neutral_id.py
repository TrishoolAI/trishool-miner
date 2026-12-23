"""Every new release gets a neutral id made from its content, and its measured compose holds no
free text: the app-compose is public inside every proof and can never be edited (its hash is
measured), so a name, a key comment or a note written into it would be public for good."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import pytest

from .test_release import rel, values

RELEASE_ID = re.compile(r"^rel-[0-9a-f]{12}$")


def release_id(built: dict[str, Any]) -> str:
    return str(built["record"]["box_release_id"])


def test_a_release_id_is_rel_and_12_hex_of_the_content() -> None:
    built = rel.build_release(values())

    assert RELEASE_ID.match(release_id(built))
    env = rel.build_compose(values(BOX_RELEASE_ID=release_id(built)))["services"]
    assert env["trishool-agent"]["environment"]["TRISHOOL_BOX_RELEASE_ID"] == release_id(built)
    assert f'"TRISHOOL_BOX_RELEASE_ID": "{release_id(built)}"' in built["docker_compose"]


def test_the_id_is_the_hash_of_the_app_compose_with_the_id_left_empty() -> None:
    built = rel.build_release(values())
    blank = built["app_compose"].replace(release_id(built).encode(), b"")

    assert release_id(built) == "rel-" + hashlib.sha256(blank).hexdigest()[:12]


def test_the_same_content_gets_the_same_id_and_other_content_another() -> None:
    first = release_id(rel.build_release(values()))

    assert release_id(rel.build_release(values())) == first
    assert release_id(rel.build_release(values(LINE_URL="wss://other.example/x"))) != first


def test_a_release_id_given_in_the_values_is_refused() -> None:
    with pytest.raises(rel.ReleaseError, match="BOX_RELEASE_ID is generated"):
        rel.build_release(values(BOX_RELEASE_ID="my-own-name"))


def test_the_app_name_is_fixed() -> None:
    assert json.loads(rel.build_release(values())["app_compose"])["name"] == "trishool-box"
    with pytest.raises(rel.ReleaseError, match="NAME is fixed"):
        rel.build_release(values(NAME="trishool-box-someone"))


def test_ssh_key_comments_are_left_out_of_the_compose() -> None:
    built = rel.build_release(values(SSH_CA_PUBKEYS=["ssh-ed25519 AAAAkey1 someone@laptop"]))

    assert "someone" not in built["docker_compose"]
    assert "ssh-ed25519 AAAAkey1" in built["docker_compose"]


def test_the_measured_compose_has_no_comment_lines() -> None:
    app = json.loads(rel.build_release(values())["app_compose"])

    for text in (app["docker_compose_file"], app["pre_launch_script"]):
        assert not [line for line in text.splitlines() if line.lstrip().startswith("#")]


def test_an_operator_box_also_gets_a_generated_id() -> None:
    from .test_release_operator import operator_values

    text = rel.render_operator(operator_values())
    found = re.search(r'"TRISHOOL_BOX_RELEASE_ID": "([^"]*)"', text)

    assert found and RELEASE_ID.match(found.group(1))
    with pytest.raises(rel.ReleaseError, match="BOX_RELEASE_ID is generated"):
        rel.render_operator(operator_values(BOX_RELEASE_ID="my-own-name"))
