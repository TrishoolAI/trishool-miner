"""Every new release gets a neutral, readable id (`box-YYYY.MM.DD`, `.N` from the second
release of a day on) and its measured compose holds no free text: the app-compose is public
inside every proof and can never be edited (its hash is measured), so a name, a key comment or a
note written into it would be public for good."""

from __future__ import annotations

import json
import re
from datetime import UTC, date, datetime
from typing import Any

import pytest

from .test_release import rel, values

RELEASE_ID = re.compile(r"^box-\d{4}\.\d{2}\.\d{2}(\.\d+)?$")
DAY = date(2026, 12, 23)


def release_id(built: dict[str, Any]) -> str:
    return str(built["record"]["box_release_id"])


def test_a_release_id_is_box_and_the_date() -> None:
    built = rel.build_release(values(), release_day=DAY)

    assert release_id(built) == "box-2026.12.23"
    env = rel.build_compose(values(BOX_RELEASE_ID=release_id(built)))["services"]
    assert env["trishool-agent"]["environment"]["TRISHOOL_BOX_RELEASE_ID"] == release_id(built)
    assert f'"TRISHOOL_BOX_RELEASE_ID": "{release_id(built)}"' in built["docker_compose"]


def test_the_second_and_later_release_of_a_day_get_a_number() -> None:
    second = rel.build_release(values(), release_day=DAY, release_number=2)
    tenth = rel.build_release(values(), release_day=DAY, release_number=10)

    assert (release_id(second), release_id(tenth)) == ("box-2026.12.23.2", "box-2026.12.23.10")


def test_the_day_defaults_to_today_in_utc() -> None:
    built = rel.build_release(values())

    assert release_id(built) == rel.release_id_for(datetime.now(UTC).date())


@pytest.mark.parametrize("number", [0, -1])
def test_a_release_number_below_one_is_refused(number: int) -> None:
    with pytest.raises(rel.ReleaseError, match="release number"):
        rel.build_release(values(), release_day=DAY, release_number=number)


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ("box-2026.12.23", True),
        ("box-2026.12.23.2", True),
        ("box-2026.12.23.17", True),
        ("box-2026.12.23.1", False),  # the first of the day has no number
        ("box-2026.12.23.02", False),
        ("box-2026.13.01", False),  # no such date
        ("box-2026.02.30", False),
        ("rel-c93459b59aef", False),
        ("box-dev-2026.12.23", False),
        ("box-2026.12.23-h100", False),
    ],
)
def test_only_the_date_form_is_a_release_id(text: str, ok: bool) -> None:
    assert rel.is_release_id(text) is ok


def test_the_same_values_on_the_same_day_render_the_same_compose() -> None:
    first = rel.build_release(values(), release_day=DAY)

    assert rel.build_release(values(), release_day=DAY)["compose_hash"] == first["compose_hash"]
    other = rel.build_release(values(), release_day=DAY, release_number=2)
    assert other["compose_hash"] != first["compose_hash"]


def test_render_takes_the_day_and_number_on_the_command_line(tmp_path: Any) -> None:
    src = tmp_path / "v.json"
    src.write_text(json.dumps(values()))
    out = tmp_path / "out"

    code = rel.main(
        ["render", "--values", str(src), "--out", str(out), "--date", "2026-12-23", "--number", "3"]
    )

    assert code == 0
    assert json.loads((out / "release.json").read_text())["box_release_id"] == "box-2026.12.23.3"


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

    for text in (app["docker_compose_file"], app.get("pre_launch_script", "")):
        assert not [line for line in text.splitlines() if line.lstrip().startswith("#")]


def test_an_operator_box_also_gets_a_generated_id() -> None:
    from .test_release_operator import operator_values

    text = rel.render_operator(operator_values())
    found = re.search(r'"TRISHOOL_BOX_RELEASE_ID": "([^"]*)"', text)

    assert found and RELEASE_ID.match(found.group(1))
    dated = rel.render_operator(operator_values(), release_day=DAY, release_number=2)
    assert '"TRISHOOL_BOX_RELEASE_ID": "box-2026.12.23.2"' in dated
    with pytest.raises(rel.ReleaseError, match="BOX_RELEASE_ID is generated"):
        rel.render_operator(operator_values(BOX_RELEASE_ID="my-own-name"))
