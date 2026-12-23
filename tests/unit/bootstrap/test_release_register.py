"""release.json's `register` object: everything the platform needs to admit a new box image in
one approval (the compose hash and its exact app-compose text, every image the compose pins with
the commit it was built from, the agent + engine pair, the builds it replaces). The commits come
from `render --sources`; without them `register` is null and `register_missing` says why."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from .test_release import D_AGENT, D_ENGINE, D_TRAINING, rel, values

COMMIT = "1becae66" + "0" * 32


def sources(**over: Any) -> dict[str, Any]:
    s: dict[str, Any] = {
        "images": {
            "trishool-agent": {"repo_commit": COMMIT, "tag": "d20-1becae6"},
            "trishool-engine": {"repo_commit": COMMIT, "tag": "d20-1becae6-gpu"},
            "trishool-training": {"repo_commit": COMMIT, "tag": "d20-1becae6-gpu"},
        }
    }
    s.update(over)
    return s


def name_and_digest(ref: str) -> tuple[str, str]:
    name, digest = ref.split("@")
    return name, digest


def test_register_lists_every_pinned_image_with_its_source() -> None:
    built = rel.build_release(values(), sources=sources())

    register = built["record"]["register"]

    assert register["compose_hash"] == built["compose_hash"]
    assert register["app_compose"] == built["app_compose"].decode()
    assert hashlib.sha256(register["app_compose"].encode()).hexdigest() == built["compose_hash"]
    images = {image["digest"]: image for image in register["images"]}
    assert set(images) == {name_and_digest(ref)[1] for ref in (D_AGENT, D_ENGINE, D_TRAINING)}
    agent = images[name_and_digest(D_AGENT)[1]]
    assert agent["image"] == name_and_digest(D_AGENT)[0]
    assert (agent["repo_commit"], agent["tag"]) == (COMMIT, "d20-1becae6")
    assert agent["repo_url"] == "https://github.com/TrishoolAI/trishool-miner"
    assert agent["dockerfile"] == "image/agent.Dockerfile"
    assert agent["build_args"] == {}
    assert built["record"]["register_missing"] == []


def test_register_names_the_agent_and_engine_pair_and_the_release() -> None:
    register = rel.build_release(values(), sources=sources())["record"]["register"]

    assert register["build"] == {
        "agent_digest": name_and_digest(D_AGENT)[1],
        "engine_digest": name_and_digest(D_ENGINE)[1],
    }
    record = rel.build_release(values(), sources=sources())["record"]
    assert register["name"] == record["box_release_id"]
    assert register["name"].startswith("rel-")
    assert (register["host"], register["retire"]) == ("own", [])


def test_register_carries_the_host_and_the_builds_it_replaces() -> None:
    old = {
        "name": "box-0",
        "agent_digest": "sha256:" + "1" * 64,
        "engine_digest": "sha256:" + "2" * 64,
    }

    register = rel.build_release(values(), sources=sources(host="phala", retire=[old]))["record"][
        "register"
    ]

    assert (register["host"], register["retire"]) == ("phala", [old])


@pytest.mark.parametrize(
    ("given", "missing"),
    [
        (None, "no --sources"),
        (sources(images={}), "trishool-agent"),
        (
            sources(
                images={
                    **sources()["images"],
                    "trishool-agent": {"repo_commit": "1becae6", "tag": "x"},
                }
            ),
            "40",
        ),
        (sources(host="gcp"), "host"),
    ],
)
def test_without_good_sources_register_is_null_and_says_why(
    given: dict[str, Any] | None, missing: str
) -> None:
    record = rel.build_release(values(), sources=given)["record"]

    assert record["register"] is None
    assert any(missing in reason for reason in record["register_missing"])


def test_a_tag_only_render_has_nothing_to_register() -> None:
    dev = values(AGENT_IMAGE="a:dev", ENGINE_IMAGE="e:dev", TRAINING_IMAGE="t:dev")

    record = rel.build_release(dev, allow_tags=True, sources=sources())["record"]

    assert record["register"] is None
    assert any("digest" in reason for reason in record["register_missing"])


def test_render_with_sources_writes_register_and_prints_the_one_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    values_file = tmp_path / "v.json"
    values_file.write_text(json.dumps(values()))
    sources_file = tmp_path / "s.json"
    sources_file.write_text(json.dumps(sources()))
    out = tmp_path / "out"

    code = rel.main(
        ["render", "--values", str(values_file), "--out", str(out), "--sources", str(sources_file)]
    )

    assert code == 0
    record = json.loads((out / "release.json").read_text())
    assert record["register"]["compose_hash"] == (out / "compose-hash.txt").read_text().strip()
    printed = capsys.readouterr()
    assert printed.out.strip() == record["compose_hash"]
    assert f"register-release {out / 'release.json'}" in printed.err


def test_render_without_sources_says_what_register_needs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    values_file = tmp_path / "v.json"
    values_file.write_text(json.dumps(values()))

    code = rel.main(["render", "--values", str(values_file), "--out", str(tmp_path / "out")])

    assert code == 0
    assert "--sources" in capsys.readouterr().err
