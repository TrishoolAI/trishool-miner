"""One command, no hand-written sources file: each image ref carries the tag it was pushed as
(`name:tag@sha256:…`, the form `docker buildx build --push` prints), the commit is the miner
checkout's (clean only: changes there mean the images may not be that commit), and the build
arguments follow from the release (the CPU engine's base is pinned in the repo, the training image
is built on this engine). The tag never reaches the measured compose: same compose hash as the
digest-only ref. "No" cases first."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.bootstrap import release_phala as phala
from trishool_miner.bootstrap import release_register as reg

from .test_release import D_AGENT, D_ENGINE, D_TRAINING, rel, values
from .test_release_register import COMMIT, sources


def tagged(ref: str, tag: str = "rc-1becae6") -> str:
    name, digest = ref.split("@")
    return f"{name}:{tag}@{digest}"


def tagged_values(**over: Any) -> dict[str, Any]:
    return values(
        AGENT_IMAGE=tagged(D_AGENT),
        ENGINE_IMAGE=tagged(D_ENGINE),
        TRAINING_IMAGE=tagged(D_TRAINING, "rc-1becae6-train"),
        **over,
    )


def test_without_the_checkouts_commit_register_is_null_and_says_why() -> None:
    record = rel.build_release(tagged_values(), source_commit=None)["record"]

    assert record["register"] is None
    assert any("commit" in reason for reason in record["register_missing"])


def test_untagged_refs_without_sources_say_how_to_give_the_tag() -> None:
    record = rel.build_release(values(), source_commit=COMMIT)["record"]

    assert record["register"] is None
    assert any("name:tag@sha256" in reason for reason in record["register_missing"])


@pytest.mark.parametrize(
    ("status", "missing"),
    [
        (" M image/engine.Dockerfile\n", "changes"),
        ("", None),
    ],
)
def test_the_checkouts_commit_only_when_it_has_no_changes(status: str, missing: str | None) -> None:
    def run(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        answer = status if "status" in cmd else COMMIT + "\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=answer, stderr="")

    commit, reason = reg.source_commit(Path("/repo"), run=run)

    assert (commit is None) == (missing is not None)
    assert commit in (None, COMMIT)
    assert (missing or "") in reason


def test_a_failing_git_gives_no_commit() -> None:
    def run(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 128, stdout="", stderr="not a git repository")

    commit, reason = reg.source_commit(Path("/repo"), run=run)

    assert commit is None
    assert "git" in reason


def test_the_tag_never_reaches_the_measured_compose() -> None:
    plain = rel.build_release(values(), sources=sources())
    with_tags = rel.build_release(tagged_values(), source_commit=COMMIT)

    assert with_tags["compose_hash"] == plain["compose_hash"]
    assert with_tags["app_compose"] == plain["app_compose"]


def test_register_takes_tags_from_the_refs_and_the_checkouts_commit() -> None:
    register = rel.build_release(tagged_values(), source_commit=COMMIT)["record"]["register"]

    by_name = {image["image"].rsplit("/", 1)[-1]: image for image in register["images"]}
    assert by_name["trishool-agent"]["tag"] == "rc-1becae6"
    assert by_name["trishool-training"]["tag"] == "rc-1becae6-train"
    assert {image["repo_commit"] for image in register["images"]} == {COMMIT}
    assert {image["digest"] for image in register["images"]} == {
        ref.split("@")[1] for ref in (D_AGENT, D_ENGINE, D_TRAINING)
    }
    assert register["host"] == "own"


def test_build_args_follow_from_the_release() -> None:
    gpu = rel.build_release(tagged_values(), source_commit=COMMIT)["record"]["register"]
    cpu = rel.build_release(tagged_values(GPU=False), allow_tags=True, source_commit=COMMIT)

    gpu_args = {i["image"].rsplit("/", 1)[-1]: i["build_args"] for i in gpu["images"]}
    cpu_args = {
        i["image"].rsplit("/", 1)[-1]: i["build_args"] for i in cpu["record"]["register"]["images"]
    }
    assert gpu_args["trishool-engine"] == {}
    assert gpu_args["trishool-training"] == {"ENGINE_IMAGE": D_ENGINE}
    assert cpu_args["trishool-engine"] == reg.CPU_ENGINE_BUILD_ARGS
    assert cpu_args["trishool-engine"]["VLLM_IMAGE"].startswith("vllm/vllm-openai-cpu:")


def test_a_sources_file_still_wins() -> None:
    register = rel.build_release(tagged_values(), sources=sources(), source_commit=None)["record"][
        "register"
    ]

    assert {image["tag"] for image in register["images"]} == {"d20-1becae6", "d20-1becae6-gpu"}


def test_render_needs_no_sources_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    values_file = tmp_path / "v.json"
    values_file.write_text(json.dumps(tagged_values()))
    monkeypatch.setattr(reg, "source_commit", lambda root: (COMMIT, ""))

    code = rel.main(["render", "--values", str(values_file), "--out", str(tmp_path / "out")])

    assert code == 0
    record = json.loads((tmp_path / "out" / "release.json").read_text())
    assert record["register"]["images"][0]["repo_commit"] == COMMIT
    assert "register-release" in capsys.readouterr().err


def test_phala_provision_renders_for_the_phala_host_in_the_same_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from .test_release_phala_provision import KEY, phala_answer

    values_file = tmp_path / "v.json"
    values_file.write_text(json.dumps(tagged_values() | {"DATA_INIT": True}))
    key_file = tmp_path / "phala-key.txt"
    key_file.write_text(KEY)
    out = tmp_path / "out"
    monkeypatch.setattr(reg, "source_commit", lambda root: (COMMIT, ""))
    monkeypatch.setattr(phala, "provision", lambda body, api_key: phala_answer(out))

    code = rel.main(
        [
            "phala-provision",
            "--values",
            str(values_file),
            "--allow-tags",
            "--out",
            str(out),
            "--name",
            "rc",
            "--instance-type",
            "tdx.xlarge",
            "--os-image",
            "dstack-0.6.7",
            "--phala-key-file",
            str(key_file),
        ]
    )

    assert code == 0
    register = json.loads((out / "release.json").read_text())["register"]
    assert register["host"] == "phala"
    assert register["compose_hash"] == phala_answer(out)["compose_hash"]
    assert f"register-release {out / 'release.json'}" in capsys.readouterr().err
