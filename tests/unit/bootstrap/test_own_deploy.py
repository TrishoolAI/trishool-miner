"""The deploy command for a box on the platform's dstack KMS: render the box's app-compose from a
release (only name and salt change), ask the platform with the Miner Key, and boot only once the
platform listed exactly that hash. Every refusal boots nothing."""

import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from trishool_miner.bootstrap import own_deploy

RELEASE = {
    "docker_compose_file": "services: {}\n",
    "name": "trishool-box",
    "allowed_envs": ["TRISHOOL_MINER_KEY"],
}
MINER_KEY = "trmk_" + "ab" * 24


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    release = tmp_path / "release-app-compose.json"
    release.write_text(json.dumps(RELEASE))
    key = tmp_path / "miner-key"
    key.write_text(MINER_KEY + "\n")
    return {"release": release, "key": key, "out": tmp_path / "app-compose.json"}


def argv(command: str, files: dict[str, Path], *boot: str) -> list[str]:
    args = [
        command,
        "--release",
        str(files["release"]),
        "--name",
        "box-a",
        "--salt",
        "s1",
        "--out",
        str(files["out"]),
        "--platform",
        "https://api.test",
        "--miner-key-file",
        str(files["key"]),
    ]
    return [*args, "--", *boot] if boot else args


class Platform:
    """The platform's route: records what it was sent and answers as told."""

    def __init__(self, status: int = 200, answer: dict[str, Any] | None = None) -> None:
        self.status, self.answer = status, answer
        self.sent: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(request)
        body = json.loads(request.content)
        answer = self.answer or {
            "compose_hash": hashlib.sha256(body["app_compose"].encode()).hexdigest(),
            "listed_as": "content",
            "reference_hash": "e6" * 32,
            "join_by": "2026-12-23T14:00:00Z",
        }
        return httpx.Response(self.status, json=answer)


def run(arguments: list[str], platform: Platform) -> tuple[int, list[Any], list[float]]:
    booted: list[Any] = []
    slept: list[float] = []
    args = own_deploy.parser().parse_args(arguments)
    code = own_deploy.run(
        args,
        transport=httpx.MockTransport(platform),
        sleep=slept.append,
        boot=lambda command: booted.append(list(command)) or 0,
    )
    return code, booted, slept


def test_the_box_compose_is_the_release_with_only_name_and_salt_set() -> None:
    rendered = own_deploy.render(json.dumps(RELEASE).encode(), "box-a", "s1")

    assert json.loads(rendered) == {**RELEASE, "name": "box-a", "salt": "s1"}
    assert (
        rendered
        == json.dumps(
            {**RELEASE, "name": "box-a", "salt": "s1"}, sort_keys=True, separators=(",", ":")
        ).encode()
    )


def test_deploy_sends_the_exact_bytes_with_the_miner_key_then_boots(
    files: dict[str, Path],
) -> None:
    platform = Platform()

    code, booted, slept = run(argv("deploy", files, "boot-tool", "deploy"), platform)

    [request] = platform.sent
    assert request.url.path == "/v1/miner/kms/composes"
    assert request.headers["authorization"] == f"Bearer {MINER_KEY}"
    assert json.loads(request.content) == {
        "app_compose": files["out"].read_text(),
        "box_name": "box-a",
    }
    assert (code, booted, slept) == (0, [["boot-tool", "deploy"]], [45])


def test_check_asks_and_boots_nothing(files: dict[str, Path]) -> None:
    code, booted, _ = run(argv("check", files), Platform())

    assert (code, booted) == (0, [])


def test_a_listed_release_boots_without_waiting(files: dict[str, Path]) -> None:
    platform = Platform()
    rendered = own_deploy.render(files["release"].read_bytes(), "box-a", "s1")
    platform.answer = {
        "compose_hash": hashlib.sha256(rendered).hexdigest(),
        "listed_as": "release",
        "reference_hash": "e6" * 32,
        "join_by": None,
    }

    _, booted, slept = run(argv("deploy", files, "boot-tool"), platform)

    assert (booted, slept) == ([["boot-tool"]], [])


def test_a_refusal_boots_nothing_and_says_why(files: dict[str, Path]) -> None:
    refused = Platform(
        409,
        {
            "error": {
                "code": "compose_not_a_release",
                "param": "allowed_envs",
                "message": "it differs at `allowed_envs`",
            }
        },
    )

    with pytest.raises(own_deploy.DeployError, match=r"compose_not_a_release.*allowed_envs"):
        run(argv("deploy", files, "boot-tool"), refused)


def test_a_listing_of_another_hash_boots_nothing(files: dict[str, Path]) -> None:
    other = Platform(
        answer={"compose_hash": "00" * 32, "listed_as": "content", "reference_hash": "e6" * 32}
    )

    with pytest.raises(own_deploy.DeployError, match="not this app-compose"):
        run(argv("deploy", files, "boot-tool"), other)


def test_an_unreachable_platform_boots_nothing(files: dict[str, Path]) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    args = own_deploy.parser().parse_args(argv("deploy", files, "boot-tool"))
    booted: list[Any] = []

    with pytest.raises(own_deploy.DeployError, match="could not be reached"):
        own_deploy.run(args, transport=httpx.MockTransport(down), boot=booted.append)
    assert booted == []


@pytest.mark.parametrize("name", ["", "-a", "Box", "a b", "a" * 64])
def test_a_bad_box_name_is_refused(name: str) -> None:
    with pytest.raises(own_deploy.DeployError, match="box name"):
        own_deploy.check_box_name(name)


def test_main_reports_a_refusal_without_the_key(
    files: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code = own_deploy.main([*argv("deploy", files)])

    assert code == 2
    error = capsys.readouterr().err
    assert "boot command" in error
    assert MINER_KEY not in error
