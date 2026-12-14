"""The launcher's Docker client speaks the API version the daemon reports: Docker 29 refuses
any client older than 1.44, so a pinned version breaks on new hosts (#202, 14 Dec)."""

import httpx
import pytest

from trishool_miner.launcher.docker_api import DockerApi, DockerError


def daemon(api_version: str, seen: list[str]) -> httpx.MockTransport:
    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/_ping":
            return httpx.Response(200, text="OK", headers={"Api-Version": api_version})
        return httpx.Response(404, json={"message": "no such container"})

    return httpx.MockTransport(answer)


def test_calls_use_the_version_the_daemon_reports_asked_once() -> None:
    seen: list[str] = []
    docker = DockerApi(transport=daemon("1.52", seen))

    docker.inspect("box-engine-1")
    docker.inspect("box-engine-1")

    assert seen == [
        "/_ping",
        "/v1.52/containers/box-engine-1/json",
        "/v1.52/containers/box-engine-1/json",
    ]


@pytest.mark.parametrize("bad", ["", "latest", "1.52; rm"])
def test_refuses_a_version_that_is_not_a_number(bad: str) -> None:
    docker = DockerApi(transport=daemon(bad, []))

    with pytest.raises(DockerError):
        docker.inspect("box-engine-1")
