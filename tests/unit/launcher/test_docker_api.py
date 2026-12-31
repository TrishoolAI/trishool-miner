"""The launcher's Docker client speaks the API version the daemon reports: Docker 29 refuses
any client older than 1.44, so a pinned version breaks on new hosts (#202, 14 Dec)."""

import json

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


def events_daemon(lines: list[str], seen: list[httpx.Request]) -> httpx.MockTransport:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/_ping":
            return httpx.Response(200, text="OK", headers={"Api-Version": "1.52"})
        seen.append(request)
        return httpx.Response(200, content="".join(line + "\n" for line in lines).encode())

    return httpx.MockTransport(answer)


def test_an_engine_start_event_is_reported() -> None:
    seen: list[httpx.Request] = []
    docker = DockerApi(transport=events_daemon(['{"Type":"container","Action":"start"}'], seen))

    started = docker.engine_started("dstack", "engine", wait_s=2.0)

    assert started
    [request] = seen
    filters = json.loads(request.url.params["filters"])
    assert filters == {
        "type": ["container"],
        "event": ["start"],
        "label": ["com.docker.compose.project=dstack", "com.docker.compose.service=engine"],
    }
    assert int(request.url.params["until"]) - int(request.url.params["since"]) == 2


def test_no_event_before_the_wait_ends_is_no_start() -> None:
    docker = DockerApi(transport=events_daemon([], []))

    assert not docker.engine_started("dstack", "engine", wait_s=2.0)


def test_deleting_a_volume_may_take_as_long_as_a_large_scratch_needs() -> None:
    waits: list[float] = []

    def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            waits.append(request.extensions["timeout"]["read"])
            return httpx.Response(204)
        return httpx.Response(200, text="OK", headers={"Api-Version": "1.52"})

    DockerApi(transport=httpx.MockTransport(answer)).remove_volume("box_training-scratch")

    assert waits == [1800.0]
