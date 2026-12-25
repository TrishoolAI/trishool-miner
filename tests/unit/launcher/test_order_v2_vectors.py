"""The launcher against the order vectors it shares with the platform: every order a box must obey
and every refusal, by its exact code, through the launcher's own HTTP handler."""

import json
import runpy
from pathlib import Path
from typing import Any

import pytest

from tests.unit.launcher.fake_docker import FakeDocker
from tests.unit.launcher.test_box import OLD, SELF, P, launcher
from trishool_miner.agent.launcher_link import relay_code
from trishool_miner.launcher.counter import Memory
from trishool_miner.launcher.orders_v2 import Pins
from trishool_miner.launcher.server import STATUS, Api

FILE = Path(__file__).resolve().parents[2] / "vectors" / "launcher_order_v2.json"
VECTORS = json.loads(FILE.read_text())
WRITER = runpy.run_path(str(FILE.with_suffix(".py")))
CASES = {case["name"]: case for case in VECTORS["cases"]}


def box_in(state: dict[str, Any]) -> Api:
    """A launcher whose compose and memory are what a case's box says."""
    docker = FakeDocker()
    for ref in (OLD, SELF):
        docker.add_image(ref)
    docker.add_container(f"{P}-engine-1", OLD)
    docker.add_container(f"{P}-training-1", OLD)
    pins = Pins(
        tuple(state["admin_order_keys"]), "".join(state["root_keys"]), tuple(state["platform_keys"])
    )
    api = Api(launcher(docker), pins, spawn=lambda work: work(), now_ms=lambda: state["now_ms"])
    api.launcher.counter.remember(
        Memory(
            launcher_id=state["launcher_id"],
            seq=state["last_seq"],
            training_open=state["training"] == "open",
            ended_jobs=tuple(state["ended_jobs"]),
            ended_before=state["ended_before"],
            used_permits=tuple(state["used_permits"]),
            admin_list=state["admin_list"],
        )
    )
    return api


def box_of(name: str) -> Api:
    return box_in(VECTORS["box"] | CASES[name]["box"])


def answer(api: Api, text: str) -> tuple[int, str]:
    status, body = api.handle("POST", "/order", text.encode())
    return status, body.get("error", {}).get("code", "ok")


def needs_lists(name: str) -> bool:
    """Cases about the lists themselves: the launcher learns those in the next change."""
    return '"kind":"admin_list"' in CASES[name]["order"].split('"permit"')[0] or (
        CASES[name]["expect"].startswith("engine_") or '"engine_list"' in CASES[name]["order"]
    )


CASES_NOW = [name for name in CASES if not needs_lists(name)]
REFUSED_NOW = [name for name in CASES_NOW if CASES[name]["expect"] != "ok"]


def test_the_file_is_what_its_script_writes() -> None:
    assert WRITER["document"]() == FILE.read_text()


@pytest.mark.parametrize("name", CASES_NOW)
def test_the_launcher_gives_the_shared_answer(name: str) -> None:
    expected = CASES[name]["expect"]

    found = answer(box_of(name), CASES[name]["order"])

    assert found == (202 if expected == "ok" else STATUS[expected], expected)


@pytest.mark.parametrize("name", REFUSED_NOW)
def test_a_refused_order_changes_nothing_the_launcher_remembers(name: str) -> None:
    api = box_of(name)
    before = api.launcher.counter.memory

    answer(api, CASES[name]["order"])

    assert api.launcher.counter.memory == before


@pytest.mark.parametrize("code", sorted({CASES[name]["expect"] for name in REFUSED_NOW}))
def test_the_agent_passes_every_refusal_on_by_name(code: str) -> None:
    assert relay_code(code) == f"launcher_{code}"
