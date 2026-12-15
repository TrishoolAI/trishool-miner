"""Binding 2 on the agent: a confidential box with a launcher declares `binding: 2`, binds the
engine its launcher runs into every proof and names it in the evidence; every status names the
running engine's digest ("" while none runs). A box without them sends what it sent before."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from trishool_miner.protocol import binding

from .stubs import StubLauncher
from .test_launcher_handoff import loaded
from .test_runtime import FakePlatform, MakeBox, Release, statuses

COMPOSE = {"release_id": "compose", "digest": "sha256:" + "1" * 64}
SWAPPED = {"release_id": "c15a", "digest": "sha256:" + "2" * 64}


@pytest.fixture
def release(tmp_path: Path, plat: FakePlatform) -> Release:
    return Release(tmp_path, plat)


def swap(launcher: StubLauncher) -> None:
    launcher.value["engine"] = {**launcher.value["engine"], **SWAPPED}


async def test_a_confidential_box_with_a_launcher_declares_binding_2_and_binds_its_engine(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()

    box, conn = await loaded(plat, make_box, release, launcher, confidential=True)

    assert conn.hello["declared"]["binding"] == 2
    join = conn.of("evidence")[0]
    assert join["evidence"]["engine"] == COMPOSE
    expected = binding.report_data(
        join["nonce"],
        box.runtime.keys.session_pubkey,
        join["evidence"]["model_release_id"],
        binding.Engine(**COMPOSE),
    )
    assert join["evidence"]["report_data"] == expected.hex()


async def test_a_recheck_after_a_swap_names_the_swapped_engine(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    _, conn = await loaded(plat, make_box, release, launcher, confidential=True)
    swap(launcher)

    _, order = await plat.recheck(conn)
    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)

    assert conn.of("evidence")[-1]["evidence"]["engine"] == SWAPPED


async def test_a_binding_2_box_whose_launcher_cannot_name_its_engine_does_not_prove(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    _, conn = await loaded(plat, make_box, release, launcher, confidential=True)
    proofs = len(conn.of("evidence"))
    launcher.value["engine"] = None

    _, order = await plat.recheck(conn)
    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)

    assert len(conn.of("evidence")) == proofs
    assert plat.result_of(conn, order["order_id"])["code"] != "ok"


async def test_every_status_names_the_running_engine_digest(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()

    _, conn = await loaded(plat, make_box, release, launcher, confidential=True)

    assert statuses(conn)[-1]["engine_digest"] == COMPOSE["digest"]


async def test_no_engine_digest_while_training_holds_the_engine(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    _, conn = await loaded(plat, make_box, release, launcher, confidential=True)

    launcher.value["engine"] = {**launcher.value["engine"], "status": "exited"}
    launcher.value["training"] = "open"
    launcher.event("training_opened")
    await plat.wait_for(lambda: statuses(conn)[-1]["step"] == "training_open", timeout=2)

    assert statuses(conn)[-1]["engine_digest"] == ""


async def test_a_box_that_is_not_confidential_sends_what_it_sent_before(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()

    _, conn = await loaded(plat, make_box, release, launcher)

    assert "binding" not in conn.hello["declared"]
    assert all("engine" not in e["evidence"] for e in conn.of("evidence"))


async def test_the_customer_card_names_the_engine_as_proof_data(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    box, _ = await loaded(plat, make_box, release, launcher, confidential=True)
    swap(launcher)
    await asyncio.sleep(0.05)  # the watch has seen the swap

    card = json.loads(box.runtime.attestor.card())

    assert card["subject"]["engine"] == SWAPPED


async def test_a_box_that_does_not_bind_its_engine_keeps_its_card(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, _ = await loaded(plat, make_box, release, StubLauncher())

    card = json.loads(box.runtime.attestor.card())

    assert "engine" not in card["subject"]
