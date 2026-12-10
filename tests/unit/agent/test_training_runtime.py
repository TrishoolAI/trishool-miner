"""The training order in the runtime (design §4a/§4b, review B1 to B3): only an operator-attested
box with the training service trains; the whole job runs claim → open → close → end → reboot;
model orders are refused while it trains, also after an agent restart; `end` hands over a new box
key signed by the old key and this session; the new key is used only after the platform's
acknowledgement and a real reboot. The key itself is never sent."""

from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.config import ConfigError
from trishool_miner.agent.runtime import AgentRuntime
from trishool_miner.agent.training import netcheck
from trishool_miner.protocol import signing, training
from trishool_miner.protocol.objects import RestartEngineArgs, TrainingArgs

from .conftest import make_config
from .line.fakeplat import FakePlatform
from .stubs import StubEngine, StubGateway, StubServer

RELAY = "training:7022"
LATER = 2**62


@pytest.fixture(autouse=True)
def _closed_network(monkeypatch: pytest.MonkeyPatch) -> None:
    async def closed(relay: str) -> list[str]:
        return []

    monkeypatch.setattr(netcheck, "reachable", closed)


def boot(tmp_path: Path, boot_id: str) -> Path:
    path = tmp_path / "boot_id"
    path.write_text(boot_id)
    return path


def runtime(plat: FakePlatform, tmp_path: Path, **kw: Any) -> tuple[AgentRuntime, list[Any]]:
    kw.setdefault("tee_mode", "operator")
    kw.setdefault("training_relay", RELAY)
    if "boot_id_file" not in kw:
        kw["boot_id_file"] = boot(tmp_path, "boot-1")
    config = make_config(plat, tmp_path, reboot_command="true", **kw)
    box = AgentRuntime(config, StubEngine(), StubServer(), ssh_gateway=StubGateway())
    sent: list[Any] = []

    async def send(type: str, body: dict[str, Any]) -> None:
        sent.append((type, body))

    box._send = send  # type: ignore[method-assign]
    return box, sent


async def step(box: AgentRuntime, gen: int, name: str) -> str:
    return await box.run_order("training", TrainingArgs(target_gen=gen, step=name), LATER)  # type: ignore[arg-type]


async def test_the_whole_job_hands_over_a_new_box_key_signed_by_the_old_one(
    plat: FakePlatform, tmp_path: Path
) -> None:
    box, sent = runtime(plat, tmp_path)
    assert box.box_key is not None
    old = box.box_key.public_text
    session = signing.to_text(box.keys.session_pubkey)

    answers = [
        await step(box, g, s) for g, s in ((5, "claim"), (6, "open"), (7, "close"), (8, "end"))
    ]

    assert answers == ["ok", "ok", "ok", "ok"]
    handover = [body for kind, body in sent if kind == "key_rotated"]
    assert len(handover) == 1
    training.verify_key_rotated(old, session, handover[0])
    assert handover[0]["target_gen"] == 8
    assert handover[0]["new_box_key"] != old
    assert (tmp_path / "data" / "operator-attest" / "box_key.next").exists()
    gateway = box.gateway
    assert isinstance(gateway, StubGateway)
    assert ("open_training", (RELAY,)) in gateway.calls
    assert ("close_training", ("training_ended",)) in gateway.calls


async def test_the_job_reports_training_steps(plat: FakePlatform, tmp_path: Path) -> None:
    box, sent = runtime(plat, tmp_path)

    await step(box, 5, "claim")

    statuses = [(b["state"], b["step"]) for kind, b in sent if kind == "status"]
    assert ("training", "claimed") in statuses
    assert statuses[-1] == ("training", "empty")
    assert box.state == "training"


async def test_a_model_order_is_refused_while_training(plat: FakePlatform, tmp_path: Path) -> None:
    box, _ = runtime(plat, tmp_path)
    await step(box, 5, "claim")

    answer = await box.run_order("restart_engine", RestartEngineArgs(reason="x"), LATER)

    assert answer == "refused"


async def test_an_operator_box_without_the_training_service_refuses(
    plat: FakePlatform, tmp_path: Path
) -> None:
    box, sent = runtime(plat, tmp_path, training_relay="")

    assert await step(box, 5, "claim") == "training_unavailable"
    assert not any(kind == "key_rotated" for kind, _ in sent)
    assert sent[-1][1]["error_code"] == "training_unavailable"


@pytest.mark.parametrize("tee_mode", ["dstack", "fake"])
def test_a_training_relay_on_a_tee_box_stops_the_agent(
    plat: FakePlatform, tmp_path: Path, tee_mode: str
) -> None:
    with pytest.raises(ConfigError, match="operator-attested boxes only"):
        make_config(plat, tmp_path, tee_mode=tee_mode, training_relay=RELAY)


async def test_the_handover_never_carries_the_private_key(
    plat: FakePlatform, tmp_path: Path
) -> None:
    box, sent = runtime(plat, tmp_path)
    for gen, name in ((5, "claim"), (6, "end")):
        await step(box, gen, name)
    seed = (tmp_path / "data" / "operator-attest" / "box_key.next").read_bytes()

    text = repr(sent)

    assert signing.to_text(seed) not in text
    assert seed.hex() not in text


async def test_the_new_key_is_used_only_after_the_acknowledged_reboot(
    plat: FakePlatform, tmp_path: Path
) -> None:
    box, sent = runtime(plat, tmp_path)
    old = box.box_key.public_text  # type: ignore[union-attr]
    for gen, name in ((5, "claim"), (6, "end"), (7, "reboot")):
        await step(box, gen, name)
    new = next(body for kind, body in sent if kind == "key_rotated")["new_box_key"]

    restarted, _ = runtime(plat, tmp_path, boot_id_file=boot(tmp_path, "boot-1"))
    rebooted, _ = runtime(plat, tmp_path, boot_id_file=boot(tmp_path, "boot-2"))

    assert restarted.box_key.public_text == old  # type: ignore[union-attr]
    assert restarted.training.active
    assert rebooted.box_key.public_text == new  # type: ignore[union-attr]
    assert not rebooted.training.active
    assert rebooted.state != "training"


async def test_without_the_acknowledgement_the_old_key_stays(
    plat: FakePlatform, tmp_path: Path
) -> None:
    box, _ = runtime(plat, tmp_path)
    old = box.box_key.public_text  # type: ignore[union-attr]
    for gen, name in ((5, "claim"), (6, "end")):
        await step(box, gen, name)

    rebooted, _ = runtime(plat, tmp_path, boot_id_file=boot(tmp_path, "boot-2"))

    assert rebooted.box_key.public_text == old  # type: ignore[union-attr]
    assert not (tmp_path / "data" / "operator-attest" / "box_key.next").exists()
    assert rebooted.training.active  # the job is not over: a person ends it


@pytest.mark.parametrize(
    "steps",
    [
        [(5, "claim")],
        [(5, "claim"), (6, "open")],
        [(5, "claim"), (6, "open"), (7, "close")],
        [(5, "claim"), (6, "end")],
        [(5, "claim"), (6, "end"), (7, "reboot")],
    ],
)
async def test_an_agent_restart_in_any_step_keeps_refusing_model_orders(
    plat: FakePlatform, tmp_path: Path, steps: list[tuple[int, str]]
) -> None:
    box, _ = runtime(plat, tmp_path)
    for gen, name in steps:
        await step(box, gen, name)

    again, _ = runtime(plat, tmp_path, boot_id_file=boot(tmp_path, "boot-1"))

    assert again.state == "training"
    assert await again.run_order("restart_engine", RestartEngineArgs(reason="x"), LATER) == (
        "refused"
    )
    assert await step(again, 50, "claim") == "refused"


async def test_a_claim_is_refused_when_the_training_network_is_open(
    plat: FakePlatform, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def open_(relay: str) -> list[str]:
        return ["169.254.169.254:80"]

    monkeypatch.setattr(netcheck, "reachable", open_)
    box, sent = runtime(plat, tmp_path)

    assert await step(box, 5, "claim") == "training_network_open"
    assert sent[-1][1]["error_code"] == "training_network_open"
    assert not box.training.active
