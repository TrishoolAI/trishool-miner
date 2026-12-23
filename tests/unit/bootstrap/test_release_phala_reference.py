"""`phala-provision` sends the app-compose of the reference Phala box (compose a6a49960…): no
pre-launch script, Phala's secure time on, public sysinfo and TCB info on, logs off, ext4,
name "". Rendered from the reference box's own values, the request equals the recorded
app-compose except the release id line (now box-YYYY.MM.DD), the port policy (8090 only by
default, as BX-29), Phala's gateway (off by default; the reference box had it on, so
gateway_enabled, and the tproxy_enabled and features Phala derives from it, differ) and the fields
Phala adds itself (features, init_script, key_provider_id, tproxy_enabled). `22,8090` with the SSH
opt-in plus `--gateway` reproduces the reference exactly. The request carries
`pre_launch_script: ""` (without the key Phala adds its default script); Phala measures it as no
script, so the measured app-compose has no such key, as the reference."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.bootstrap import release_phala as phala

from .test_release import rel
from .test_release_prod_order_keys import PRODUCTION_KEYS

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "bootstrap"
REFERENCE = FIXTURES / "phala-reference-app-compose.json"
REFERENCE_HASH = "a6a49960e421a94d5b619fca2e7808b4ac961310443384794477c507b29da06d"
REFERENCE_RELEASE_ID = "box-prod-tee-d16"
PHALA_ADDS = ("features", "init_script", "key_provider_id", "tproxy_enabled")
# Phala's gateway: off by default, on in the reference box. Phala derives the last two.
GATEWAY_FIELDS = ("gateway_enabled", "tproxy_enabled", "features")
REFERENCE_VALUES: dict[str, Any] = {
    "AGENT_IMAGE": "ghcr.io/trishoolai/trishool-agent@sha256:"
    "2c11cda0a922ef8ed2509499b084360d6f3f173a63cedc42d469d842d928fc61",
    "ENGINE_IMAGE": "ghcr.io/trishoolai/trishool-engine@sha256:"
    "ef4e9720cb1cad2bd1ee1bc2239b5fecfc5d196bf2f45b9407246f506feca19c",
    "TRAINING_IMAGE": "ghcr.io/trishoolai/trishool-training@sha256:"
    "981fdd894189a4c01971dc3b6a3110a30d975b03079c477a26e7645abe78eeef",
    "LINE_URL": "wss://api.trishool.ai/v1/box/connect",
    "LINE_BACKUP_URL": "",
    "CONTROL_PUBKEY": "nJs33gOoXNSNX4lnZSFroB9UP5XY-HIW7SMLiIocJQ4",
    "SSH_CA_PUBKEYS": "",
    "LAUNCHER_ORDER_PUBKEY": PRODUCTION_KEYS,
    "ALLOW_INSECURE_LINE": "false",
    "TEE_MODE": "dstack",
    "GPU": True,
    "KEY_PROVIDER": "kms",
    "WARM_UP_FIRST_TRY_S": "900",
    "ENGINE_NO_PROGRESS_S": "1800",
    "MAX_IN_FLIGHT": "256",
    "CONFIDENTIAL": True,
    "DATA_INIT": True,
}


def reference() -> dict[str, Any]:
    return dict(json.loads(REFERENCE.read_text()))


def sent_compose(
    tmp_path: Path, policy: dict[str, Any] | None = None, gateway: bool = False
) -> dict[str, Any]:
    out = tmp_path / "out"
    rel.write_release(
        REFERENCE_VALUES, out, allow_tags=True, host="phala", release_day=date(2026, 12, 16)
    )
    body = phala.create_body(out, "box", "b300.4g", "dstack-0.6.7", 2048, policy, gateway)
    return dict(body["compose_file"])


def measured_from(sent: dict[str, Any]) -> dict[str, Any]:
    """Phala measures the request's empty pre-launch script as no script (provision, 23 Dec)."""
    measured = dict(sent)
    assert measured.pop("pre_launch_script") == ""
    return measured


def test_the_fixture_is_the_reference_app_compose() -> None:
    assert hashlib.sha256(rel.canonical_json(reference())).hexdigest() == REFERENCE_HASH


def test_the_request_is_the_reference_app_compose_but_the_release_id_bx29_and_the_gateway(
    tmp_path: Path,
) -> None:
    expected = {k: v for k, v in reference().items() if k not in PHALA_ADDS}
    expected["docker_compose_file"] = expected["docker_compose_file"].replace(
        REFERENCE_RELEASE_ID, "box-2026.12.16"
    )
    expected["port_policy"] = rel.PHALA_PORT_POLICY
    assert expected["gateway_enabled"] is True
    expected["gateway_enabled"] = False
    expected["pre_launch_script"] = ""

    assert sent_compose(tmp_path) == expected


def test_phala_measures_the_reference_but_the_known_differences(tmp_path: Path) -> None:
    """What Phala measures for the default request (gateway off) differs from the reference app-
    compose in exactly: the release id line, the port policy and the three gateway fields."""
    ref = reference()
    measured = measured_from(sent_compose(tmp_path)) | {k: ref[k] for k in PHALA_ADDS}
    measured |= phala.GATEWAY_OFF
    differ = sorted(k for k in ref.keys() | measured.keys() if measured.get(k) != ref.get(k))

    assert differ == sorted(("docker_compose_file", "port_policy", *GATEWAY_FIELDS))
    assert {k: ref[k] for k in GATEWAY_FIELDS} == phala.GATEWAY_ON


def test_with_phalas_fields_the_request_measures_the_reference_hash(tmp_path: Path) -> None:
    ref = reference()
    measured = measured_from(sent_compose(tmp_path)) | {k: ref[k] for k in PHALA_ADDS}
    measured |= phala.GATEWAY_OFF
    measured["docker_compose_file"] = measured["docker_compose_file"].replace(
        "box-2026.12.16", REFERENCE_RELEASE_ID
    )
    measured["port_policy"] = ref["port_policy"]
    assert hashlib.sha256(rel.canonical_json(measured)).hexdigest() != REFERENCE_HASH
    measured |= {k: ref[k] for k in GATEWAY_FIELDS}

    assert hashlib.sha256(rel.canonical_json(measured)).hexdigest() == REFERENCE_HASH


def test_no_pre_launch_script_and_the_reference_flags(tmp_path: Path) -> None:
    sent = sent_compose(tmp_path)

    assert sent["pre_launch_script"] == ""
    assert "pre_launch_script" not in reference()
    assert sent["secure_time"] is True
    assert sent["public_sysinfo"] is True
    assert sent["public_tcbinfo"] is True
    assert sent["public_logs"] is False
    assert sent["gateway_enabled"] is False
    assert sent["name"] == ""


def test_by_default_the_gateway_forwards_8090_only(tmp_path: Path) -> None:
    expected = {"restrict_mode": True, "ports": [{"port": 8090, "pp": False}]}

    assert sent_compose(tmp_path)["port_policy"] == expected
    assert phala.port_policy() == expected
    assert phala.port_policy(phala.parse_ports("8090")) == expected


def test_ports_22_8090_with_the_ssh_opt_in_and_the_gateway_on_is_exactly_the_reference(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy = phala.port_policy(phala.parse_ports("22,8090"), allow_ssh_port=True)
    expected = {k: v for k, v in reference().items() if k not in PHALA_ADDS}
    expected["docker_compose_file"] = expected["docker_compose_file"].replace(
        REFERENCE_RELEASE_ID, "box-2026.12.16"
    )

    sent = sent_compose(tmp_path, policy, gateway=True)

    assert measured_from(sent) == expected
    assert sent == expected | {"pre_launch_script": ""}
    assert "re-opens the SSH port" in capsys.readouterr().err


def test_ports_order_does_not_matter() -> None:
    assert phala.port_policy((8090, 22), allow_ssh_port=True) == reference()["port_policy"]


@pytest.mark.parametrize(
    ("text", "allow_ssh", "why"),
    [
        ("22,8090", False, "--allow-ssh-port"),
        ("8090,443", False, "unknown port"),
        ("8000", False, "unknown port"),
        ("22", True, "must include 8090"),
        ("8090,8090", False, "listed twice"),
        ("8090,ssh", False, "comma-separated"),
    ],
)
def test_other_ports_are_refused(text: str, allow_ssh: bool, why: str) -> None:
    with pytest.raises(phala.PhalaProvisionError, match=why):
        phala.port_policy(phala.parse_ports(text), allow_ssh_port=allow_ssh)
