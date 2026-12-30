"""A Phala render registers the gateway's port policy (BX-29) in its app-compose, as Phala
measures it, so the registered reference and the box's measured app-compose agree on it. Every
other field Phala writes is one the admission check leaves free or judges apart (features,
init_script, key_provider_id, name, storage_fs, tproxy_enabled; an empty pre-launch script is
measured as none)."""

from __future__ import annotations

import json
from typing import Any

from trishool_miner.bootstrap import release_phala as phala

from .test_release import rel, values
from .test_release_phala_reference import reference
from .test_release_register import sources

# A Phala box's measured app-compose (gateway off), without the compose text.
PHALA_MEASURED_26DEC: dict[str, Any] = {
    "allowed_envs": ["TRISHOOL_MINER_KEY"],
    "features": ["kms"],
    "gateway_enabled": False,
    "init_script": [],
    "key_provider": "kms",
    # Phala's KMS public key, as in the reference box (published in every proof).
    "key_provider_id": reference()["key_provider_id"],
    "kms_enabled": True,
    "local_key_provider_enabled": False,
    "manifest_version": "3",
    "name": "",
    "no_instance_id": False,
    "port_policy": {"ports": [{"port": 8090, "pp": False}], "restrict_mode": True},
    "public_logs": False,
    "public_sysinfo": False,
    "public_tcbinfo": False,
    "runner": "docker-compose",
    "secure_time": True,
    "storage_fs": "ext4",
    "tproxy_enabled": False,
}
# Fields Phala writes that the admission check leaves free or judges by another check.
LEFT_TO_PHALA = {
    "features",
    "init_script",
    "key_provider_id",
    "name",
    "pre_launch_script",
    "storage_fs",
    "tproxy_enabled",
}


def _registered(host: str) -> dict[str, Any]:
    built = rel.build_release(values(DATA_INIT=True), sources=sources(host=host))
    register = built["record"]["register"]
    assert register["app_compose"] == built["app_compose"].decode()
    return dict(json.loads(register["app_compose"]))


def test_a_phala_render_registers_phalas_port_policy() -> None:
    assert _registered("phala")["port_policy"] == PHALA_MEASURED_26DEC["port_policy"]
    assert PHALA_MEASURED_26DEC["port_policy"] == rel.PHALA_PORT_POLICY


def test_an_own_render_has_no_port_policy() -> None:
    assert "port_policy" not in _registered("own")


def test_only_fields_left_to_phala_differ_from_phalas_measurement() -> None:
    ours = _registered("phala")
    ours.pop("docker_compose_file")
    differ = {
        field
        for field in ours.keys() | PHALA_MEASURED_26DEC.keys()
        if ours.get(field, "<absent>") != PHALA_MEASURED_26DEC.get(field, "<absent>")
    }
    assert differ <= LEFT_TO_PHALA, differ - LEFT_TO_PHALA


def test_the_provision_request_still_sends_the_same_port_policy(tmp_path: Any) -> None:
    out = tmp_path / "out"
    rel.write_release(values(DATA_INIT=True), out, allow_tags=True, sources=sources(host="phala"))
    body = phala.create_body(out, "box", "b300.4g", "dstack-0.6.7", 2048)
    assert body["compose_file"]["port_policy"] == rel.PHALA_PORT_POLICY
