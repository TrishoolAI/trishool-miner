"""Phala Cloud measures its own app-compose: it adds fields (gateway, features, the KMS it picks as
key_provider_id, the BX-29 port policy, storage), so the render's compose hash is never the hash a
Phala box boots with (RC gate, 20 Dec: render 706bba1d…, Phala bf787ea9…). `phala-provision` asks
Phala to provision the render (nothing is created) and puts Phala's exact app-compose into
release.json's `register`, so `register-release` stays one command and one approval for a Phala
box. Phala may add its own fields; it may not change ours. "No" cases first."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from trishool_miner.bootstrap import release_phala as phala

from .test_release import rel, values
from .test_release_register import sources

KEY = "phak_test_not_a_real_key"


@pytest.fixture
def render(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    rel.write_release(values(), out, sources=sources(host="phala"))
    return out


def phala_answer(render: Path, **change: Any) -> dict[str, Any]:
    ours = json.loads((render / "app-compose.json").read_text())
    measured = {
        "allowed_envs": ours["allowed_envs"],
        "docker_compose_file": ours["docker_compose_file"],
        "features": ["kms"],
        "gateway_enabled": False,
        "init_script": [],
        "key_provider": "kms",
        "key_provider_id": "3059" + "ab" * 20,
        "kms_enabled": True,
        "local_key_provider_enabled": False,
        "manifest_version": 2,
        "name": "",
        "no_instance_id": False,
        "port_policy": phala.release.PHALA_PORT_POLICY,
        "pre_launch_script": ours["pre_launch_script"],
        "public_logs": False,
        "public_sysinfo": False,
        "public_tcbinfo": False,
        "runner": "docker-compose",
        "secure_time": True,
        "storage_fs": "ext4",
        "tproxy_enabled": False,
    }
    measured.update(change)
    text = json.dumps(measured, separators=(",", ":"))
    return {
        "app_id": "5b60" + "0" * 36,
        "app_env_encrypt_pubkey": "98" * 32,
        "compose_hash": hashlib.sha256(text.encode()).hexdigest(),
        "compose_file": text,
        "kms_info": {"id": "kms_x", "slug": "phala-prod3"},
        "os_image_hash": "e6" * 32,
        "instance_type": "tdx.xlarge",
    }


def test_refuses_an_answer_whose_hash_is_not_of_its_text(render: Path) -> None:
    answer = phala_answer(render)
    answer["compose_hash"] = "0" * 64

    with pytest.raises(phala.PhalaProvisionError, match="not the sha256"):
        phala.adopt(render, answer)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("docker_compose_file", "services: {}\n"),
        ("pre_launch_script", "echo changed\n"),
        ("allowed_envs", ["TRISHOOL_MINER_KEY", "EXTRA"]),
        ("port_policy", {"restrict_mode": False, "ports": []}),
        ("public_logs", True),
        ("gateway_enabled", True),
        ("tproxy_enabled", True),
        ("features", ["kms", "tproxy-net"]),
    ],
)
def test_refuses_when_phala_changed_a_field_of_ours(render: Path, field: str, value: Any) -> None:
    with pytest.raises(phala.PhalaProvisionError, match=field):
        phala.adopt(render, phala_answer(render, **{field: value}))


def test_refuses_a_render_with_nothing_to_register(tmp_path: Path) -> None:
    out = tmp_path / "out"
    rel.write_release(values(), out)

    with pytest.raises(phala.PhalaProvisionError, match="register"):
        phala.adopt(out, phala_answer(out))


def test_refuses_a_render_registered_for_our_own_host(tmp_path: Path) -> None:
    out = tmp_path / "out"
    rel.write_release(values(), out, sources=sources())

    with pytest.raises(phala.PhalaProvisionError, match="another host"):
        phala.adopt(out, phala_answer(out))


def test_adopt_registers_phalas_exact_app_compose_for_the_phala_host(render: Path) -> None:
    answer = phala_answer(render)

    chash = phala.adopt(render, answer)

    register = json.loads((render / "release.json").read_text())["register"]
    assert chash == answer["compose_hash"]
    assert register["host"] == "phala"
    assert register["compose_hash"] == answer["compose_hash"]
    assert register["app_compose"] == answer["compose_file"]
    kept = json.loads((render / "phala-provision.json").read_text())
    assert kept["app_id"] == answer["app_id"]
    assert kept["compose_hash"] == answer["compose_hash"]
    assert kept["app_env_encrypt_pubkey"] == answer["app_env_encrypt_pubkey"]
    assert (render / "compose-hash.txt").read_text().strip() == answer["compose_hash"]


def test_the_create_body_is_the_render_with_the_bx29_port_policy(render: Path) -> None:
    ours = json.loads((render / "app-compose.json").read_text())

    body = phala.create_body(render, "rc-cpu", "tdx.xlarge", "dstack-0.6.7", 60)

    compose = body["compose_file"]
    assert body["instance_type"] == "tdx.xlarge"
    assert body["image"] == "dstack-0.6.7"
    assert body["kms"] == "phala"
    assert body["listed"] is False
    assert compose["docker_compose_file"] == ours["docker_compose_file"]
    assert compose["pre_launch_script"] == ours["pre_launch_script"]
    assert compose["allowed_envs"] == ours["allowed_envs"]
    for flag in ("public_logs", "public_sysinfo", "key_provider", "kms_enabled"):
        assert compose[flag] == ours[flag]
    assert compose["port_policy"] == phala.release.PHALA_PORT_POLICY
    assert compose["storage_fs"] == "ext4"


def test_the_create_body_turns_phalas_gateway_off_by_default(render: Path) -> None:
    """22 Dec (VarKrishin): boxes only dial out to the hub, so no inbound route. Only
    gateway_enabled is sent: Phala refuses tproxy_enabled on create (ERR-03-041) and derives it
    and features. The port policy is unchanged."""
    compose = phala.create_body(render, "rc-cpu", "tdx.xlarge", "dstack-0.6.7", 60)["compose_file"]

    assert compose["gateway_enabled"] is False
    assert "tproxy_enabled" not in compose
    assert "features" not in compose
    assert compose["port_policy"] == phala.release.PHALA_PORT_POLICY


def test_gateway_off_is_what_the_dev_h200_measured() -> None:
    """`phala deploy --no-gateway` on the dev H200 (22 Dec, hash 01e8b432…) measured these."""
    assert phala.gateway_measured(False) == {
        "gateway_enabled": False,
        "tproxy_enabled": False,
        "features": ["kms"],
    }


def test_the_create_body_turns_the_gateway_on_only_when_asked(render: Path) -> None:
    compose = phala.create_body(render, "rc-cpu", "tdx.xlarge", "dstack-0.6.7", 60, gateway=True)[
        "compose_file"
    ]

    assert compose["gateway_enabled"] is True
    assert "tproxy_enabled" not in compose
    assert compose["port_policy"] == phala.release.PHALA_PORT_POLICY


def test_adopt_with_the_gateway_on_takes_phalas_gateway_on_answer(render: Path) -> None:
    on = phala_answer(render, **phala.GATEWAY_ON)

    with pytest.raises(phala.PhalaProvisionError, match="gateway_enabled"):
        phala.adopt(render, on)
    assert phala.adopt(render, on, gateway=True) == on["compose_hash"]


def test_provision_sends_the_key_as_a_header_and_refuses_an_error(render: Path) -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            400, json={"error_code": "ERR-04-003", "message": "vcpu 129 exceeds limit 32"}
        )

    with pytest.raises(phala.PhalaProvisionError, match="vcpu 129"):
        phala.provision({"name": "x"}, KEY, transport=httpx.MockTransport(answer))

    assert seen[0].url.path == "/api/v1/cvms/provision"
    assert seen[0].headers["X-API-Key"] == KEY


def test_the_command_provisions_adopts_and_prints_the_one_register_command(
    render: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key_file = tmp_path / "phala-key.txt"
    key_file.write_text(KEY + "\n")
    answer = phala_answer(render)
    sent: list[dict[str, Any]] = []

    def fake(body: dict[str, Any], api_key: str, transport: Any = None) -> dict[str, Any]:
        sent.append(body)
        assert api_key == KEY
        return answer

    monkeypatch.setattr(phala, "provision", fake)

    code = rel.main(
        [
            "phala-provision",
            "--out",
            str(render),
            "--name",
            "rc-cpu",
            "--instance-type",
            "tdx.xlarge",
            "--os-image",
            "dstack-0.6.7",
            "--phala-key-file",
            str(key_file),
        ]
    )

    assert code == 0
    assert sent[0]["compose_file"]["port_policy"] == phala.release.PHALA_PORT_POLICY
    assert sent[0]["compose_file"]["gateway_enabled"] is False
    printed = capsys.readouterr()
    assert printed.out.strip() == answer["compose_hash"]
    assert f"register-release {render / 'release.json'}" in printed.err
    assert KEY not in printed.out + printed.err


def test_the_command_turns_the_gateway_on_with_its_flag(
    render: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_file = tmp_path / "phala-key.txt"
    key_file.write_text(KEY + "\n")
    answer = phala_answer(render, **phala.GATEWAY_ON)
    sent: list[dict[str, Any]] = []

    def fake(body: dict[str, Any], api_key: str, transport: Any = None) -> dict[str, Any]:
        sent.append(body)
        return answer

    monkeypatch.setattr(phala, "provision", fake)
    args = ["--name", "x", "--instance-type", "tdx.xlarge", "--os-image", "dstack-0.6.7"]
    args += ["--phala-key-file", str(key_file), "--gateway"]

    assert rel.main(["phala-provision", "--out", str(render), *args]) == 0
    assert sent[0]["compose_file"]["gateway_enabled"] is True


def test_sealed_env_opens_only_with_the_apps_env_key() -> None:
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    app_key = X25519PrivateKey.from_private_bytes(bytes(range(32)))
    app_pub = app_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()

    sealed = bytes.fromhex(phala.seal_env({"TRISHOOL_MINER_KEY": "trmk_test"}, app_pub))

    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey

    shared = app_key.exchange(X25519PublicKey.from_public_bytes(sealed[:32]))
    plain = AESGCM(shared).decrypt(sealed[32:44], sealed[44:], None)
    assert json.loads(plain) == {"env": [{"key": "TRISHOOL_MINER_KEY", "value": "trmk_test"}]}


def test_commit_creates_from_the_provision_it_registered(render: Path) -> None:
    phala.adopt(render, phala_answer(render))
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"id": "cvm_x", "status": "creating"})

    created = phala.commit(
        render, {"TRISHOOL_MINER_KEY": "trmk_test"}, KEY, transport=httpx.MockTransport(answer)
    )

    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/api/v1/cvms"
    assert body["app_id"] == phala_answer(render)["app_id"]
    assert body["compose_hash"] == phala_answer(render)["compose_hash"]
    assert body["env_keys"] == ["TRISHOOL_MINER_KEY"]
    assert "trmk_test" not in seen[0].content.decode()
    assert created["id"] == "cvm_x"


def test_commit_refuses_when_release_json_no_longer_matches_the_provision(render: Path) -> None:
    phala.adopt(render, phala_answer(render))
    record = json.loads((render / "release.json").read_text())
    record["register"]["compose_hash"] = "1" * 64
    (render / "release.json").write_text(json.dumps(record))

    with pytest.raises(phala.PhalaProvisionError, match="registered"):
        phala.commit(render, {}, KEY, transport=httpx.MockTransport(lambda r: httpx.Response(500)))


def test_the_commit_command_seals_the_miner_key_from_its_file(
    render: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    phala.adopt(render, phala_answer(render))
    (tmp_path / "phala-key.txt").write_text(KEY + "\n")
    (tmp_path / "miner-key.txt").write_text("trmk_test\n")
    seen: list[dict[str, str]] = []

    def fake(out: Path, env: dict[str, str], api_key: str) -> dict[str, Any]:
        seen.append(env)
        return {"id": "cvm_x", "status": "creating"}

    monkeypatch.setattr(phala, "commit", fake)

    code = rel.main(
        [
            "phala-commit",
            "--out",
            str(render),
            "--phala-key-file",
            str(tmp_path / "phala-key.txt"),
            "--miner-key-file",
            str(tmp_path / "miner-key.txt"),
        ]
    )

    assert code == 0
    assert seen == [{"TRISHOOL_MINER_KEY": "trmk_test"}]
    printed = capsys.readouterr()
    assert printed.out.strip() == "cvm_x"
    assert "trmk_test" not in printed.out + printed.err
