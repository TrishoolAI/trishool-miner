"""Phala Cloud measures its own app-compose, not the render's: it adds its fields (gateway,
features, the KMS it picks as key_provider_id, storage) so the render's compose hash is never the
hash a Phala box boots with. `provision` asks Phala to provision the render (nothing is created or
billed) and `adopt` puts Phala's exact app-compose into release.json's `register`, so one
`register-release` admits the hash the box will really measure. Phala may add fields; it may never
change ours (compose file, pre-launch script, envs, logs, KMS, the BX-29 port policy, the gateway
setting we asked for: off unless `--gateway`): fail closed.
Deploy by committing the same provision (its app_id and hash), never by a fresh `phala deploy`."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from trishool_miner.bootstrap import release

PHALA_API = "https://cloud-api.phala.com/api/v1"
PHALA_API_VERSION = "2026-01-21"
TIMEOUT_S = 30.0
PROVISION_FILE = "phala-provision.json"
KEPT_FROM_ANSWER = (
    "app_id",
    "compose_hash",
    "app_env_encrypt_pubkey",
    "kms_info",
    "os_image_hash",
    "instance_type",
)
OURS_UNCHANGED = (
    "docker_compose_file",
    "pre_launch_script",
    "allowed_envs",
    "key_provider",
    "kms_enabled",
    "local_key_provider_enabled",
    "public_logs",
    "public_sysinfo",
)


# The reference Phala box's settings (`phala deploy --no-pre-launch-script --no-dev-os`): its ext4
# data disk, secure time, public sysinfo and TCB info on, logs off, the BX-29 port policy.
#
# One difference from the reference box: Phala's gateway is off by default, as a box only dials
# out to our hub and needs no inbound route.
# We send only `gateway_enabled` (Phala refuses `tproxy_enabled` on create, ERR-03-041) and Phala
# derives the rest; off measures as `phala deploy --no-gateway` does: gateway_enabled false,
# tproxy_enabled false, features ["kms"]. The port policy is kept as is (measured either way).
# `--gateway` turns it back on (the reference box, Phala's CLI default) for a release that truly
# needs inbound access.
GATEWAY_OFF: dict[str, Any] = {
    "gateway_enabled": False,
    "tproxy_enabled": False,
    "features": ["kms"],
}
GATEWAY_ON: dict[str, Any] = {
    "gateway_enabled": True,
    "tproxy_enabled": True,
    "features": ["kms", "tproxy-net"],
}
PHALA_SETTINGS: dict[str, Any] = {
    "name": "",
    "gateway_enabled": False,
    "public_sysinfo": True,
    "public_tcbinfo": True,
    "secure_time": True,
    "storage_fs": "ext4",
    "port_policy": release.PHALA_PORT_POLICY,
}


def gateway_measured(gateway: bool) -> dict[str, Any]:
    """What Phala's app-compose must say for the gateway we asked for."""
    return GATEWAY_ON if gateway else GATEWAY_OFF


class PhalaProvisionError(release.ReleaseError):
    pass


# The ports the gateway may forward. 8090 (dstack's guest agent) is always forwarded: Phala reads
# status and attestation through it. 22 only on an explicit opt-in, to reproduce a box set up
# before BX-29 exactly; nothing of ours listens on it.
GUEST_AGENT_PORT = 8090
SSH_PORT = 22
KNOWN_PORTS = (SSH_PORT, GUEST_AGENT_PORT)
SSH_PORT_WARNING = (
    "warning: --ports includes 22: this re-opens the SSH port on Phala's gateway (BX-29 closes "
    "it). Use it only to reproduce a box set up before BX-29 exactly."
)


def parse_ports(text: str) -> tuple[int, ...]:
    """`8090` or `22,8090`: a comma-separated list of port numbers."""
    try:
        return tuple(int(part) for part in text.split(","))
    except ValueError as exc:
        raise PhalaProvisionError(f"--ports must be comma-separated port numbers: {text}") from exc


def port_policy(
    ports: Sequence[int] = release.PHALA_GATEWAY_PORTS, allow_ssh_port: bool = False
) -> dict[str, Any]:
    """The gateway's port policy for these ports (default 8090 only, as BX-29). Refuses a port
    that is not known, a list without 8090, and 22 unless `allow_ssh_port`, which warns."""
    unknown = sorted(set(ports) - set(KNOWN_PORTS))
    if unknown:
        known = ", ".join(map(str, KNOWN_PORTS))
        raise PhalaProvisionError(f"--ports: unknown port(s) {unknown}; known: {known}")
    if len(set(ports)) != len(ports):
        raise PhalaProvisionError(f"--ports: a port is listed twice: {list(ports)}")
    if GUEST_AGENT_PORT not in ports:
        raise PhalaProvisionError("--ports must include 8090 (dstack's guest agent)")
    if SSH_PORT in ports:
        if not allow_ssh_port:
            raise PhalaProvisionError("--ports 22 re-opens the SSH port: add --allow-ssh-port")
        print(SSH_PORT_WARNING, file=sys.stderr)
    return {
        "restrict_mode": True,
        "ports": [{"port": port, "pp": False} for port in sorted(ports)],
    }


def phala_compose(
    out: Path, policy: dict[str, Any] | None = None, gateway: bool = False
) -> dict[str, Any]:
    """The render's app-compose as sent to Phala: an empty pre-launch script (the data-init
    service makes /data/models), and the reference box's settings; `policy` replaces the BX-29
    port policy (8090 only); Phala's gateway off unless `gateway`."""
    compose = (
        json.loads((out / "app-compose.json").read_text())
        | PHALA_SETTINGS
        | {"gateway_enabled": gateway}
    )
    if policy is not None:
        compose["port_policy"] = policy
    if f'"{release.DATA_INIT}":' not in compose["docker_compose_file"]:
        raise PhalaProvisionError("render with DATA_INIT: no pre-launch script makes /data/models")
    # Sent as "" (as `phala deploy --no-pre-launch-script`): a request without the key gets
    # Phala's default pre-launch script. Phala measures "" as no script (the key is absent).
    compose["pre_launch_script"] = ""
    return dict(compose)


def create_body(
    out: Path,
    name: str,
    instance_type: str,
    os_image: str,
    disk_gb: int,
    policy: dict[str, Any] | None = None,
    gateway: bool = False,
) -> dict[str, Any]:
    compose = phala_compose(out, policy, gateway)
    return {
        "name": name,
        "instance_type": instance_type,
        "image": os_image,
        "disk_size": disk_gb,
        "compose_file": compose,
        "listed": False,
        "kms": "phala",
    }


def _post(
    path: str, body: dict[str, Any], api_key: str, transport: httpx.BaseTransport | None
) -> dict[str, Any]:
    headers = {"X-API-Key": api_key, "X-Phala-Version": PHALA_API_VERSION}
    try:
        with httpx.Client(base_url=PHALA_API, timeout=TIMEOUT_S, transport=transport) as client:
            answer = client.post(path, json=body, headers=headers)
    except httpx.HTTPError as error:
        raise PhalaProvisionError(f"Phala {path} failed: {error}") from error
    if answer.status_code >= 400:
        raise PhalaProvisionError(f"Phala refused {path} ({answer.status_code}): {answer.text}")
    return dict(answer.json())


def provision(
    body: dict[str, Any], api_key: str, transport: httpx.BaseTransport | None = None
) -> dict[str, Any]:
    """Phala answers with the app-compose it would measure; nothing is created."""
    return _post("/cvms/provision", body, api_key, transport)


def _check(ours: dict[str, Any], answer: dict[str, Any], gateway: bool) -> dict[str, Any]:
    text = answer.get("compose_file")
    if not isinstance(text, str):
        raise PhalaProvisionError("Phala's answer has no app-compose text")
    if hashlib.sha256(text.encode()).hexdigest() != answer.get("compose_hash"):
        raise PhalaProvisionError("Phala's compose_hash is not the sha256 of its app-compose text")
    measured = json.loads(text)
    changed = [
        field
        for field in OURS_UNCHANGED
        if _as_measured(measured, field) != _as_measured(ours, field)
    ]
    if measured.get("port_policy") != ours.get("port_policy"):
        changed.append("port_policy")
    changed += [
        field for field, value in gateway_measured(gateway).items() if measured.get(field) != value
    ]
    if changed:
        raise PhalaProvisionError(f"Phala changed fields of ours: {', '.join(changed)}")
    return measured


def _as_measured(compose: dict[str, Any], field: str) -> Any:
    """A field as Phala measures it: an empty pre-launch script is no script."""
    value = compose.get(field)
    if field == "pre_launch_script" and value == "":
        return None
    return value


def adopt(
    out: Path, answer: dict[str, Any], policy: dict[str, Any] | None = None, gateway: bool = False
) -> str:
    """Write Phala's app-compose into release.json's `register`; return Phala's compose hash.
    `policy` is the port policy the provision sent (default BX-29's), `gateway` the gateway
    setting (default off): Phala's answer must measure exactly that."""
    record = json.loads((out / "release.json").read_text())
    register = record.get("register")
    if not register:
        raise PhalaProvisionError("release.json has no register object: render with --sources")
    if register.get("host") != "phala":
        raise PhalaProvisionError("release.json registers for another host: set host phala")
    _check(phala_compose(out, policy, gateway), answer, gateway)
    chash = str(answer["compose_hash"])
    register["compose_hash"] = chash
    register["app_compose"] = answer["compose_file"]
    record["phala_compose_hash"] = chash
    (out / "release.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    (out / "compose-hash.txt").write_text(chash + "\n")
    kept = {field: answer.get(field) for field in KEPT_FROM_ANSWER}
    (out / PROVISION_FILE).write_text(json.dumps(kept, indent=2, sort_keys=True) + "\n")
    return chash


def seal_env(env: dict[str, str], app_env_pubkey_hex: str) -> str:
    """dstack's env sealing (as its SDK): X25519 with a one-off key, the shared secret as the
    AES-256-GCM key; hex of our public key, the 12-byte IV and the ciphertext."""
    ours = X25519PrivateKey.generate()
    shared = ours.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(app_env_pubkey_hex)))
    iv = os.urandom(12)
    plain = json.dumps({"env": [{"key": k, "value": v} for k, v in env.items()]}).encode()
    public = ours.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return (public + iv + AESGCM(shared).encrypt(iv, plain, None)).hex()


def commit(
    out: Path,
    env: dict[str, str],
    api_key: str,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Create the CVM from the provision `adopt` registered, so it boots that exact hash."""
    kept = json.loads((out / PROVISION_FILE).read_text())
    register = json.loads((out / "release.json").read_text()).get("register") or {}
    if register.get("compose_hash") != kept["compose_hash"]:
        raise PhalaProvisionError("release.json no longer holds the provision's registered hash")
    body = {
        "app_id": kept["app_id"],
        "compose_hash": kept["compose_hash"],
        "encrypted_env": seal_env(env, kept["app_env_encrypt_pubkey"]),
        "env_keys": list(env),
    }
    return _post("/cvms", body, api_key, transport)
