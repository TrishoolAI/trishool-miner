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


# What Phala's CLI (1.3.1) sends for a Phala box, proven live on the 20 Dec RC run: its ext4 data
# disk, its own time and TCB settings, the BX-29 port policy. None of our fields.
#
# Phala's gateway is off by default (VarKrishin, 22 Dec, after the dev H200 served and verified
# with it off): a box only dials out to our hub, so it needs no inbound route. We send only
# `gateway_enabled` (Phala refuses `tproxy_enabled` on create, ERR-03-041) and Phala derives the
# rest; off measures as `phala deploy --no-gateway` did: gateway_enabled false, tproxy_enabled
# false, features ["kms"]. The port policy stays as it is (8090 only, restricted). `--gateway`
# turns it back on for a release that truly needs inbound access (Phala's CLI default).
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
    "public_tcbinfo": True,
    "secure_time": False,
    "storage_fs": "ext4",
    "port_policy": release.PHALA_PORT_POLICY,
}


def gateway_measured(gateway: bool) -> dict[str, Any]:
    """What Phala's app-compose must say for the gateway we asked for."""
    return GATEWAY_ON if gateway else GATEWAY_OFF


class PhalaProvisionError(release.ReleaseError):
    pass


def create_body(
    out: Path, name: str, instance_type: str, os_image: str, disk_gb: int, gateway: bool = False
) -> dict[str, Any]:
    compose = (
        json.loads((out / "app-compose.json").read_text())
        | PHALA_SETTINGS
        | {"gateway_enabled": gateway}
    )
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
    changed = [field for field in OURS_UNCHANGED if measured.get(field) != ours.get(field)]
    if measured.get("port_policy") != release.PHALA_PORT_POLICY:
        changed.append("port_policy")
    changed += [
        field for field, value in gateway_measured(gateway).items() if measured.get(field) != value
    ]
    if changed:
        raise PhalaProvisionError(f"Phala changed fields of ours: {', '.join(changed)}")
    return measured


def adopt(out: Path, answer: dict[str, Any], gateway: bool = False) -> str:
    """Write Phala's app-compose into release.json's `register`; return Phala's compose hash."""
    record = json.loads((out / "release.json").read_text())
    register = record.get("register")
    if not register:
        raise PhalaProvisionError("release.json has no register object: render with --sources")
    if register.get("host") != "phala":
        raise PhalaProvisionError("release.json registers for another host: set host phala")
    _check(json.loads((out / "app-compose.json").read_text()), answer, gateway)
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
