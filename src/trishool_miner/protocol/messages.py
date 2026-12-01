from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Purpose = Literal["admission", "recheck", "load_model"]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- box -> platform -------------------------------------------------------------------------


class Hello(Body):
    miner_key: str
    box_release_id: str
    patch_id: str | None = None
    declared_profile: str | None = None
    session_pubkey: str  # b64url Ed25519
    kex_pubkey: str  # b64url X25519
    agent_version: str
    server_id_hint: str | None = None
    conn_id: str  # b64url, 16 random bytes; every message on this connection carries it
    host_key: str | None = None  # SSH host public key (OpenSSH format) for bastion pinning


class CpuEvidence(Body):
    quote: str  # hex
    event_log: str | list[Any]
    vm_config: dict[str, Any] | None = None
    tpm: dict[str, Any] | None = None
    raw: dict[str, Any] | None = None  # raw dstack Attest response, kept as-is


class GpuEvidence(Body):
    index: int
    evidence: dict[str, Any]  # raw per-GPU AttestGpu entry


class GpuInventoryItem(Body):
    index: int
    name: str
    uuid: str
    memory_mib: int
    cc_mode: str | None = None


class WeightHashes(Body):
    manifest_hash: str | None = None
    files: dict[str, str] = Field(default_factory=dict)


class Evidence(Body):
    challenge_id: str
    purpose: Purpose
    report_data: str  # hex
    session_pubkey: str
    kex_pubkey: str
    miner_key_id: str
    hotkey: str
    server_id: str | None = None
    model_release_id: str | None = None
    cpu: CpuEvidence
    gpus: list[GpuEvidence]
    gpu_raw: dict[str, Any] | None = None
    gpu_inventory: list[GpuInventoryItem]
    weight_hashes: WeightHashes
    served_model: str | None = None
    break_glass: bool = False


class Load(Body):
    in_flight: int
    queue: int


class EngineState(Body):
    ready: bool
    model_release_id: str | None = None


class GpuHealth(Body):
    index: int
    xid_errors: int = 0
    ecc_errors: int = 0
    throttle_reasons: list[str] = Field(default_factory=list)
    temp_c: float | None = None
    power_w: float | None = None
    mem_used_mib: int | None = None


class Heartbeat(Body):
    state: str
    load: Load
    engine: EngineState
    gpu_health: list[GpuHealth] | None = None
    beat: int


class Chunk(Body):
    request_id: str
    index: int
    data: dict[str, Any]  # OpenAI chunk


class Done(Body):
    request_id: str
    receipt: dict[str, Any]  # signed receipt
    usage: dict[str, Any]


class Error(Body):
    """`message` must never contain prompt or answer text."""

    request_id: str | None = None
    code: str
    message: str


class SshRecording(Body):
    session_id: str
    part: int
    final: bool
    data: str  # b64url chunk of asciicast v2 lines


class Status(Body):
    state: str
    step: str | None = None
    detail: str | None = None
    error_code: str | None = None


# ---- platform -> box -------------------------------------------------------------------------


class Challenge(Body):
    challenge_id: str
    challenge: str  # b64url, 32 bytes
    expires_at: int  # unix ms
    purpose: Purpose
    server_id: str | None = None
    model_release_id: str | None = None
    miner_key_id: str | None = None  # Miner Key ID the platform bound this box to
    hotkey: str | None = None


class Recheck(Challenge):
    purpose: Literal["recheck"] = "recheck"


class Admitted(Body):
    server_id: str
    state: str
    attestation_id: str
    recheck_after_s: int | None = None
    hotkey: str
    miner_key_id: str


class Refused(Body):
    failed_check: str
    reason: str


class ManifestFile(Body):
    path: str
    size: int
    sha256: str
    chunks: int


class Manifest(Body):
    model_release_id: str
    files: list[ManifestFile]
    chunk_size: int
    ciphertext_base_url: str
    engine_settings: dict[str, Any]


class LoadModel(Body):
    model_release_id: str
    manifest: Manifest
    manifest_sig: str  # b64url
    challenge: Challenge


class WrappedKey(Body):
    epk: str  # b64url ephemeral X25519 public key
    nonce: str
    ct: str


class WeightsKey(Body):
    model_release_id: str
    wrapped_key: WrappedKey


class Drain(Body):
    reason: str
    deadline_s: int = 900


class RestartEngine(Body):
    reason: str


class Request(Body):
    request_id: str
    model: str
    params: dict[str, Any]
    messages: list[dict[str, Any]]
    tier: Literal["blue", "red"]
    client_nonce: str | None = None
    received_at: int | None = None


class SshOpen(Body):
    session_id: str
    cert_hint: str | None = None


# ---- both ------------------------------------------------------------------------------------


class SshData(Body):
    session_id: str
    data: str  # b64url


class SshClose(Body):
    session_id: str
    reason: str | None = None


BOX_MODELS: dict[str, type[Body]] = {
    "hello": Hello,
    "evidence": Evidence,
    "heartbeat": Heartbeat,
    "chunk": Chunk,
    "done": Done,
    "error": Error,
    "ssh_data": SshData,
    "ssh_close": SshClose,
    "ssh_recording": SshRecording,
    "status": Status,
}
PLATFORM_MODELS: dict[str, type[Body]] = {
    "challenge": Challenge,
    "admitted": Admitted,
    "refused": Refused,
    "load_model": LoadModel,
    "weights_key": WeightsKey,
    "drain": Drain,
    "restart_engine": RestartEngine,
    "recheck": Recheck,
    "request": Request,
    "ssh_open": SshOpen,
    "ssh_data": SshData,
    "ssh_close": SshClose,
}
MODELS: dict[str, type[Body]] = {**BOX_MODELS, **PLATFORM_MODELS}

BOX_TO_PLATFORM: frozenset[str] = frozenset(BOX_MODELS)
PLATFORM_TO_BOX: frozenset[str] = frozenset(PLATFORM_MODELS)


def parse_body(type: str, body: dict[str, Any]) -> Body:
    """Validate a body; raises KeyError for unknown type, pydantic.ValidationError if invalid."""
    return MODELS[type].model_validate(body)


def dump_body(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json", by_alias=True, exclude_none=False)
