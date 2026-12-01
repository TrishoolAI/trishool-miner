"""Shapes of the free-form objects inside message bodies: `hello.declared`,
`evidence.evidence`, `status.detail`, the `order.args` of each action and the manifest.
The envelope only says "object"; these models say what goes inside. Strict (no extra
fields) and float-free, like everything on the line."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Shape(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- hello.declared ---------------------------------------------------------------------------


class Hardware(Shape):
    index: int
    name: str
    uuid: str
    memory_mib: int
    cc_mode: str | None = None


class Declared(Shape):
    max_in_flight: int
    profile: str | None = None
    kex_key: str  # b64url X25519 public key the platform wraps weight keys to
    host_key: str | None = None  # SSH host public key, OpenSSH text
    hardware: list[Hardware]
    patch_id: str | None = None
    agent_version: str


# ---- evidence.evidence ------------------------------------------------------------------------


class CpuEvidence(Shape):
    quote: str  # hex
    event_log: str | list[Any]
    vm_config: dict[str, Any] | None = None
    tpm: dict[str, Any] | None = None
    raw: dict[str, Any] | None = None  # raw dstack Attest response, kept as-is


class GpuEvidence(Shape):
    index: int
    evidence: dict[str, Any]  # raw per-GPU AttestGpu entry


class WeightHashes(Shape):
    manifest_hash: str | None = None
    files: dict[str, str] = Field(default_factory=dict)


class EvidenceObject(Shape):
    report_data: str  # hex, see binding
    model_release_id: str | None = None  # the release the report_data is bound to
    cpu: CpuEvidence
    gpus: list[GpuEvidence]
    gpu_raw: dict[str, Any] | None = None
    gpu_inventory: list[Hardware]
    weight_hashes: WeightHashes
    served_model: str | None = None
    break_glass: bool = False


# ---- status.detail ----------------------------------------------------------------------------


class GpuHealth(Shape):
    index: int
    xid_errors: int = 0
    ecc_errors: int = 0
    throttle_reasons: list[str] = Field(default_factory=list)
    temp_c: int | None = None
    power_w: int | None = None
    mem_used_mib: int | None = None


# ---- order.args -------------------------------------------------------------------------------


class ManifestFile(Shape):
    path: str
    size: int
    sha256: str
    chunks: int


class Manifest(Shape):
    model_release_id: str
    files: list[ManifestFile]
    chunk_size: int
    ciphertext_base_url: str
    engine_settings: dict[str, Any]


class DrainArgs(Shape):
    reason: str = ""
    deadline_s: int = 900


class RestartEngineArgs(Shape):
    reason: str


class RecheckArgs(Shape):
    nonce: str


class LoadModelArgs(Shape):
    model_release_id: str
    manifest: Manifest
    manifest_sig: str  # b64url, control key over the manifest
    nonce: str


ARGS: dict[str, type[Shape]] = {
    "drain": DrainArgs,
    "restart_engine": RestartEngineArgs,
    "recheck": RecheckArgs,
    "load_model": LoadModelArgs,
}

# ---- request.payload extension ---------------------------------------------------------------


class PrefixEntry(Shape):
    """One cache-map fingerprint. `fp` is a keyed hash, never text."""

    fp: str = Field(pattern=r"^[0-9a-f]{32}$")
    msg: int = Field(ge=0)
    end: int = Field(ge=0)


class Extension(Shape):
    """The `trishool` key of a request payload: set by the platform, removed by the box
    before the payload reaches the engine."""

    tier: Literal["blue", "red"]
    client_nonce: str | None = None
    cache_salt: str = Field(min_length=1)
    prefix: list[PrefixEntry] | None = Field(default=None, max_length=16)
