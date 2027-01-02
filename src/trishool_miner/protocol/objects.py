"""Shapes of the free-form objects inside message bodies: `hello.declared`,
`evidence.evidence`, `status.detail`, the `order.args` of each action and the manifest.
The envelope only says "object"; these models say what goes inside. Strict (no extra
fields) and float-free, like everything on the line."""

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from trishool_miner.protocol import signing
from trishool_miner.protocol.errors import ProtocolError
from trishool_miner.protocol.keyset import E2E_PUBLIC_BYTES, RECEIPT_PUBLIC_BYTES

MODEL_FOLDER = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"


class Shape(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- hello.declared ---------------------------------------------------------------------------


class Hardware(Shape):
    index: int
    name: str
    uuid: str
    memory_mib: int
    cc_mode: str | None = None
    # Sent only when known: a hub from before it refuses unknown keys.
    multi_gpu_mode: str | None = None

    @model_serializer(mode="wrap")
    def _without_unknown_mode(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        wire = handler(self)
        if wire.get("multi_gpu_mode") is None:
            wire.pop("multi_gpu_mode", None)
        return wire


class Declared(Shape):
    max_in_flight: int
    profile: str | None = None
    kex_key: str  # b64url X25519 public key the platform wraps weight keys to
    e2e_key: str  # unpadded base64url ML-KEM-768 public key (1184 bytes)
    receipt_key: str  # unpadded base64url Ed25519 public key (32 bytes)
    host_key: str | None = None  # SSH host public key, OpenSSH text
    hardware: list[Hardware]
    patch_id: str | None = None
    agent_version: str
    # The receipt versions this box signs (v2 for a request that carries a receipt context).
    # Optional: a hello without it means v1 only.
    receipt_versions: list[int] | None = None
    # 1: this box understands target_gen, clean and the box-state status fields. The platform
    # sends those only to a box that declares it. Optional: absent on older boxes.
    box_state: int | None = None
    # The worst GPU fault XID (design §12a) this box latched since its boot; 0 = none. The
    # platform refuses a join that is not 0: the box must reboot clean and re-prove.
    gpu_fault_xid: Annotated[int, Field(ge=0, strict=True)] | None = None
    # 1: this box understands switch_evidence on challenge, recheck, load_model and attest.
    # The platform sends it only to a box that declares it. Optional: absent on older boxes.
    switch_evidence: Annotated[int, Field(ge=0, strict=True)] | None = None
    # The training revision this box keeps (box_protocol_v1.md "Training"): 3 = training access
    # with flow control. Optional: absent on a box with no training container.
    training: Annotated[int, Field(ge=1, strict=True)] | None = None
    # 2: this box's report_data also binds the engine its launcher runs, and its evidence names
    # it (box_protocol_v1.md "Evidence binding"). Left out by a binding-1 box.
    binding: Annotated[int, Field(ge=1, strict=True)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # 1: this box takes `gpu_evidence: "fresh"` on a customer attest and may answer `gpu_error`
    # (box_protocol_v1.md "Fresh GPU evidence on request"). Left out by a box that can't.
    customer_gpu: Annotated[int, Field(ge=1, strict=True)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # 1: this box takes load_model `served_aliases` (box_protocol_v1.md "Sealed requests").
    # Left out by an older box; the platform sends the field only to a box that declares it.
    served_aliases: Annotated[int, Field(ge=1, strict=True)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # 1: this box takes the `served_name_update` order and load_model `aliases_until`
    # (box_protocol_v1.md "Served name update"). Left out by an older box.
    served_name_update: Annotated[int, Field(ge=1, strict=True)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # 1: this box ends an answer at the request's `time_limit_s` (box_protocol_v1.md "Answer
    # time limit"). Left out by an older box, which keeps its own 600 seconds.
    time_limit: Annotated[int, Field(ge=1, strict=True)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # 1: this box passes continue_final_message to its engine on a request marked `resume`
    # (box_protocol_v1.md "Resuming an answer"). Left out by an older box, which drops it.
    resume: Annotated[int, Field(ge=1, strict=True)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # 1: this box checks `rules` on `request` and `e2e_request` and refuses with `failed`
    # request_refused (box_protocol_v1.md "Request gate"). An older box is sent no rules.
    request_gate: Annotated[int, Field(ge=1, strict=True)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("e2e_key", "receipt_key")
    @classmethod
    def _public_key(cls, value: str, info: ValidationInfo) -> str:
        try:
            raw = signing.from_text(value)
        except ProtocolError as exc:
            raise ValueError("bad key") from exc
        want = E2E_PUBLIC_BYTES if info.field_name == "e2e_key" else RECEIPT_PUBLIC_BYTES
        if len(raw) != want:
            raise ValueError("bad key")
        return value


# ---- evidence.evidence ------------------------------------------------------------------------


class CpuEvidence(Shape):
    quote: str  # hex
    event_log: str | list[Any]
    vm_config: dict[str, Any] | None = None
    tpm: dict[str, Any] | None = None
    raw: dict[str, Any] | None = None  # raw dstack Attest response, kept as-is


class GpuEvidence(Shape):
    index: int
    evidence: dict[str, Any]  # one parsed GPU attestation (evidence_json)


class WeightHashes(Shape):
    manifest_hash: str | None = None
    files: dict[str, str] = Field(default_factory=dict)


class EngineIdentity(Shape):
    """The engine container a binding-2 box runs: its release ("compose" for the compose's own
    engine) and image digest, as bound into report_data."""

    release_id: Annotated[str, Field(min_length=1)]
    digest: Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]


class EvidenceObject(Shape):
    report_data: str  # hex, see binding
    model_release_id: str | None = None  # the release the report_data is bound to
    cpu: CpuEvidence
    # Exact JSON text of Attest's boot_gpu_evidence, copied without re-encoding. Absent when
    # dstack does not send the field.
    boot_gpu_evidence: str | None = None
    gpus: list[GpuEvidence]
    gpu_inventory: list[Hardware]
    weight_hashes: WeightHashes
    served_model: str | None = None
    break_glass: bool = False
    # The booted app-compose.json text (dstack Info tcb_info.app_compose); the platform keeps it
    # as the release's reference config when its sha256 is the measured compose hash. Absent
    # when dstack does not give it.
    app_compose: str | None = None
    # The box's unsigned NVML self-report of its GPU setup (box_protocol_v1.md "GPU setup"), sent
    # with a full GPU proof only. The platform checks it against the signed evidence; absent when
    # the box doesn't read it.
    gpu_setup: dict[str, Any] | None = None
    # Learn mode only (switch_evidence "learn"): what the switch try did, as learning data.
    switch_learning: dict[str, Any] | None = None
    # Binding 2 only: the engine the report_data binds. Absent on a binding-1 box.
    engine: EngineIdentity | None = Field(default=None, exclude_if=lambda value: value is None)
    # Binding 2 box only: why this proof is binding 1 (its launcher gave no answer in time).
    binding_fallback: str | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_serializer(mode="wrap")
    def _omit_absent_boot_gpu(self, handler: Any, _info: SerializationInfo) -> dict[str, Any]:
        dumped = handler(self)
        for name in ("boot_gpu_evidence", "app_compose", "gpu_setup", "switch_learning"):
            if dumped.get(name) is None:
                dumped.pop(name, None)
        return dumped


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


# The platform's generation for the box's model job (box state design): the same gen again is
# a re-send of that job, a lower one is stale. Absent: a platform from before it, nothing tracked.
TargetGen = Annotated[int, Field(ge=0, strict=True)]
ModelFolder = Annotated[str, Field(pattern=MODEL_FOLDER)]
# How a multi-GPU box treats its NVSwitch evidence (box_protocol_v1.md "PPCIe proof").
SwitchEvidence = Literal["required", "learn"]
# A name the engine is served under: engine_cmd's served_model_name shape.
SERVED_NAME = r"^[A-Za-z0-9][A-Za-z0-9._/:-]{0,127}$"
ServedName = Annotated[str, Field(pattern=SERVED_NAME)]
MAX_SERVED_ALIASES = 4
ServedAliases = Annotated[list[ServedName], Field(max_length=MAX_SERVED_ALIASES)]
# Unix ms after which a served alias is no longer accepted. Absent: until the next order or load.
AliasesUntil = Annotated[int, Field(ge=0, strict=True)]


class RestartEngineArgs(Shape):
    reason: str
    target_gen: TargetGen | None = None


class RecheckArgs(Shape):
    nonce: str
    # Multi-GPU (ppcie) boxes only: send fresh GPU + NVSwitch evidence, at a quiet moment.
    # Absent or false: the TDX side only. A boot-record box sends the same evidence either way.
    full_gpu: bool = False
    # With full_gpu: "learn" makes the NVSwitch side best effort (never refuses the proof).
    switch_evidence: SwitchEvidence = "required"


class WeightsFile(Shape):
    path: str
    size: int
    sha256: str


class WeightsSpec(Shape):
    """Hugging Face weights at a pinned commit (weights manifest v1). The order's control-key
    signature covers it; the box checks the manifest gives `merkle_root`."""

    source: str  # hf_public | hf_private | hf_gated
    repo: str
    commit: str
    merkle_root: str
    manifest: list[WeightsFile]
    # hf_gated only: the Hugging Face account whose gated-repo access the token uses (the token
    # exchange's `resource`).
    resource: str | None = None


class LoadModelArgs(Shape):
    model_release_id: str
    manifest: Manifest
    manifest_sig: str  # b64url, control key over the manifest
    nonce: str
    # Present: the weights come from Hugging Face and the manifest's files are not used.
    # Absent: the wenc flow.
    weights: WeightsSpec | None = None
    # wenc settings-only release: the release whose files (and ciphertext) these are. The box
    # keeps and decrypts them under this id. Absent: model_release_id.
    weights_release_id: str | None = None
    # How the box makes room (the platform decides, from the box's reported disk). keep: delete
    # only unprotected older models, never the running one; fails disk_full if that is not
    # enough. replace: always stop the engine and delete the running model first. Absent: keep.
    disk: Literal["keep", "replace"] = "keep"
    # Model folders the box must not delete (the roll-back model of an open update): a release
    # id, or hf-<merkle root>.
    protect: list[Annotated[str, Field(pattern=MODEL_FOLDER)]] = Field(default_factory=list)
    target_gen: TargetGen | None = None
    # A replace load to a box that declared box_state names the folder it deletes; the box
    # refuses, deleting nothing, when its engine serves another one.
    gives_up: ModelFolder | None = None
    # Accepted for every proof alike; a load proves the TDX side only, so it never collects
    # NVSwitch evidence either way.
    switch_evidence: SwitchEvidence = "required"
    # Other names a sealed body may give this model (a renamed model's public id), sent only to
    # a box that declared served_aliases. The engine still gets the served name.
    served_aliases: ServedAliases = Field(default_factory=list)
    # Sent only to a box that declared served_name_update.
    aliases_until: AliasesUntil | None = None


class ServedNameUpdateArgs(Shape):
    """A new public name for the release the box serves, with no engine restart: the manifest
    differs from the loaded one only in engine_settings.served_model_name (a model rename)."""

    model_release_id: str
    manifest: Manifest
    manifest_sig: str  # b64url, control key over the manifest
    served_aliases: ServedAliases = Field(default_factory=list)
    aliases_until: AliasesUntil | None = None


class CleanArgs(Shape):
    """Delete every model folder (and every partial download) not in `keep`. The platform's
    keep-list is the only way folders go besides making room for a load."""

    target_gen: Annotated[int, Field(ge=1, strict=True)]
    keep: Annotated[list[ModelFolder], Field(max_length=64)]
    # The staff action "Empty this box" only, in exactly this form: reset true, then "empty",
    # keep []. It stops the engine and deletes every folder; without it the serving folder stays.
    reset: Annotated[bool, Field(strict=True)] | None = None
    then: Literal["empty"] | None = None

    @model_validator(mode="after")
    def _explicit_reset(self) -> "CleanArgs":
        if (self.reset is None) != (self.then is None):
            raise ValueError("reset and then go together")
        if self.reset is not None and (self.reset is not True or self.keep):
            raise ValueError("a reset is reset true with an empty keep-list")
        return self


class TrainingArgs(Shape):
    """A training job's step (box_protocol_v1.md "Training", training_rev 1). `reboot` parses
    but is refused: a training job ends with no reboot (the box keeps its key)."""

    target_gen: Annotated[int, Field(ge=1, strict=True)]
    step: Literal["claim", "open", "close", "end", "reboot"]


# The longest launcher order text the relay carries (box_protocol_v1.md "Launcher order relay").
MAX_LAUNCHER_ORDER = 8192


class LauncherOrderArgs(Shape):
    """An admin-signed launcher order, as text: relayed to the launcher unchanged, never read."""

    order: Annotated[str, Field(min_length=1, max_length=MAX_LAUNCHER_ORDER, strict=True)]


ARGS: dict[str, type[Shape]] = {
    "drain": DrainArgs,
    "restart_engine": RestartEngineArgs,
    "recheck": RecheckArgs,
    "load_model": LoadModelArgs,
    "clean": CleanArgs,
    "training": TrainingArgs,
    "launcher_order": LauncherOrderArgs,
    "served_name_update": ServedNameUpdateArgs,
}

# ---- request.payload extension ---------------------------------------------------------------


class PrefixEntry(Shape):
    """One cache-map fingerprint. `fp` is a keyed hash, never text."""

    fp: str = Field(pattern=r"^[0-9a-f]{32}$")
    msg: int = Field(ge=0)
    end: int = Field(ge=0)


class Extension(Shape):
    """The `trishool` key of a request payload: set by the platform, removed by the box
    before the payload reaches the engine. Any other key, including `tier`, is refused."""

    client_nonce: str | None = None
    cache_salt: str = Field(min_length=1)
    prefix: list[PrefixEntry] | None = Field(default=None, max_length=16)
    activation_capture: bool = Field(default=False, strict=True)
