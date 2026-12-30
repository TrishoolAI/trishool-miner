"""The fixed message list. Anything not listed here, or with a missing, extra or wrongly
typed field, is refused before any signature check or lookup.

Floats are refused everywhere: they have no single canonical text, so the same message
could sign differently in two languages. Customer request bodies travel as a JSON string.
"""

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from trishool_miner.protocol import training
from trishool_miner.protocol.binding import ENGINE_DIGEST
from trishool_miner.protocol.errors import ProtocolError

VERSION = 1
# A customer request is one message, so the box accepts a frame up to 64 MiB.
# The hub still rejects anything the box sends that is over 1 MiB.
MAX_FRAME_BYTES = 64 * 1024 * 1024

Sender = Literal["box", "platform"]
SpecSender = Literal["box", "platform", "both"]
KeyRole = Literal["session", "control", "line"]
FieldType = Literal["int", "str", "bool", "object", "str_list"]
FINGERPRINT = r"^[0-9a-f]{32}$"
MAX_FINGERPRINTS = 2000
# engine_log: the supervisor run's id, and each line `<unix ms, 13 digits> <text>`.
MAX_ENGINE_LOG_LINES = 200
MAX_ENGINE_LOG_LINE = 2100
_ENGINE_LOG_RUN = re.compile(r"^[0-9a-f]{8}\Z")
_ENGINE_LOG_LINE = re.compile(r"^\d{13} ", re.ASCII)
ENGINE_NAMES = frozenset({"vllm", "sglang"})


@dataclass(frozen=True)
class MessageSpec:
    sender: SpecSender
    fields: dict[str, FieldType]
    optional: frozenset[str] = frozenset()


# Whole-box health a heartbeat may carry (night7, 7 Dec): ints >= 0, *_pct at most 100. The
# hub accepts them from platform #273 on; never request or customer data.
HEALTH_FIELDS = (
    "gpu_util_pct",
    "gpu_mem_used_mib",
    "gpu_mem_total_mib",
    "gpu_temp_c",
    "gpu_power_w",
    "gpu_throttle_thermal",
    "gpu_throttle_power",
    "gpu_ecc_errors",
    "gpu_xid_errors",
    "gpu_xid_last",  # the worst GPU's latest XID code, 0 = none
    "engine_started_at",  # unix seconds; a fixed time, not a ticking uptime
    "box_booted_at",  # unix seconds (/proc/stat btime)
    "frames_dropped",  # platform frames this line refused (type, signature or seq); sent when > 0
    "engine_running",
    "engine_preemptions",
    "engine_gen_tps",
    "box_cpu_pct",
    "box_ram_used_mib",
    "box_disk_free_gib",
    "box_disk_total_gib",  # the data disk's size: the planner's keep / replace decision
)

# The step a Draining or Updating box is in, named in its heartbeat (missing = no step).
# self_test is reserved for a check after the engine starts; downloading also carries bytes.
HEARTBEAT_STEPS = frozenset(
    {
        "finishing_requests",
        "unloading",
        "deleting",
        "downloading",
        "checking_files",
        "loading",  # retired (vectors rev 12): this box no longer sends it
        "verifying",
        "engine_starting",
        "self_test",
    }
)
STEP_BYTES = ("bytes_done", "bytes_total")
# A re-hash of files on disk (step checking_files): bytes read so far, of how many (rev 14).
HASH_BYTES = ("bytes_hashed", "bytes_to_hash")
# An engine start (step engine_starting): GPU memory loaded since it began, in bytes (rev 14).
ENGINE_BYTES = ("gpu_mem_loaded_bytes",)
# The engine supervisor's start-up phases (rev 14): words from this list only, never engine text.
ENGINE_PHASES = frozenset(
    {
        "process_started",
        "loading_weights",
        "weights_loaded",
        "compiling",
        "capturing_graphs",
        "kv_cache_ready",
        "api_up",
    }
)

# Where a box reads GPU XIDs (heartbeat `gpu_xid_source`, sent once per line once known).
XID_SOURCES = frozenset({"nvml", "kmsg", "none"})
# Engine features a heartbeat may carry: counts since the
# agent started, ints >= 0, each sent only above 0, so a feature that is off sends nothing.
FEATURE_FIELDS = (
    "spec_drafted_tokens",
    "spec_accepted_tokens",
    "tool_requests",
    "tool_calls_parsed",
    "reasoning_replies",
    "blank_replies",
    "image_requests",
    "image_failed",
    "proofs_made",
)
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
# How the box's hardware is proven: a TEE quote checked by NVIDIA's NRAS, or the box's own signed
# report (operator-attested boxes).
PROOF_KINDS = frozenset({"nras", "self_report"})
MAX_PARTIALS = 256
MAX_PARTIAL_NAME = 512
# A partial's name: its path under models/, plain segments, ending .partial.
_PARTIAL_SEGMENT = re.compile(r"^[A-Za-z0-9._-]+$")

MESSAGES: dict[str, MessageSpec] = {
    # Box → platform. `hello` is signed by the session key it carries.
    "hello": MessageSpec(
        "box",
        {"miner_key": "str", "release": "str", "session_key": "str", "declared": "object"},
    ),
    "evidence": MessageSpec("box", {"nonce": "str", "evidence": "object"}),
    "heartbeat": MessageSpec(
        "box",
        {
            "in_flight": "int",
            "kv_cache_pct": "int",
            "queued": "int",
            "gpu_errors": "int",
            "gpu_slowdown_ms": "int",
            **dict.fromkeys(HEALTH_FIELDS, "int"),
            **dict.fromkeys(FEATURE_FIELDS, "int"),
            "weights_root": "str",
            "gpu_xid_source": "str",
            "settings_digest": "str",
            # {model folder: bytes} on the data disk; sent once per line and when it changes.
            "disk_models": "object",
            "step": "str",
            **dict.fromkeys(STEP_BYTES, "int"),
            **dict.fromkeys(HASH_BYTES, "int"),
            **dict.fromkeys(ENGINE_BYTES, "int"),
            "engine_phase": "str",
            # The worst design §12a GPU fault XID latched in this boot; 0 = none (never lower).
            "gpu_fault_xid": "int",
            # Admission: {check: {would_refuse, refused}} since the agent started, and the
            # median admission cost in ms since the previous beat.
            "admission": "object",
            "admission_ms": "int",
        },
        optional=frozenset(
            {
                "kv_cache_pct",
                "queued",
                "gpu_errors",
                "gpu_slowdown_ms",
                "weights_root",
                "gpu_xid_source",
                "settings_digest",
                "disk_models",
                "step",
                *STEP_BYTES,
                *HASH_BYTES,
                *ENGINE_BYTES,
                "engine_phase",
                "gpu_fault_xid",
                "admission",
                "admission_ms",
                *HEALTH_FIELDS,
                *FEATURE_FIELDS,
            }
        ),
    ),
    "chunk": MessageSpec("box", {"request_id": "str", "index": "int", "data": "str"}),
    # aci_receipt: the same request in Phala ACI's format, sent when the receipt context said
    # aci: true (the platform's hub lists it as optional too).
    "done": MessageSpec(
        "box",
        {"request_id": "str", "receipt": "object", "aci_receipt": "object"},
        optional=frozenset({"aci_receipt"}),
    ),
    # Admission (refusal detail): only with code overloaded, only when the release turns it on.
    # effort and effort_param: only with code reasoning_effort_disabled (the refused level and the
    # field that named it), so the gateway words the refusal exactly as for a plain request.
    "failed": MessageSpec(
        "box",
        {
            "request_id": "str",
            "code": "str",
            "reason": "str",
            "prompt_tokens": "int",
            "cached_tokens": "int",
            "retry_hint_ms": "int",
            "effort": "str",
            "effort_param": "str",
        },
        optional=frozenset(
            {"reason", "prompt_tokens", "cached_tokens", "retry_hint_ms", "effort", "effort_param"}
        ),
    ),
    "order_result": MessageSpec("box", {"order_id": "str", "ok": "bool", "code": "str"}),
    # Platform → box. challenge, admitted, refused and order are signed by the control key.
    # On a plaintext line, request, e2e_request and cancel are signed by the line key
    # `admitted` introduces. On an encrypted line that signature is not required
    # (see protocol/linecrypt.py): the sig is "" and is not checked.
    # switch_evidence: "required" (absent) or "learn" (a multi-GPU box's NVSwitch side is best
    # effort, reported as evidence.switch_learning).
    "challenge": MessageSpec(
        "platform",
        {"nonce": "str", "expires_at": "int", "switch_evidence": "str"},
        optional=frozenset({"switch_evidence"}),
    ),
    "admitted": MessageSpec(
        "platform",
        {
            "server_id": "str",
            "heartbeat_s": "int",
            "nonce": "str",
            "line_kex": "str",
            "enc": "str",
            "compress_answers": "bool",
            "line_key": "str",
        },
        optional=frozenset({"nonce", "line_kex", "enc", "compress_answers", "line_key"}),
    ),
    "refused": MessageSpec("platform", {"code": "str"}),
    # `receipt` (receipt v2): sent only to a box that declared receipt_versions with 2.
    # `time_limit_s`: when the box ends the answer, sent only to a box that declared time_limit.
    # `resume`: the request may resume the answer so far, sent only to a box that declared resume.
    "request": MessageSpec(
        "platform",
        {
            "request_id": "str",
            "payload": "str",
            "receipt": "object",
            "time_limit_s": "int",
            "resume": "bool",
        },
        optional=frozenset({"receipt", "time_limit_s", "resume"}),
    ),
    "e2e_request": MessageSpec(
        "platform",
        {
            "request_id": "str",
            "blob": "str",
            "headers": "object",
            "trishool": "object",
            "receipt": "object",
            "time_limit_s": "int",
            "resume": "bool",
            # The levels the model takes, sent only to a box that declared reasoning_efforts.
            "reasoning_efforts": "str_list",
        },
        optional=frozenset({"receipt", "time_limit_s", "resume", "reasoning_efforts"}),
    ),
    "cancel": MessageSpec("platform", {"request_id": "str"}),
    "order": MessageSpec(
        "platform",
        {"order_id": "str", "action": "str", "args": "object", "to": "str", "expires_at": "int"},
    ),
    # Additions to the tested draft (see "Changes from the tested draft" in the spec).
    # Box state (stage 1): the job gen it reached (0 = just restarted), the release its engine
    # really serves, what is on its disk, and how its hardware is proven.
    "status": MessageSpec(
        "box",
        {
            "state": "str",
            "step": "str",
            "error_code": "str",
            "detail": "object",
            "observed_gen": "int",
            "serving_release": "str",
            "inventory": "object",
            "proof_kind": "str",
            # The gen the running job works on (rev 14); left out when no job runs.
            "job_gen": "int",
            # The running engine container's image digest as the launcher reads it; "" when no
            # engine runs (training, emptied) or the box has no launcher. A self-report between
            # proofs: the attested binding-2 evidence is what proves it.
            "engine_digest": "str",
        },
        optional=frozenset(
            {
                "observed_gen",
                "serving_release",
                "inventory",
                "proof_kind",
                "job_gen",
                "engine_digest",
            }
        ),
    ),
    # `urls` / `urls_expires_at`: short-lived signed links to the release's ciphertext, wrapped to
    # the box (then `ciphertext_base_url` is not used); `weights_urls` renews them when the box
    # asks with `weights_urls_request`.
    "weights_key": MessageSpec(
        "platform",
        {
            "model_release_id": "str",
            "epk": "str",
            "nonce": "str",
            "ct": "str",
            "urls": "object",
            "urls_expires_at": "int",
        },
        optional=frozenset({"urls", "urls_expires_at"}),
    ),
    "weights_urls": MessageSpec(
        "platform", {"model_release_id": "str", "urls": "object", "expires_at": "int"}
    ),
    "weights_urls_request": MessageSpec("box", {"model_release_id": "str"}),
    # A re-ask (`hf_ticket_request`, `weights_urls_request`) is granted only after a fresh proof:
    # the platform sends `grant_challenge`, the box answers `evidence` bound to the release, then
    # the grant or `grant_refused` (code: window_over, not_proven, release_retired).
    "grant_challenge": MessageSpec(
        "platform", {"model_release_id": "str", "nonce": "str", "expires_at": "int"}
    ),
    "grant_refused": MessageSpec("platform", {"model_release_id": "str", "code": "str"}),
    # Private Hugging Face weights: the OIDC ticket, wrapped to the box's kex key like
    # `weights_key` (`ticket` holds epk, nonce, ct). The box asks again with
    # `hf_ticket_request` when its Hugging Face token runs out mid-download.
    "hf_ticket": MessageSpec(
        "platform", {"model_release_id": "str", "ticket": "object", "expires_at": "int"}
    ),
    "hf_ticket_request": MessageSpec("box", {"model_release_id": "str"}),
    # `to` (training_rev 2): "ops" (the default) or "training", a session in the training
    # container (box_protocol_v1.md "Training access"; shapes in protocol/training.py).
    "ssh_open": MessageSpec(
        "platform", {"session_id": "str", "to": "str"}, optional=frozenset({"to"})
    ),
    "ssh_data": MessageSpec("both", {"session_id": "str", "data": "str"}),
    "ssh_close": MessageSpec("both", {"session_id": "str", "reason": "str"}),
    # training_rev 3: credit for a training session's box-to-laptop bytes (protocol/training.py).
    "ssh_window": MessageSpec("platform", {"session_id": "str", "bytes": "int"}),
    "ssh_recording": MessageSpec(
        "box", {"session_id": "str", "part": "int", "final": "bool", "data": "str"}
    ),
    # Training access (training_rev 2): the allow-list and the host certificate come from the
    # platform under the control key, bound to this box by `to`; the box sends its per-job host key.
    "training_keys": MessageSpec(
        "platform", {"target_gen": "int", "list_seq": "int", "keys": "object", "to": "str"}
    ),
    "training_host_key": MessageSpec("box", {"target_gen": "int", "host_key": "str"}),
    "training_host_cert": MessageSpec(
        "platform", {"target_gen": "int", "cert": "str", "to": "str"}
    ),
    "cache_report": MessageSpec("box", {"held": "str_list", "dropped": "str_list"}),
    # The engine's guarded log, all of it, start-up and serving: lines `seq`,
    # `seq`+1, ... of supervisor run `run`.
    "engine_log": MessageSpec("box", {"run": "str", "seq": "int", "lines": "str_list"}),
    # Customer attestation. `keys` follows an end-to-end rotation. `attest` is a hub message
    # signed like `request` (on an encrypted line the sig is empty and is not checked).
    "keys": MessageSpec("box", {"e2e_key": "str", "not_after": "int"}),
    # switch_evidence is accepted and has no effect: a customer proof carries no GPU evidence
    # (the GPUs were proven at the join) unless `gpu_evidence` is "fresh" (BX-27, spec "Fresh GPU
    # evidence on request"), sent only to a box that declared customer_gpu.
    "attest": MessageSpec(
        "platform",
        {"nonce": "str", "switch_evidence": "str", "gpu_evidence": "str"},
        optional=frozenset({"switch_evidence", "gpu_evidence"}),
    ),
    "attest_result": MessageSpec(
        "box",
        {
            "attestation": "str",
            "info": "str",
            "gpu": "str",
            "keyset_digest": "str",
            "card": "str",
            "error": "str",
            "nonce": "str",
            "operator_attested": "object",
            "gpu_error": "str",
        },
        optional=frozenset(
            {
                "attestation",
                "info",
                "gpu",
                "keyset_digest",
                "card",
                "error",
                "nonce",
                "operator_attested",
                "gpu_error",
            }
        ),
    ),
}

OPERATOR_ATTESTED_FORMAT = "trishool-operator-attested-v1"
_KEYSET_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}\Z")
_ATTEST_OK = frozenset({"attestation", "info", "gpu", "keyset_digest"})
# switch_evidence on challenge, attest and the recheck / load_model args (absent: required).
SWITCH_EVIDENCE_MODES = frozenset({"required", "learn"})
# attest.gpu_evidence's one value, and attest_result.gpu_error's codes (spec "Fresh GPU evidence
# on request").
GPU_EVIDENCE_FRESH = "fresh"
GPU_ERRORS = frozenset({"gpu_busy", "gpu_unavailable"})

# The only nonce an attest_result may echo: what a well-formed attest carries.
_ATTEST_NONCE = re.compile(r"^[0-9a-f]{64}\Z")

# Platform messages signed by the control key; every other platform message by the line key.
CONTROL_SIGNED = frozenset(
    {
        "challenge",
        "admitted",
        "refused",
        "order",
        "weights_key",
        "hf_ticket",
        "weights_urls",
        "grant_challenge",
        "grant_refused",
        "training_keys",
        "training_host_cert",
    }
)

_TRAINING_TYPES = frozenset(
    {"ssh_open", "ssh_window", "training_keys", "training_host_key", "training_host_cert"}
)

ENVELOPE_KEYS = frozenset({"v", "type", "seq", "body", "sig"})


@dataclass(frozen=True)
class Envelope:
    type: str
    seq: int
    body: dict[str, Any]
    raw: dict[str, Any]


def signing_role(message_type: str, sender: Sender) -> KeyRole:
    """Which key signs this message when `sender` sends it."""
    if sender == "box":
        return "session"
    return "control" if message_type in CONTROL_SIGNED else "line"


def canonical(message: dict[str, Any]) -> bytes:
    """The bytes that are signed: the message without `sig`, keys sorted, no spaces."""
    return canonical_json({key: value for key, value in message.items() if key != "sig"})


def canonical_json(value: Any) -> bytes:
    """Any JSON value as canonical bytes: keys sorted, no spaces, UTF-8, no NaN."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def encode(message: dict[str, Any]) -> bytes:
    return json.dumps(message, separators=(",", ":"), ensure_ascii=False).encode()


def parse(raw: bytes | str, *, sender: Sender) -> Envelope:
    """Checks shape only (cheap). The caller verifies the signature next."""
    if len(raw) > MAX_FRAME_BYTES:
        raise ProtocolError("frame_too_large")
    try:
        message = json.loads(raw, parse_float=_refuse_float, parse_constant=_refuse_float)
    except ProtocolError:
        raise
    except (ValueError, RecursionError):
        raise ProtocolError("bad_frame") from None
    if not isinstance(message, dict):
        raise ProtocolError("bad_frame")
    if set(message) != ENVELOPE_KEYS:
        raise ProtocolError("bad_field", "envelope keys")
    if message["v"] != VERSION:
        raise ProtocolError("bad_version")
    spec = MESSAGES.get(message["type"]) if isinstance(message["type"], str) else None
    if spec is None:
        raise ProtocolError("unknown_type")
    if spec.sender not in (sender, "both"):
        raise ProtocolError("wrong_direction")
    if not _is_int(message["seq"]) or message["seq"] < 1:
        raise ProtocolError("bad_field", "seq")
    if not isinstance(message["sig"], str):
        raise ProtocolError("bad_field", "sig")
    check_body(message["type"], message["body"])
    return Envelope(type=message["type"], seq=message["seq"], body=message["body"], raw=message)


MAX_DISK_MODELS = 64
_MODEL_FOLDER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def is_model_folder(name: str) -> bool:
    """Whether a model folder name can go on the wire (`disk_models`, `inventory`)."""
    return _MODEL_FOLDER.fullmatch(name) is not None


def is_partial_name(name: str) -> bool:
    """Whether an unfinished download's name can go in a status `inventory`."""
    return _partial_name_ok(name)


def _check_disk_models(models: dict[str, Any]) -> None:
    """{model folder: bytes}: plain folder names, whole bytes >= 0, a bounded count."""
    if len(models) > MAX_DISK_MODELS:
        raise ProtocolError("bad_field", "disk_models")
    for name, size in models.items():
        good_size = isinstance(size, int) and not isinstance(size, bool) and size >= 0
        if not _MODEL_FOLDER.fullmatch(name) or not good_size:
            raise ProtocolError("bad_field", "disk_models")


def _check_inventory(inventory: dict[str, Any]) -> None:
    """{folders: {model folder: bytes}, partials: [{name, bytes, active}], free_bytes}."""
    folders, partials = inventory.get("folders"), inventory.get("partials")
    free = inventory.get("free_bytes")
    if (
        set(inventory) != {"folders", "partials", "free_bytes"}
        or not isinstance(folders, dict)
        or not isinstance(partials, list)
        or len(partials) > MAX_PARTIALS
        or not _has_type(free, "int")
    ):
        raise ProtocolError("bad_field", "inventory")
    _check_disk_models(folders)
    for partial in partials:
        if (
            not isinstance(partial, dict)
            or set(partial) != {"name", "bytes", "active"}
            or not _partial_name_ok(partial["name"])
            or not _has_type(partial["bytes"], "int")
            or not isinstance(partial["active"], bool)
        ):
            raise ProtocolError("bad_field", "inventory")


# The box-state level this box supports (vectors rev 16): 1 = target_gen, clean and the status
# fields; 2 = also clean with reset (staff "Empty this box").
BOX_STATE_LEVEL = 2


def _check_declared_box_state(declared: dict[str, Any]) -> None:
    """The box-state keys of `hello.declared`, when present: whole numbers >= 0. `box_state` is a
    level (vectors rev 16): 0 means no box state, a newer box may declare more; this box sends
    BOX_STATE_LEVEL. The rest of `declared` is checked by its own shape on each side."""
    for name in (
        "box_state",
        "gpu_fault_xid",
        "switch_evidence",
        "binding",
        "customer_gpu",
        "served_aliases",
        "served_name_update",
    ):
        if name in declared and not _has_type(declared[name], "int"):
            raise ProtocolError("bad_field", f"declared.{name}")


ADMISSION_CHECKS = frozenset({"state", "in_flight", "engine_queue", "kv_fit"})
ADMISSION_COUNTS = frozenset({"would_refuse", "refused"})
ADMISSION_REASONS = ADMISSION_CHECKS


def _admission_ok(value: Any) -> bool:
    """`{check: {would_refuse: int, refused: int}}`, known checks, counts >= 0."""
    if not isinstance(value, dict) or not set(value) <= ADMISSION_CHECKS:
        return False
    for counts in value.values():
        if not isinstance(counts, dict) or set(counts) != ADMISSION_COUNTS:
            return False
        for count in counts.values():
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                return False
    return True


def _check_refusal_detail(body: dict[str, Any]) -> None:
    """A `failed` carries admission detail only beside `overloaded`, with a known reason."""
    detail = [
        name
        for name in ("reason", "prompt_tokens", "cached_tokens", "retry_hint_ms")
        if name in body
    ]
    if detail and body["code"] != "overloaded":
        raise ProtocolError("bad_field", detail[0])
    if "reason" in body and body["reason"] not in ADMISSION_REASONS:
        raise ProtocolError("bad_field", "reason")
    _check_effort_detail(body)
    for name in ("prompt_tokens", "cached_tokens", "retry_hint_ms"):
        if name in body and body[name] < 0:
            raise ProtocolError("bad_field", name)


# The reasoning_effort levels the protocol knows (box_protocol_v1.md "Reasoning effort levels").
EFFORT_LEVELS = frozenset({"none", "minimal", "low", "medium", "high", "max"})
EFFORT_PARAMS = frozenset({"reasoning_effort", "reasoning.effort"})
EFFORT_DISABLED = "reasoning_effort_disabled"


def _check_effort_detail(body: dict[str, Any]) -> None:
    """A `failed` names the refused level and its field only beside reasoning_effort_disabled,
    and then always both, each a known value."""
    named = [name for name in ("effort", "effort_param") if name in body]
    if body["code"] != EFFORT_DISABLED:
        if named:
            raise ProtocolError("bad_field", named[0])
        return
    if body.get("effort") not in EFFORT_LEVELS:
        raise ProtocolError("bad_field", "effort")
    if body.get("effort_param") not in EFFORT_PARAMS:
        raise ProtocolError("bad_field", "effort_param")


def _partial_name_ok(name: Any) -> bool:
    if not isinstance(name, str) or not name.endswith(".partial") or len(name) > MAX_PARTIAL_NAME:
        return False
    segments = name.split("/")
    return all(_PARTIAL_SEGMENT.fullmatch(s) and s not in (".", "..") for s in segments)


def check_body(message_type: str, body: Any) -> None:
    spec = MESSAGES[message_type]
    required = set(spec.fields) - set(spec.optional)
    if not isinstance(body, dict) or not required <= set(body) <= set(spec.fields):
        raise ProtocolError("bad_field", "body keys")
    for name in body:
        if not _has_type(body[name], spec.fields[name]):
            raise ProtocolError("bad_field", name)
    if message_type == "failed":
        _check_refusal_detail(body)
    if message_type == "e2e_request" and "reasoning_efforts" in body:
        levels = body["reasoning_efforts"]
        if not set(levels) <= EFFORT_LEVELS or len(set(levels)) != len(levels):
            raise ProtocolError("bad_field", "reasoning_efforts")
    if message_type == "heartbeat" and "kv_cache_pct" in body and body["kv_cache_pct"] > 100:
        raise ProtocolError("bad_field", "kv_cache_pct")
    if message_type == "heartbeat" and body.get("gpu_xid_source", "none") not in XID_SOURCES:
        raise ProtocolError("bad_field", "gpu_xid_source")
    if message_type == "heartbeat":
        digest = body.get("settings_digest")
        if digest is not None and not _DIGEST.fullmatch(digest):
            raise ProtocolError("bad_field", "settings_digest")
        if "step" in body and body["step"] not in HEARTBEAT_STEPS:
            raise ProtocolError("bad_field", "step")
        if "engine_phase" in body and body["engine_phase"] not in ENGINE_PHASES:
            raise ProtocolError("bad_field", "engine_phase")
        if "admission" in body and not _admission_ok(body["admission"]):
            raise ProtocolError("bad_field", "admission")
        if body.get("admission_ms", 0) < 0:
            raise ProtocolError("bad_field", "admission_ms")
        for name in (*HEALTH_FIELDS, *FEATURE_FIELDS, *STEP_BYTES, *HASH_BYTES, *ENGINE_BYTES):
            value = body.get(name)
            if isinstance(value, int) and (value < 0 or (name.endswith("_pct") and value > 100)):
                raise ProtocolError("bad_field", name)
        if "disk_models" in body:
            _check_disk_models(body["disk_models"])
    if message_type == "hello":
        _check_declared_box_state(body["declared"])
    if message_type in ("challenge", "attest") and body.get("switch_evidence", "required") not in (
        SWITCH_EVIDENCE_MODES
    ):
        raise ProtocolError("bad_field", "switch_evidence")
    fresh = body.get("gpu_evidence", GPU_EVIDENCE_FRESH) if message_type == "attest" else None
    if fresh not in (None, GPU_EVIDENCE_FRESH):
        raise ProtocolError("bad_field", "gpu_evidence")
    if message_type == "cache_report":
        _check_fingerprints(body)
    if message_type == "engine_log":
        _check_engine_log(body)
    if message_type == "status":
        engine = body["detail"].get("engine")
        if "engine" in body["detail"]:
            _check_engine(engine)
        if "inventory" in body:
            _check_inventory(body["inventory"])
        serving = body.get("serving_release", "")
        if serving and not _MODEL_FOLDER.fullmatch(serving):
            raise ProtocolError("bad_field", "serving_release")
        if body.get("proof_kind", "nras") not in PROOF_KINDS:
            raise ProtocolError("bad_field", "proof_kind")
        if body.get("job_gen", 0) < 0:
            raise ProtocolError("bad_field", "job_gen")
        engine_digest = body.get("engine_digest", "")
        if engine_digest and not ENGINE_DIGEST.fullmatch(engine_digest):
            raise ProtocolError("bad_field", "engine_digest")
    if message_type == "admitted":
        _check_admitted(body)
    if message_type == "attest_result":
        _check_attest_result(body)
    if message_type in _TRAINING_TYPES:
        training.check(message_type, body)


def without_floats(value: Any) -> Any:
    """A copy of a JSON value that is safe to send: whole floats become integers, any other
    float becomes its text. Only used on outside data (attestation blobs) the box relays."""
    if isinstance(value, float):
        return int(value) if value.is_integer() else repr(value)
    if isinstance(value, dict):
        return {key: without_floats(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [without_floats(item) for item in value]
    return value


def _has_type(value: Any, field_type: FieldType) -> bool:
    match field_type:
        case "int":
            return _is_int(value) and value >= 0
        case "str":
            return isinstance(value, str)
        case "bool":
            return isinstance(value, bool)
        case "object":
            return isinstance(value, dict)
        case "str_list":
            return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _refuse_float(_text: str) -> None:
    raise ProtocolError("bad_field", "floats are not allowed")


def _check_fingerprints(body: dict[str, Any]) -> None:
    pattern = re.compile(FINGERPRINT)
    for name in ("held", "dropped"):
        items = body[name]
        if len(items) > MAX_FINGERPRINTS or any(pattern.fullmatch(item) is None for item in items):
            raise ProtocolError("bad_field", name)


def engine_log_line(ts_ms: int, text: str) -> str:
    """One `engine_log` line: the unix time in milliseconds, a space, the guarded text."""
    return f"{ts_ms:013d} {text}"[:MAX_ENGINE_LOG_LINE]


def _check_engine_log(body: dict[str, Any]) -> None:
    if not _ENGINE_LOG_RUN.fullmatch(body["run"]):
        raise ProtocolError("bad_field", "run")
    if body["seq"] < 1:
        raise ProtocolError("bad_field", "seq")
    lines = body["lines"]
    if not 1 <= len(lines) <= MAX_ENGINE_LOG_LINES or any(
        len(line) > MAX_ENGINE_LOG_LINE or not _ENGINE_LOG_LINE.match(line) for line in lines
    ):
        raise ProtocolError("bad_field", "lines")


def _check_admitted(body: dict[str, Any]) -> None:
    enc = body.get("enc", "aes-256-gcm")
    if enc not in ("aes-256-gcm", "none"):
        raise ProtocolError("bad_field", "enc")
    if "line_kex" not in body:
        return
    from trishool_miner.protocol.signing import from_text

    try:
        raw = from_text(body["line_kex"])
    except ProtocolError:
        raise ProtocolError("bad_field", "line_kex") from None
    if len(raw) != 32:
        raise ProtocolError("bad_field", "line_kex")


def _check_attest_result(body: dict[str, Any]) -> None:
    # `nonce` echoes the attest's nonce, with a proof or an error, so the hub matches the answer
    # to its request exactly (night9, 8 Dec), not by order.
    if "nonce" in body and not _ATTEST_NONCE.fullmatch(body["nonce"]):
        raise ProtocolError("bad_field", "nonce")
    keys = set(body) - {"nonce"}
    # `gpu_error` only beside a proof whose `gpu` is "" (spec "Fresh GPU evidence on request").
    if "gpu_error" in keys:
        if body["gpu_error"] not in GPU_ERRORS or body.get("gpu") != "" or "error" in keys:
            raise ProtocolError("bad_field", "gpu_error")
        keys.discard("gpu_error")
    if keys == {"error"}:
        if body["error"] == "":
            raise ProtocolError("bad_field", "error")
        return
    # `card` is optional so boxes from before it still parse; a box built now always sends it.
    # `operator_attested` comes only from a box with no TEE, and only with all proof fields empty.
    if "operator_attested" in keys and not _operator_attested_ok(body):
        raise ProtocolError("bad_field", "operator_attested")
    if keys - {"card", "operator_attested"} == _ATTEST_OK and _KEYSET_DIGEST.fullmatch(
        body["keyset_digest"]
    ):
        return
    raise ProtocolError("bad_field", "body keys")


def _operator_attested_ok(body: dict[str, Any]) -> bool:
    proof = body["operator_attested"]
    return (
        set(proof) == {"format", "box_key", "sig"}
        and proof["format"] == OPERATOR_ATTESTED_FORMAT
        and all(isinstance(proof[name], str) and proof[name] for name in ("box_key", "sig"))
        and body.get("attestation") == body.get("info") == body.get("gpu") == ""
    )


def _check_engine(engine: Any) -> None:
    names = ("name", "version", "block_tokens", "capacity_tokens", "cache_events")
    if not isinstance(engine, dict) or set(engine) != set(names):
        raise ProtocolError("bad_field", "engine")
    if engine["name"] not in ENGINE_NAMES or not isinstance(engine["version"], str):
        raise ProtocolError("bad_field", "engine")
    if engine["version"] == "" or not _is_int(engine["block_tokens"]) or engine["block_tokens"] < 1:
        raise ProtocolError("bad_field", "engine")
    if not _is_int(engine["capacity_tokens"]) or engine["capacity_tokens"] < 1:
        raise ProtocolError("bad_field", "engine")
    if not isinstance(engine["cache_events"], bool):
        raise ProtocolError("bad_field", "engine")
