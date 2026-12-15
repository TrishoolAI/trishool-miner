"""Per-request receipts, version 2 (`kind: trishool-receipt`, `v: 2`): the v1 facts plus the
request and answer hashes, the caller's signature, how the request was served and, for a sealed
request, the box's end-to-end proof. Signed by the session key over the canonical JSON of the
receipt without `signature`. A box sends v2 only for a request that carries a `receipt` context
(it declared `receipt_versions` with 2); otherwise it signs v1 as before."""

from __future__ import annotations

import hashlib
import secrets
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from . import signing
from .messages import canonical_json

KIND = "trishool-receipt"
VERSION = 2
SCHEME = "mlkem768-hkdf-sha256-chacha20poly1305-gzip"
_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def new_receipt_id() -> str:
    """A receipt id for a request whose context named none: "rcpt-" + 26 base32 characters."""
    return "rcpt-" + "".join(secrets.choice(_CROCKFORD) for _ in range(26))


class AnswerHash:
    """resp_sha256, kept incrementally: SHA-256 over choice 0's answer text (every
    delta.content, in order), then "\\n", then the canonical JSON of its joined tool calls
    ([] when none). Reasoning is not covered. Add each engine event's JSON object."""

    def __init__(self) -> None:
        self._text = hashlib.sha256()
        self._tools: dict[int, dict[str, Any]] = {}

    def add(self, event: dict[str, Any]) -> None:
        choices = event.get("choices")
        for choice in choices if isinstance(choices, list) else []:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            content = delta.get("content")
            if isinstance(content, str):
                self._text.update(content.encode())
            calls = delta.get("tool_calls")
            for call in calls if isinstance(calls, list) else []:
                if isinstance(call, dict):
                    self._join(call)

    def _join(self, call: dict[str, Any]) -> None:
        index = call.get("index", 0)
        index = index if isinstance(index, int) else 0
        joined = self._tools.setdefault(
            index,
            {
                "index": index,
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            },
        )
        if isinstance(call.get("id"), str) and call["id"]:
            joined["id"] = call["id"]
        if isinstance(call.get("type"), str) and call["type"]:
            joined["type"] = call["type"]
        function = call.get("function")
        if isinstance(function, dict):
            for part in ("name", "arguments"):
                if isinstance(function.get(part), str):
                    joined["function"][part] += function[part]

    def hexdigest(self) -> str:
        digest = self._text.copy()
        tools = [self._tools[index] for index in sorted(self._tools)]
        digest.update(b"\n" + canonical_json(tools))
        return digest.hexdigest()


def answer_sha256(text: str, tool_calls: list[dict[str, Any]] | None = None) -> str:
    """The same hash from a whole answer: message.content and message.tool_calls."""
    answer = AnswerHash()
    answer.add(
        {"choices": [{"index": 0, "delta": {"content": text, "tool_calls": tool_calls or []}}]}
    )
    return answer.hexdigest()


def sealed_proof(
    *, blob: bytes, ct: bytes, response_pk: bytes, e2e_public_key: bytes
) -> dict[str, Any]:
    """The receipt's e2ee object for a request this box opened."""
    return {
        "scheme": SCHEME,
        "e2ee_key_id": "mlkem768:" + hashlib.sha256(e2e_public_key).hexdigest()[:32],
        "kem_ct_sha256": hashlib.sha256(ct).hexdigest(),
        "request_blob_sha256": hashlib.sha256(blob).hexdigest(),
        "response_key_sha256": hashlib.sha256(response_pk).hexdigest(),
        "response_sealed": True,
    }


CACHE_SCOPES = ("account", "account_and_customer", "none")


def cache_block(engine_salt: str | None, scope: str) -> dict[str, Any]:
    """The receipt's `cache` block from the salt actually put on the engine request: no salt
    is scope "none" (never claimed salted), whatever the request said its scope was."""
    if not engine_salt:
        return {"salted": False, "scope": "none"}
    if scope not in CACHE_SCOPES or scope == "none":
        raise ValueError(f"unknown cache scope {scope!r}")
    return {"salted": True, "scope": scope}


def _text(context: dict[str, Any], name: str, otherwise: str) -> str:
    value = context.get(name)
    return value if isinstance(value, str) and value else otherwise


def build_receipt_v2(
    *,
    context: dict[str, Any],
    request_id: str,
    server_id: str,
    attestation_id: str,
    box_release_id: str,
    model: str,
    model_release_id: str,
    weights_manifest_hash: str,
    tokens: tuple[int, int, int],
    times: dict[str, int | None],
    outcome: str,
    finish_reason: str | None,
    req_sha256: str,
    resp_sha256: str,
    e2ee: dict[str, Any] | None,
    tee: str,
    keyset_digest: str | None,
    trust: str = "hardware",
    private_key: Ed25519PrivateKey,
    toploc_commitment: str | None = None,
    cache: dict[str, Any] | None = None,
    weights_root: str | None = None,
) -> dict[str, Any]:
    """`context` is what the platform passed with the request (receipt_id, request_id,
    endpoint, req_sha256 for a plain request, caller); `req_sha256` is the box's own hash, used
    for a sealed request and when the context has none. `cache` is how the box salted the
    engine's prefix cache (cache_block); left out of the receipt when None. `weights_root` is
    the Merkle root of Hugging Face weights; left out for a wenc release."""
    manifest = weights_manifest_hash
    if not manifest.startswith("sha256:"):
        manifest = "sha256:" + manifest
    caller = context.get("caller")
    receipt: dict[str, Any] = {
        "v": VERSION,
        "kind": KIND,
        "receipt_id": _text(context, "receipt_id", new_receipt_id()),
        "request_id": _text(context, "request_id", request_id),
        "endpoint": _text(context, "endpoint", "/v1/chat/completions"),
        "method": "POST",
        "status": 200,
        "outcome": outcome,
        "finish_reason": finish_reason,
        "served_at": times["finished_at"],
        "times": dict(times),
        "model": model,
        "model_release_id": model_release_id,
        "weights_manifest_hash": manifest,
        "usage": {
            "prompt_tokens": max(0, tokens[0]),
            "cached_tokens": max(0, tokens[1]),
            "completion_tokens": max(0, tokens[2]),
        },
        "req_sha256": req_sha256 if e2ee is not None else _text(context, "req_sha256", req_sha256),
        "resp_sha256": resp_sha256,
        "caller": caller if isinstance(caller, dict) else None,
        "served": {"zdr": True, "tee": tee, "trust": trust, "sealed": e2ee is not None},
        "box": {
            "server_id": server_id,
            "box_release_id": box_release_id,
            "attestation_id": attestation_id,
        },
        "session_id": "sha256:" + attestation_id,
        "workload_keyset_digest": keyset_digest,
        "key_id": signing.key_id(signing.public_key_bytes(private_key)),
        "e2ee": e2ee,
        "toploc_commitment": toploc_commitment,
    }
    if cache is not None:
        receipt["cache"] = dict(cache)
    if weights_root is not None:
        receipt["weights_root"] = weights_root
    receipt["signature"] = signing.to_text(private_key.sign(canonical_json(_unsigned(receipt))))
    return receipt


def _unsigned(receipt: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in receipt.items() if key != "signature"}


def signature_ok(receipt: dict[str, Any], session_pubkey: bytes) -> bool:
    """The signature and key id (format checks are the platform's verifier's)."""
    try:
        if signing.key_id(session_pubkey) != receipt["key_id"]:
            return False
        Ed25519PublicKey.from_public_bytes(session_pubkey).verify(
            signing.from_text(receipt["signature"]), canonical_json(_unsigned(receipt))
        )
    except (InvalidSignature, ValueError, KeyError, TypeError):
        return False
    return True


def plain_sha256(payload: str) -> str:
    """A plain request's own hash when the platform sent none: the payload text it received."""
    return hashlib.sha256(payload.encode()).hexdigest()
