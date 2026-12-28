"""Customer end-to-end seal. The hub copies this layout; it does not rebuild it.

Request and whole-answer blobs are ``ct (1088) || nonce (12) || ciphertext || tag (16)``.
``ct`` is an ML-KEM-768 ciphertext. The ChaCha20-Poly1305 nonce is the 12 bytes after it,
and the tag is the last 16 bytes. HKDF-SHA256 uses salt ``ct[:16]``, length 32, and one
info label per job. Bodies that are gzipped use the gzip wrapper (wbits 16 + 15). Stream
pieces are not gzipped: ``nonce (12) || ciphertext || tag (16)``.

The byte layout matches the public ``chutes-api`` script ``scripts/test_e2e_client.py``
(standard base64, gzip of the JSON, HKDF salt and the three info labels, empty AEAD data).
That client was not executed. The public ``chutes`` ``entrypoint/run.py`` does not contain
this seal.

Nothing in this module is written to a log.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from secrets import token_bytes
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.mlkem import (
    MLKEM768PrivateKey,
    MLKEM768PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import signing
from trishool_miner.protocol.keyset import E2E_PUBLIC_BYTES
from trishool_miner.protocol.messages import MAX_FRAME_BYTES
from trishool_miner.protocol.receipt_v2 import sealed_proof

MLKEM768_CT_BYTES = 1088
# Arrays and objects nested deeper than this in a whole request are refused, as the customer's
# fault, before the engine sees it: the most the platform can allow in one value (1024) plus the
# request's own levels around a value, so the box never refuses what the platform let through.
# Python's json gives RecursionError (not ValueError) somewhere past ~10,000.
MAX_BODY_DEPTH = 1024 + 8
NONCE_BYTES = 12
TAG_BYTES = 16
INFO_REQ = b"e2e-req-v1"
INFO_RESP = b"e2e-resp-v1"
INFO_STREAM = b"e2e-stream-v1"
# v1.1: the sealed stream's end piece has its own key, so the text pieces' numbers are unchanged.
INFO_STREAM_END = b"e2e-stream-end-v1.1"
DONE_TEXT = "[DONE]"
# v1.2: a sealed body with `"e2e_delta": true` asks for delta pieces on a stream. A delta piece's
# plaintext is this byte, which never starts (or appears in) UTF-8 text, then the compact JSON of
# `{"delta": {...}, "finish_reason": ...}`. Every other piece is token text, as in v1.
DELTA_MARK = b"\xff"
DELTA_FIELD = "e2e_delta"


class E2EError(Exception):
    """A sealed request the box will not serve. ``code`` is the failed code. No plaintext."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class OpenerError(Exception):
    """The customer opener refused a sealed answer. ``code`` is ``skipped`` or ``missing_done``."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass
class Opened:
    """A request whose seal opened. The raw plaintext bytes are not kept."""

    body: dict[str, Any]
    plain_len: int
    response_pk: bytes
    customer_salt: str | None
    stream: bool = False
    # v1.2: the customer asked for delta pieces (reasoning, tool calls, finish) on a stream.
    delta: bool = False
    # Receipt v2: SHA-256 of the plaintext JSON opened, and the sealed request's proof hashes.
    plain_sha256: str = ""
    proof: dict[str, Any] | None = None
    # Opened with claim=False: marks the capsule used; True if it already was (e2e_replay).
    # The box calls it when the request is admitted, so a refused request can be sent again.
    claim: Callable[[], bool] | None = None


def derive_key(shared: bytes, mlkem_ct: bytes, info: bytes) -> bytes:
    """HKDF-SHA256, 32 bytes, salt ``mlkem_ct[:16]``."""
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=mlkem_ct[:16], info=info).derive(shared)


def gunzip_capped(data: bytes, limit: int = MAX_FRAME_BYTES) -> bytes:
    """Gzip inflate. Output past ``limit`` bytes, or a truncated member, fails closed."""
    dec = zlib.decompressobj(wbits=16 + 15)
    try:
        out = dec.decompress(data, limit + 1)
        if dec.unconsumed_tail or len(out) > limit:
            raise E2EError("e2e_open_failed")
        out += dec.flush()
    except zlib.error:
        raise E2EError("e2e_open_failed") from None
    if len(out) > limit or not dec.eof or dec.unused_data:
        raise E2EError("e2e_open_failed")
    return out


def wipe(buf: bytearray | None) -> None:
    """Zero a key buffer. A missing buffer is left alone."""
    if buf:
        buf[:] = b"\x00" * len(buf)


def _wipe(buf: bytearray | None) -> None:
    wipe(buf)


def _encapsulate(public: MLKEM768PublicKey) -> tuple[bytes, bytearray]:
    """Return ``(ciphertext, shared secret)``. The secret is a buffer the caller wipes."""
    shared, ciphertext = public.encapsulate()
    buf = bytearray(shared)
    del shared
    return ciphertext, buf


def _aead_open(key: bytes, nonce: bytes, sealed: bytes) -> bytes:
    try:
        return ChaCha20Poly1305(key).decrypt(nonce, sealed, None)
    except InvalidTag:
        raise E2EError("e2e_open_failed") from None


def _try_key(private: MLKEM768PrivateKey, ct: bytes, nonce: bytes, sealed: bytes) -> bytes | None:
    """Decapsulate and open. None when the tag does not match. Gzip errors propagate."""
    try:
        shared = private.decapsulate(ct)
    except (ValueError, TypeError):
        return None
    ss = bytearray(shared)
    del shared
    key = bytearray()
    try:
        key = bytearray(derive_key(bytes(ss), ct, INFO_REQ))
        try:
            compressed = ChaCha20Poly1305(bytes(key)).decrypt(nonce, sealed, None)
        except InvalidTag:
            return None
    finally:
        _wipe(ss)
        _wipe(key)
    return gunzip_capped(compressed)


def nests_within(value: object, limit: int) -> bool:
    """Walk without recursion, so the check itself can't run out of stack."""
    pending: list[tuple[object, int]] = [(value, 1)]
    while pending:
        item, depth = pending.pop()
        if isinstance(item, dict):
            children = item.values()
        elif isinstance(item, list):
            children = item
        else:
            continue
        if depth > limit:
            return False
        pending.extend((child, depth + 1) for child in children)
    return True


def open_request(keys: BoxKeys, blob_b64: str, now_ms: int, *, claim: bool = True) -> Opened:
    """Open a sealed request. The capsule hash is recorded only after this succeeds.

    A repeat of that capsule for the same private key raises ``e2e_replay`` and is not
    returned. A bad blob raises ``e2e_open_failed`` and does not record the capsule.
    With ``claim=False`` (admission, D10) the capsule is recorded only when the returned
    ``Opened.claim`` is called; an already recorded capsule still raises ``e2e_replay`` here.
    """
    try:
        raw = base64.b64decode(blob_b64, validate=True)
    except (ValueError, TypeError):
        raise E2EError("e2e_open_failed") from None
    if len(raw) < MLKEM768_CT_BYTES + NONCE_BYTES + TAG_BYTES:
        raise E2EError("e2e_open_failed")
    ct = raw[:MLKEM768_CT_BYTES]
    nonce = raw[MLKEM768_CT_BYTES : MLKEM768_CT_BYTES + NONCE_BYTES]
    sealed = raw[MLKEM768_CT_BYTES + NONCE_BYTES :]
    plain: bytes | None = None
    key_text = ""
    for candidate, private in keys.e2e_unwrappers(now_ms):
        opened_plain = _try_key(private, ct, nonce, sealed)
        if opened_plain is not None:
            plain = opened_plain
            key_text = candidate
            break
    if plain is None:
        raise E2EError("e2e_open_failed")
    try:
        obj = json.loads(plain)
    except (ValueError, RecursionError):
        raise E2EError("e2e_open_failed") from None
    if not nests_within(obj, MAX_BODY_DEPTH):
        raise E2EError("e2e_open_failed")
    plain_len = len(plain)
    plain_sha256 = hashlib.sha256(plain).hexdigest()
    del plain
    if not isinstance(obj, dict):
        raise E2EError("e2e_open_failed")
    pk_b64 = obj.pop("e2e_response_pk", None)
    if not isinstance(pk_b64, str):
        raise E2EError("e2e_open_failed")
    try:
        response_pk = base64.b64decode(pk_b64, validate=True)
    except (ValueError, TypeError):
        raise E2EError("e2e_open_failed") from None
    if len(response_pk) != E2E_PUBLIC_BYTES:
        raise E2EError("e2e_open_failed")
    customer: str | None = None
    if "cache_salt" in obj:
        customer = obj.pop("cache_salt")
        if not isinstance(customer, str):
            raise E2EError("e2e_open_failed")
    delta = obj.pop(DELTA_FIELD, False)
    if not isinstance(delta, bool):
        raise E2EError("e2e_open_failed")
    digest = hashlib.sha256(ct).digest()
    if claim:
        if keys.claim_ct(key_text, digest):
            raise E2EError("e2e_replay")
        claim_later = None
    else:
        if keys.seen_ct(key_text, digest):
            raise E2EError("e2e_replay")

        def claim_later() -> bool:
            return keys.claim_ct(key_text, digest)

    proof = sealed_proof(
        blob=raw, ct=ct, response_pk=response_pk, e2e_public_key=signing.from_text(key_text)
    )
    return Opened(
        body=obj,
        plain_len=plain_len,
        response_pk=response_pk,
        customer_salt=customer,
        delta=delta,
        plain_sha256=plain_sha256,
        proof=proof,
        claim=claim_later,
    )


def seal_whole(public_key: bytes, plaintext: bytes, info: bytes) -> tuple[str, bytearray]:
    """Gzip ``plaintext``, seal it, and return ``(standard base64 blob, shared secret)``.

    The caller wipes the shared secret when the answer finishes or fails. The request key
    used here is wiped before this returns.
    """
    public = MLKEM768PublicKey.from_public_bytes(public_key)
    ct, ss = _encapsulate(public)
    key = bytearray()
    try:
        key = bytearray(derive_key(bytes(ss), ct, info))
        nonce = token_bytes(NONCE_BYTES)
        sealed = ChaCha20Poly1305(bytes(key)).encrypt(nonce, gzip.compress(plaintext), None)
    except Exception:
        _wipe(ss)
        raise
    finally:
        _wipe(key)
    return base64.b64encode(ct + nonce + sealed).decode(), ss


def stream_key(public_key: bytes) -> tuple[str, bytearray, bytearray]:
    """One stream key. Returns ``(base64 ct, key, shared secret)``. The caller wipes both."""
    public = MLKEM768PublicKey.from_public_bytes(public_key)
    ct, ss = _encapsulate(public)
    key = bytearray(derive_key(bytes(ss), ct, INFO_STREAM))
    return base64.b64encode(ct).decode(), key, ss


def stream_end_key(shared: bytes, mlkem_ct: bytes) -> bytearray:
    """The end piece's key, from the stream's own ML-KEM secret. The caller wipes it."""
    return bytearray(derive_key(shared, mlkem_ct, INFO_STREAM_END))


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def seal_end(key: bytes, end: dict[str, Any]) -> str:
    """Seal the stream's one end piece. Its key is used once, so the nonce is 12 zero bytes."""
    nonce = bytes(NONCE_BYTES)
    return base64.b64encode(
        nonce + ChaCha20Poly1305(key).encrypt(nonce, canonical(end), None)
    ).decode()


def delta_piece(piece: dict[str, Any]) -> bytes:
    """A v1.2 delta piece's plaintext: ``DELTA_MARK`` then the compact JSON of ``piece``."""
    return (
        DELTA_MARK
        + json.dumps(piece, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    )


def read_piece(plain: bytes) -> str | dict[str, Any]:
    """An opened piece: token text, or a v1.2 delta piece's object."""
    if plain[:1] != DELTA_MARK:
        return plain.decode()
    piece = json.loads(plain[1:])
    if not isinstance(piece, dict):
        raise ValueError("delta piece")
    return piece


def seal_piece(key: bytes, number: int, text: str | bytes) -> str:
    """Seal one stream piece. The nonce is ``number`` as 12 big-endian bytes."""
    nonce = number.to_bytes(NONCE_BYTES, "big")
    plain = text if isinstance(text, bytes) else text.encode()
    sealed = ChaCha20Poly1305(key).encrypt(nonce, plain, None)
    return base64.b64encode(nonce + sealed).decode()


class Opener:
    """Customer steps: encapsulate and seal a request, then open the box's answer.

    This is not Chutes' closed library. ``forge_stream`` builds stream pieces so a test
    can refuse a skipped number or a missing sealed ``[DONE]``.
    """

    def __init__(self, box_public: bytes) -> None:
        self._box = MLKEM768PublicKey.from_public_bytes(box_public)
        self._resp = MLKEM768PrivateKey.generate()
        self._resp_pk = self._resp.public_key().public_bytes_raw()

    def seal_blob(self, body: dict[str, Any]) -> tuple[str, int]:
        """Seal ``body`` to the box. Returns ``(base64 blob, decompressed length)``."""
        payload = dict(body)
        payload["e2e_response_pk"] = base64.b64encode(self._resp_pk).decode()
        plain = json.dumps(payload).encode()
        ct, ss = _encapsulate(self._box)
        key = bytearray()
        try:
            key = bytearray(derive_key(bytes(ss), ct, INFO_REQ))
            nonce = token_bytes(NONCE_BYTES)
            sealed = ChaCha20Poly1305(bytes(key)).encrypt(nonce, gzip.compress(plain), None)
        finally:
            _wipe(ss)
            _wipe(key)
        return base64.b64encode(ct + nonce + sealed).decode(), len(plain)

    def open_answer(self, data: dict[str, Any]) -> dict[str, Any]:
        """Open one non-streamed ``{"e2e": ...}`` object. Raises ``E2EError`` on a bad tag."""
        try:
            raw = base64.b64decode(data["e2e"], validate=True)
        except (ValueError, TypeError, KeyError):
            raise E2EError("e2e_open_failed") from None
        if len(raw) < MLKEM768_CT_BYTES + NONCE_BYTES + TAG_BYTES:
            raise E2EError("e2e_open_failed")
        ct = raw[:MLKEM768_CT_BYTES]
        nonce = raw[MLKEM768_CT_BYTES : MLKEM768_CT_BYTES + NONCE_BYTES]
        sealed = raw[MLKEM768_CT_BYTES + NONCE_BYTES :]
        shared = self._resp.decapsulate(ct)
        ss = bytearray(shared)
        del shared
        key = bytearray()
        try:
            key = bytearray(derive_key(bytes(ss), ct, INFO_RESP))
            plain = gunzip_capped(_aead_open(bytes(key), nonce, sealed))
        finally:
            _wipe(ss)
            _wipe(key)
        obj = json.loads(plain)
        if not isinstance(obj, dict):
            raise E2EError("e2e_open_failed")
        return obj

    def open_stream(self, pieces: list[dict[str, Any]]) -> list[str | dict[str, Any]]:
        """Open a sealed stream. A skipped piece number or a missing ``[DONE]`` is refused.
        Token text comes back as ``str``, a v1.2 delta piece as its object."""
        if not pieces or "e2e_init" not in pieces[0]:
            raise OpenerError("missing_done")
        try:
            ct = base64.b64decode(pieces[0]["e2e_init"], validate=True)
        except (ValueError, TypeError):
            raise OpenerError("missing_done") from None
        shared = self._resp.decapsulate(ct)
        ss = bytearray(shared)
        del shared
        key = bytearray(derive_key(bytes(ss), ct, INFO_STREAM))
        _wipe(ss)
        texts: list[str | dict[str, Any]] = []
        expect = 0
        saw_done = False
        try:
            for ev in pieces[1:]:
                if "e2e" not in ev:
                    if "usage" in ev and not saw_done:
                        continue
                    raise OpenerError("skipped")
                if saw_done:
                    raise OpenerError("skipped")
                try:
                    raw = base64.b64decode(ev["e2e"], validate=True)
                except (ValueError, TypeError):
                    raise OpenerError("skipped") from None
                if len(raw) < NONCE_BYTES + TAG_BYTES:
                    raise OpenerError("skipped")
                nonce, sealed = raw[:NONCE_BYTES], raw[NONCE_BYTES:]
                if nonce != expect.to_bytes(NONCE_BYTES, "big"):
                    raise OpenerError("skipped")
                text = read_piece(ChaCha20Poly1305(bytes(key)).decrypt(nonce, sealed, None))
                expect += 1
                if text == DONE_TEXT:
                    saw_done = True
                else:
                    texts.append(text)
        finally:
            _wipe(key)
        if not saw_done:
            raise OpenerError("missing_done")
        return texts

    def open_stream_end(self, pieces: list[dict[str, Any]]) -> dict[str, Any] | None:
        """The v1.1 end piece opened, or None from a v1 box that sends none. A second one is
        refused; a changed one does not open."""
        ends = [piece["e2e_end"] for piece in pieces if "e2e_end" in piece]
        if not ends:
            return None
        if len(ends) > 1:
            raise OpenerError("second_end")
        try:
            ct = base64.b64decode(pieces[0]["e2e_init"], validate=True)
            raw = base64.b64decode(ends[0], validate=True)
        except (ValueError, TypeError, KeyError):
            raise E2EError("e2e_open_failed") from None
        shared = self._resp.decapsulate(ct)
        ss = bytearray(shared)
        del shared
        key = stream_end_key(bytes(ss), ct)
        _wipe(ss)
        try:
            plain = _aead_open(bytes(key), raw[:NONCE_BYTES], raw[NONCE_BYTES:])
        finally:
            _wipe(key)
        end = json.loads(plain)
        if not isinstance(end, dict):
            raise E2EError("e2e_open_failed")
        return end

    def forge_stream(
        self, pieces: list[tuple[int, str | bytes]], end: dict[str, Any] | None = None
    ) -> list[dict[str, str]]:
        """Box-shaped stream pieces sealed to this opener's response key; ``end`` puts a v1.1
        end piece before the last piece."""
        public = MLKEM768PublicKey.from_public_bytes(self._resp_pk)
        ct, ss = _encapsulate(public)
        key = bytearray(derive_key(bytes(ss), ct, INFO_STREAM))
        end_key = stream_end_key(bytes(ss), ct)
        _wipe(ss)
        out: list[dict[str, str]] = [{"e2e_init": base64.b64encode(ct).decode()}]
        try:
            for number, text in pieces:
                out.append({"e2e": seal_piece(bytes(key), number, text)})
            if end is not None:
                out.insert(len(out) - 1, {"usage": {}, "e2e_end": seal_end(bytes(end_key), end)})
        finally:
            _wipe(key)
            _wipe(end_key)
        return out
