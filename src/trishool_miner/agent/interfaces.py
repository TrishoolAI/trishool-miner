from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from trishool_miner.protocol.request_rules import Rules

SendFn = Callable[
    [str, dict[str, Any]], Awaitable[None]
]  # (type, body) -> signed + sent on the line; raises LineDownError if not connected


class LineDownError(Exception): ...


class NotQuietError(Exception):
    """No quiet moment (no answer in flight) came in time for a full GPU proof."""


@dataclass(frozen=True)
class PrefixCut:
    """One fingerprint and the part of the request it covers. `fp` is not reversible to text."""

    fp: str
    msg: int
    end: int


@dataclass
class ChatRequest:
    """A customer request as the box runs it, taken from a `request` payload."""

    request_id: str
    params: dict[str, Any]
    messages: list[dict[str, Any]]
    cache_salt: str
    client_nonce: str | None = None
    # Whose salt `cache_salt` is: "account" (the platform's per-account salt alone) or
    # "account_and_customer" (mixed with a sealed request's own salt). The receipt's `cache`
    # block is made from this and the salt actually put on the engine request.
    cache_scope: str = "account"
    prefix: tuple[PrefixCut, ...] = ()
    e2e_response_pk: bytes | None = None
    e2e_stream: bool = False
    # v1.2: a sealed stream sends delta pieces (reasoning, tool calls, finish), as asked.
    e2e_delta: bool = False
    # Receipt v2: the platform's receipt context (only to a box that declared v2), the hash of
    # what the box received (a plain payload, or a sealed request's opened plaintext), and a
    # sealed request's end-to-end proof.
    receipt_context: dict[str, Any] | None = None
    received_sha256: str = ""
    e2ee_proof: dict[str, Any] | None = None
    # The platform's time limit for this answer, in seconds (box_protocol_v1.md "Answer time
    # limit"); None keeps the box's own limit.
    time_limit_s: int | None = None
    # The platform marked this request resume (box_protocol_v1.md "Resuming an answer"): only
    # then may continue_final_message reach the engine.
    resume: bool = False
    # The model's request rules the platform sent with this request (box_protocol_v1.md
    # "Request gate"); None: none were sent.
    rules: Rules | None = None
    # Admission (box_protocol_v1.md "Admission"): the cheap checks already ran before a sealed
    # request was opened, and a sealed capsule is marked used only once admitted.
    prechecked: bool = False
    claim: Callable[[], bool] | None = None
    # Granted by the gateway on an approved research request only.
    activation_capture: bool = False


@dataclass
class ReceiptContext:
    server_id: str
    worker_id: str
    attestation_id: str
    box_release_id: str
    patch_id: str | None
    model_release_id: str
    weights_manifest_hash: str
    # The current keyset card's digest (sha256:<hex>), named by ACI receipts; None before one.
    keyset_digest: str | None = None
    # Merkle root (hex) of the Hugging Face weights served; None for a wenc release.
    weights_root: str | None = None
    # served.tee: the label the box's last proof carried (`dstack-tdx`, `dstack-gcp-tdx+nvidia-cc`,
    # `none` on an operator-attested box). None: nothing proven, and a TEE box signs no v2 receipt.
    served_tee: str | None = None


class Engine(Protocol):
    model_release_id: str | None
    engine_settings: dict[str, Any]  # what the running generation was started with

    async def start(
        self, model_dir: Path, model_release_id: str, engine_settings: dict[str, Any]
    ) -> None: ...
    async def restart(self, reason: str) -> None: ...
    async def stop(self, timeout_s: float) -> None: ...  # process gone; raises EngineError
    async def wait_ready(self, timeout_s: float) -> None: ...  # raises EngineError on timeout/crash
    async def is_ready(self) -> bool: ...
    def exit_error(self) -> str | None: ...  # engine_crash once the process has exited
    async def served_model(self) -> str | None: ...
    async def serving_release(self) -> str: ...  # its model folder, from the engine; "" if none


class Server(Protocol):  # request serving + receipts
    in_flight: int
    accepting: bool

    async def handle(self, req: ChatRequest, send: SendFn) -> None: ...  # chunk, then done/failed
    def cancel(self, request_id: str) -> None: ...  # stop one answer; nothing more is sent for it
    async def drain(self, deadline_s: float) -> None: ...  # stop accepting, wait, then interrupt
    def resume(self) -> None: ...  # accept again (after drain is lifted)
    # no answer in flight and none accepted while open; NotQuietError if none within wait_s
    def quiet_moment(self, wait_s: float) -> AbstractAsyncContextManager[None]: ...
