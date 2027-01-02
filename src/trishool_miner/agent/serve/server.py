"""RequestServer: stream requests to vLLM, forward chunks on the line, sign receipts.

Token accounting (OpenAI usage semantics): input = prompt_tokens (cached tokens included),
cached_input = prompt_tokens_details.cached_tokens, output = completion_tokens, all as counted by
the engine. If the engine's usage chunk is missing (interrupted requests): input = 0,
cached_input = 0, output = number of content/tool-call/reasoning deltas received (approximation,
one delta is normally one token).

Streaming: every engine event is forwarded whole as `data: <json>\\n\\n`, bundled by ChunkBundler
(first event at once, then at most one chunk per 50 ms); the engine's `[DONE]` is not sent.

`policy_refused` stays a known failed-code name. The box does not scan answers for it and does
not fail a request because the marker appeared.

Privacy: prompt and answer text only ever appear inside `chunk` messages. Logs carry request ids,
codes, counts and durations only.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from trishool_miner.agent.config import AgentConfig
from trishool_miner.agent.engine import engine_cmd
from trishool_miner.agent.engine.features import FeatureCounts
from trishool_miner.agent.engine.metrics import parse_metrics
from trishool_miner.agent.interfaces import (
    ChatRequest,
    LineDownError,
    NotQuietError,
    ReceiptContext,
    SendFn,
)
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.logs import event_extra, log_event
from trishool_miner.agent.name_layer import EFFORT_KEYS
from trishool_miner.protocol.messages import check_body
from trishool_miner.protocol.receipt_v2 import AnswerHash, cache_block

from . import capture, gate
from .admission import Admission, EngineNow, Refusal, answer_reserve
from .bundle import CHUNK_INTERVAL_S, ChunkBundler
from .cachemap import CacheReporter
from .glm_calls import CallGuard, UnclearCallsError, wants_guard
from .policy import (
    CustomerInputError,
    box_effort,
    engine_stream_options,
    is_bare_step,
    keep_quoted_think,
    plain_effort,
    progress_ids,
    resume_options,
    safe_params,
    tool_markup_guard,
    wants_usage,
    without_token_ids,
)
from .receipts import ReceiptBuilder
from .sealed import AnswerSeal, proof_commitment
from .sse import DONE, iter_sse

log = logging.getLogger("trishool_miner.agent.serve")

MAX_DRAIN_S = 900.0
# The platform never sets an answer longer than this (box_protocol_v1.md "Answer time limit").
MOST_TIME_LIMIT_S = 3600
FINISH_OK = ("stop", "length", "tool_calls")
MODEL_CACHE_S = 30.0
# Admission reads the engine's /metrics at most this often; a burst shares one reading and the
# bookings cover what the reading can't see yet.
ENGINE_NOW_TTL_S = 0.25
METRICS_TIMEOUT_S = 0.5
# An answer past its first-token wait with nothing shown yet is kept while the engine's token
# counters move: the counter is read, read again this much later, and the answer gets another
# first-token wait for as long as it grows.
PROGRESS_LOOK_S = 5.0
_CONTEXT_MARKERS = ("context length", "context_length", "maximum context", "too many tokens")
# A customer image the engine cannot decode. Checked only after the context markers.
_IMAGE_MARKERS = ("cannot identify image file", "while loading image data")
# What the box tells the platform for each reason it cannot answer (`failed.code`).
# `policy_refused` stays in the list and is unused: the box does not send it.
FAILED_CODES = {
    "not_serving": "overloaded",
    "draining": "overloaded",
    "proving": "overloaded",
    "not_admitted": "overloaded",
    "overloaded": "overloaded",
    "engine_unavailable": "engine_error",
    # The engine refuses the request itself, the same on every box: the customer's to fix.
    "bad_request": "invalid_request",
    "invalid_input": "invalid_input",
    "context_length_exceeded": "context_too_long",
    "policy_refused": "policy_refused",
    "e2e_replay": "e2e_replay",
    "e2e_model_mismatch": "e2e_model_mismatch",
    "e2e_header_mismatch": "e2e_header_mismatch",
    "e2e_open_failed": "e2e_open_failed",
    "e2e_not_confidential": "e2e_not_confidential",
    "request_refused": "request_refused",
}


def _now_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class _Req:
    request_id: str
    interrupt: asyncio.Event = field(default_factory=asyncio.Event)
    interrupt_reason: str | None = None
    cancelled: bool = False
    # progress
    deltas: int = 0
    first_token_at: int | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    saw_done: bool = False
    # outcome of the engine call
    http_status: int | None = None
    error_code: str | None = None  # error to report (no receipt)
    stream_broken: bool = False
    line_down: bool = False
    first_token_mono: float | None = None
    cache_armed: bool = False
    hide_usage: bool = False  # the customer turned usage off: the engine still sends it
    # Receipt v2's resp_sha256, added up as the engine's events arrive (no text is kept).
    answer: AnswerHash = field(default_factory=AnswerHash)
    model: str = ""
    # TOPLOC: the hidden-state file vLLM writes for this request, and the proof's commitment.
    toploc_name: str | None = None
    # Receipt v2's `cache` block: set from the salt this request's engine payload carried.
    cache: dict[str, Any] | None = None
    toploc_commitment: str | None = None
    # What the answer carried (counted once per request).
    saw_tool_call: bool = False
    saw_reasoning: bool = False
    saw_answer: bool = False
    completed: bool = False
    refused: bool = False  # admission turned it away: no answer, nothing counted
    chunk_id: str | None = None
    created: int | None = None


def wants_proof(params: dict[str, Any]) -> bool:
    """Engy's request field: `provider: {"require_proof": true}`."""
    provider = params.get("provider")
    return isinstance(provider, dict) and provider.get("require_proof") is True


def toploc_url(engine_base: str) -> str:
    parts = urlsplit(engine_base)
    host = parts.hostname or "engine"
    return f"{parts.scheme or 'http'}://{host}:{engine_cmd.TOPLOC_PORT}/proof"


def _has_image(messages: Any) -> bool:
    for message in messages if isinstance(messages, list | tuple) else []:
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else []:
            if isinstance(part, dict) and part.get("type") == "image_url":
                return True
    return False


def _generated_token(choice: dict[str, Any]) -> bool:
    """The engine generated a token for this choice, visible or not: a reasoning parser hides
    a model's opening think marker and leaves an empty delta, and that marker is still the
    first token (spec §Receipts). The opening role announcement (vLLM's
    `{"role": "assistant", "content": ""}`) is not a token."""
    if choice.get("finish_reason") is not None:
        return True
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        return False
    return "role" not in delta or _delta_has_token(choice)


def _step_tokens(event: dict[str, Any]) -> int:
    """How many tokens the engine says this event's step made (`return_token_ids`)."""
    choices = event.get("choices")
    return sum(
        len(choice["token_ids"])
        for choice in (choices if isinstance(choices, list) else [])
        if isinstance(choice, dict) and isinstance(choice.get("token_ids"), list)
    )


def _finished(event: dict[str, Any]) -> bool:
    choices = event.get("choices")
    return isinstance(choices, list) and any(
        isinstance(choice, dict) and choice.get("finish_reason") is not None for choice in choices
    )


def _delta_has_token(choice: dict[str, Any]) -> bool:
    delta = choice.get("delta") or {}
    return bool(
        delta.get("content")
        or delta.get("tool_calls")
        or delta.get("reasoning_content")
        or delta.get("reasoning")
    )


class RequestServer:
    def __init__(
        self,
        engine_base_url: str,
        keys: BoxKeys,
        receipt_context: Callable[[], ReceiptContext | None],
        engine_settings: Callable[[], dict[str, Any]],
        http: httpx.AsyncClient | None = None,
        first_token_timeout_s: float = 60.0,
        request_timeout_s: float = 600.0,
        progress_look_s: float = PROGRESS_LOOK_S,
        clock_ms: Callable[[], int] = _now_ms,
        max_in_flight: int = 128,
        chunk_interval_s: float = CHUNK_INTERVAL_S,
        cache: CacheReporter | None = None,
        kv_events_url: str = "tcp://engine:5557",
        operator_attested: bool = False,
    ) -> None:
        self.base = engine_base_url.rstrip("/")
        self._receipts = ReceiptBuilder(keys, operator_attested=operator_attested)
        self._ctx = receipt_context
        self._settings = engine_settings
        self.features = FeatureCounts()
        # No connection cap of the client's own: max_in_flight is the box's one limit. httpx's
        # default of 100 failed every answer past 100 as engine_error after its 10 s pool wait.
        self._http = http or httpx.AsyncClient(
            timeout=httpx.Timeout(10.0, read=None),
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=max_in_flight),
        )
        self.first_token_timeout_s = first_token_timeout_s
        self.progress_look_s = progress_look_s
        self.request_timeout_s = request_timeout_s
        self._clock = clock_ms
        self.max_in_flight = max_in_flight
        self._chunk_interval_s = chunk_interval_s
        self.in_flight = 0
        self.accepting = True
        # Set while a full GPU proof runs in a quiet moment: new answers are turned away.
        self._proving = False
        self._active: dict[int, _Req] = {}
        self._idle = asyncio.Event()
        self._idle.set()
        self._model: tuple[str, float] | None = None
        # A served name update's public name (agent/name_layer.py): answers and receipts say it;
        # the engine is still asked under its own name. None: the engine's name.
        self.public_name: str | None = None
        # A live switch's engine settings (served name update, or a load that changes only the
        # name and admission): the admission table reads them. None: the engine's own.
        self._live_settings: dict[str, Any] | None = None
        self._seq = 0
        self.cache = cache or CacheReporter(self.base, self._http, events_url=kv_events_url)
        self.admission = Admission(self._admission_settings)
        self._engine_now: tuple[float, EngineNow] | None = None

    @classmethod
    def from_config(
        cls,
        config: AgentConfig,
        keys: BoxKeys,
        receipt_context: Callable[[], ReceiptContext | None],
        engine_settings: Callable[[], dict[str, Any]],
        **kw: Any,
    ) -> RequestServer:
        return cls(
            config.engine_url,
            keys,
            receipt_context,
            engine_settings,
            max_in_flight=config.max_in_flight,
            kv_events_url=config.kv_events_url,
            operator_attested=config.tee_mode == "operator",
            **kw,
        )

    # ---- Server protocol --------------------------------------------------------------------

    def resume(self) -> None:
        self.accepting = True

    def set_public_name(self, name: str | None) -> None:
        self.public_name = name

    def set_live_settings(self, settings: dict[str, Any] | None) -> None:
        self._live_settings = settings

    def _admission_settings(self) -> dict[str, Any]:
        return self._live_settings if self._live_settings is not None else self._settings()

    def _effort_settings(self) -> dict[str, Any]:
        """The effort settings a live switch set (EFFORT_KEYS, absent ones dropped), else the
        engine's own: they are never engine flags, so they change without a restart."""
        if self._live_settings is None:
            return self._settings() or {}
        return {key: self._live_settings[key] for key in EFFORT_KEYS if key in self._live_settings}

    async def drain(self, deadline_s: float) -> None:
        self.accepting = False
        deadline_s = max(0.0, min(float(deadline_s), MAX_DRAIN_S))
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._idle.wait(), deadline_s)
        for rs in list(self._active.values()):
            rs.interrupt_reason = "drain_deadline"
            rs.interrupt.set()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._idle.wait(), 10.0)

    @property
    def is_quiet(self) -> bool:
        """No answer in flight right now."""
        return self.in_flight == 0

    @contextlib.asynccontextmanager
    async def quiet_moment(self, wait_s: float) -> AsyncIterator[None]:
        """Waits up to wait_s for no answer in flight, then turns new answers away
        (`proving`) until the block ends. It never waits by refusing work: a box that is never
        quiet in time raises NotQuietError and keeps serving."""
        try:
            await asyncio.wait_for(self._idle.wait(), wait_s)
        except TimeoutError as error:
            raise NotQuietError from error
        if self._proving or not self.is_quiet:
            raise NotQuietError
        self._proving = True
        try:
            yield
        finally:
            self._proving = False

    def time_limit_of(self, req: ChatRequest) -> float:
        """How long this answer may run: the platform's `time_limit_s`, at most the protocol's
        3600 seconds, or the box's own limit when the platform sent none."""
        if req.time_limit_s is None or req.time_limit_s < 1:
            return self.request_timeout_s
        return float(min(req.time_limit_s, MOST_TIME_LIMIT_S))

    def cancel(self, request_id: str) -> None:
        for rs in self._active.values():
            if rs.request_id == request_id:
                rs.cancelled = True
                rs.interrupt.set()

    async def precheck(self, request_id: str, *, engine_queue: bool = True) -> Refusal | None:
        """The cheap admission checks (state, in_flight, engine_queue): before a sealed request
        is opened, and first for a plain one. Decided after the one await, so the in-flight
        count read is the current one."""
        now = await self.engine_now() if engine_queue else EngineNow()
        if not self.accepting or self._proving:
            return self.admission.refuse_state(request_id)
        if self.in_flight >= self.max_in_flight:
            return self.admission.refuse_in_flight(request_id, self.in_flight, self.max_in_flight)
        return self.admission.engine_queue(request_id, now) if engine_queue else None

    async def engine_now(self) -> EngineNow:
        """The engine's queue and KV numbers, read at most every ENGINE_NOW_TTL_S."""
        mono = time.monotonic()
        if self._engine_now is not None and mono - self._engine_now[0] < ENGINE_NOW_TTL_S:
            return self._engine_now[1]
        sample = None
        try:
            response = await self._http.get(f"{self.base}/metrics", timeout=METRICS_TIMEOUT_S)
            if response.status_code == 200:
                sample = parse_metrics(response.text)
        except httpx.HTTPError:
            sample = None
        now = EngineNow()
        if sample is not None:
            used = None if sample.cache_pct is None else sample.cache_pct / 100
            now = EngineNow(sample.queued, used, sample.capacity_tokens)
        self._engine_now = (time.monotonic(), now)
        return now

    async def _engine_tokens(self) -> int | None:
        """The engine's prompt plus generated tokens since it started, read now; None when its
        /metrics page doesn't say."""
        try:
            response = await self._http.get(f"{self.base}/metrics", timeout=METRICS_TIMEOUT_S)
        except httpx.HTTPError:
            return None
        sample = parse_metrics(response.text) if response.status_code == 200 else None
        if sample is None or sample.generation_tokens_total is None:
            return None
        return sample.generation_tokens_total + (sample.prompt_tokens_total or 0)

    async def handle(self, req: ChatRequest, send: SendFn) -> None:
        rid = req.request_id
        refusal = await self.precheck(rid, engine_queue=not req.prechecked)
        if refusal is not None:
            await self.refuse(send, rid, refusal)
            return
        ctx = self._ctx()
        if ctx is None:
            await self._error(send, rid, "not_admitted")
            return
        self.cache.bind(send)
        received_at = self._clock()
        t0 = time.monotonic()
        rs = _Req(rid)
        self._seq += 1
        key = self._seq
        self._active[key] = rs
        self.in_flight += 1
        self._idle.clear()
        try:
            await self._handle(req, send, ctx, rs, received_at, t0)
            if not rs.refused:
                self._count(req, rs)
        except LineDownError:
            log_event(log, "request_aborted", request_id=rid, reason="line_down")
        finally:
            self.admission.unbook(rid)
            self._active.pop(key, None)
            self.in_flight -= 1
            if self.in_flight == 0:
                self._idle.set()

    # ---- internals --------------------------------------------------------------------------

    async def refuse(self, send: SendFn, rid: str, refusal: Refusal) -> None:
        """`failed` `overloaded`, with the refusal's detail when the release turns it on."""
        detail = refusal.fields(self.admission.current().detail)
        log_event(log, "request_error", request_id=rid, code="overloaded", check=refusal.check)
        with contextlib.suppress(LineDownError):
            await send("failed", {"request_id": rid, "code": "overloaded", **detail})

    async def _admit(
        self, req: ChatRequest, send: SendFn, rs: _Req, model: str, payload: dict[str, Any]
    ) -> bool:
        """kv_fit on the exact engine messages, then a sealed capsule is marked used (D10).
        False: refused, the answer was sent and nothing of the prompt is kept."""
        if self.admission.wants_tokens():
            started = time.monotonic()
            tools = payload.get("tools")
            tokens = await self.cache.tokenize(
                model, payload["messages"], tools if isinstance(tools, list) else None
            )
            # A capture has its own cache domain, so nothing already on the card helps it.
            reuses = bool(tokens) and not req.activation_capture
            cached = self.cache.cached_tokens(tokens) if tokens and reuses else 0
            reserve = answer_reserve(req.params, self.admission.current())
            now = await self.engine_now()
            refusal = self.admission.kv_fit(
                req.request_id,
                now,
                prompt_tokens=len(tokens) if tokens else None,
                cached_tokens=cached,
                params=req.params,
                others_running=self.in_flight - 1,
                cached_on_card=self.cache.cached_on_card(),
            )
            self.admission.note_cost(int((time.monotonic() - started) * 1000))
            if refusal is not None:
                rs.refused = True
                await self.refuse(send, req.request_id, refusal)
                return False
            if tokens:
                self.admission.book(req.request_id, len(tokens) - cached, reserve)
        if req.claim is not None and req.claim():
            rs.refused = True
            await self._error(send, req.request_id, "e2e_replay")
            return False
        return True

    async def _error(self, send: SendFn, rid: str, code: str) -> None:
        log_event(log, "request_error", request_id=rid, code=code)
        with contextlib.suppress(LineDownError):
            await send("failed", {"request_id": rid, "code": FAILED_CODES.get(code, "box_error")})

    async def _gate_refused(self, send: SendFn, rid: str, refused: gate.GateRefusedError) -> None:
        log_event(log, "request_error", request_id=rid, code="request_refused", rule=refused.rule)
        with contextlib.suppress(LineDownError):
            await send("failed", {"request_id": rid, "code": "request_refused", **refused.fields()})

    async def _handle(
        self,
        req: ChatRequest,
        send: SendFn,
        ctx: ReceiptContext,
        rs: _Req,
        received_at: int,
        t0: float,
    ) -> None:
        settings = self._settings() or {}
        model = await self._model_name(settings)
        rs.model = (self.public_name or model) if model is not None else ""
        if model is None:
            code = "e2e_model_mismatch" if req.e2e_response_pk is not None else "engine_unavailable"
            await self._error(send, req.request_id, code)
            return
        sealed = req.e2e_response_pk is not None
        try:
            engine_limit = gate.engine_image_limit(settings)
            req.params = {
                **req.params,
                **gate.check(req.params, req.messages, req.rules, engine_limit),
            }
        except gate.GateRefusedError as refused:
            await self._gate_refused(send, req.request_id, refused)
            return
        try:
            resume = resume_options(req)
            follows_plain = req.rules is not None
            effort = (
                box_effort(req.params, self._effort_settings(), follows_plain)
                if sealed
                else plain_effort(req.params, req.rules, self._effort_settings())
            )
        except CustomerInputError as refused:
            if refused.refused is not None and req.rules is not None:
                await self._gate_refused(send, req.request_id, refused.refused)
            else:
                await self._error(send, req.request_id, refused.code)
            return
        payload = {
            **safe_params(req.params),
            **resume,
            **effort,
            **tool_markup_guard(req.params),
            **progress_ids(req.params),
            "model": model,
            "messages": keep_quoted_think(
                list(req.messages), resuming=bool(resume.get("continue_final_message"))
            ),
            "stream": True,
            "n": 1,
            "stream_options": engine_stream_options(
                req.params, sealed=req.e2e_response_pk is not None
            ),
            "cache_salt": req.cache_salt,
        }
        ticket = None
        if req.activation_capture:
            if (
                req.e2e_response_pk is not None
                or req.resume
                or _has_image(req.messages)
                or engine_cmd.toploc_enabled(settings)
                or wants_proof(req.params)
            ):
                await self._error(send, req.request_id, "invalid_input")
                return
            # A unique private cache domain both isolates research prefixes and
            # binds the worker result to this invocation, including on retries.
            ticket = uuid4().hex
            payload["cache_salt"] = "df5:" + ticket
        elif req.cache_salt.startswith("df5:"):
            await self._error(send, req.request_id, "invalid_input")
            return
        if "reasoning_effort" in effort and effort["reasoning_effort"] is None:
            del payload["reasoning_effort"]  # the release decides; this level reaches no engine
        rs.cache = cache_block(payload["cache_salt"], req.cache_scope)
        if not await self._admit(req, send, rs, model, payload):
            return
        # A sealed request asks inside its decrypted body (N24), so the hub never learns which
        # requests want proofs. A sealed stream gets it in its sealed end piece (v1.1).
        if engine_cmd.toploc_enabled(settings) and wants_proof(req.params):
            rs.toploc_name = uuid4().hex + ".safetensors"
            payload["kv_transfer_params"] = {
                "hidden_states_path": f"{engine_cmd.TOPLOC_DIR}/{rs.toploc_name}",
                "include_output_tokens": True,
            }

        async def send_chunk(index: int, data: str) -> None:
            await send("chunk", {"request_id": req.request_id, "index": index, "data": data})

        def on_line_down() -> None:
            rs.line_down = True
            rs.interrupt.set()

        sealer: AnswerSeal | None = None
        if req.e2e_response_pk is not None:
            sealer = AnswerSeal(
                req.e2e_response_pk, req.e2e_stream, send_chunk, delta=req.e2e_delta
            )
            bundler: ChunkBundler | AnswerSeal = sealer
        else:
            # A sealed answer keeps its usage beside the sealed pieces for billing; a plain one
            # shows the customer the usage frame only when they asked for it.
            bundler = ChunkBundler(send_chunk, on_line_down, self._chunk_interval_s)
            rs.hide_usage = not wants_usage(req.params)
        guard = CallGuard(req.params.get("tools")) if wants_guard(req.params, settings) else None
        pump = asyncio.create_task(self._pump(req, payload, rs, bundler, guard))
        intr = asyncio.create_task(rs.interrupt.wait())
        reason: str | None = None
        limit_s = self.time_limit_of(req)
        first_by = t0 + self.first_token_timeout_s
        progress: int | None = None
        try:
            while True:
                now = time.monotonic()
                total_left = t0 + limit_s - now
                wait = total_left
                if rs.first_token_mono is None:
                    wait = min(wait, first_by - now)
                done, _ = await asyncio.wait(
                    {pump, intr}, timeout=max(wait, 0), return_when=asyncio.FIRST_COMPLETED
                )
                if done:
                    break
                now = time.monotonic()
                if now >= t0 + limit_s:
                    reason = "request_timeout"
                    break
                if rs.first_token_mono is None and now >= first_by:
                    # An engine that shows a step of none of its answers can't be told apart
                    # from one stuck on this one: any token it makes keeps the wait open; the
                    # answer's own time limit still ends it.
                    reading = await self._engine_tokens()
                    if reading is not None and progress is None:
                        progress, first_by = reading, time.monotonic() + self.progress_look_s
                        continue
                    if reading is not None and progress is not None and reading > progress:
                        progress = reading
                        first_by = time.monotonic() + self.first_token_timeout_s
                        continue
                    reason = "first_token_timeout"
                    break
            if reason is None and intr.done() and not pump.done():
                reason = rs.interrupt_reason or "interrupted"
        finally:
            for t in (pump, intr):
                if not t.done():
                    t.cancel()  # cancelling the pump closes the engine stream (frees the GPU)
            for t in (pump, intr):
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t

        try:
            if rs.line_down or rs.cancelled:
                bundler.discard()
                log_event(
                    log,
                    "request_aborted",
                    request_id=req.request_id,
                    reason="cancelled" if rs.cancelled else "line_down",
                )
                return
            code = rs.error_code
            if code is not None and reason is None and rs.first_token_at is None:
                bundler.discard()
                await self._error(send, req.request_id, code)
                return
            usage = rs.usage or {}
            details = usage.get("prompt_tokens_details") or {}
            have_usage = isinstance(usage.get("prompt_tokens"), int) and isinstance(
                usage.get("completion_tokens"), int
            )
            # Never signed `completed` without the engine's own counts (M2).
            finished = (
                reason is None
                and rs.error_code is None
                and rs.finish_reason in FINISH_OK
                and have_usage
            )
            if sealer is not None:
                sealer.seal_done = finished
            if rs.toploc_name is not None and finished:
                await self._add_proof(rs, bundler)
            if ticket is not None and finished:
                result = await capture.take(self._http, self.base, ticket, usage["prompt_tokens"])
                ticket = None
                event = {
                    "id": rs.chunk_id or rs.request_id,
                    "model": rs.model,
                    "object": "chat.completion.chunk",
                    "created": rs.created or 0,
                    "choices": [],
                    "activation_capture": result,
                }
                await bundler.add("data: " + json.dumps(event, separators=(",", ":")) + "\n\n")
            await bundler.close()
            if reason is None and rs.error_code is not None:
                reason = "engine_error"

            tokens = (
                (
                    int(usage["prompt_tokens"]),
                    int(details.get("cached_tokens") or 0),
                    int(usage["completion_tokens"]),
                )
                if have_usage
                else (0, 0, rs.deltas)
            )
            if finished:
                outcome, finish = "completed", rs.finish_reason
                rs.completed = True
            else:
                outcome, finish = "interrupted", None
                if reason is None and rs.finish_reason in FINISH_OK:
                    reason = "usage_missing"
                reason = reason or ("stream_broken" if rs.stream_broken else "engine_finish")
            await self._finish(send, req, ctx, rs, received_at, outcome, finish, tokens, reason)
            t_end = time.monotonic()
            log_event(
                log,
                "request_done",
                request_id=req.request_id,
                outcome=outcome,
                finish_reason=finish,
                reason=reason,
                tokens_in=tokens[0],
                tokens_cached=tokens[1],
                tokens_out=tokens[2],
                duration_ms=int((t_end - t0) * 1000),
                ttft_ms=(
                    None if rs.first_token_mono is None else int((rs.first_token_mono - t0) * 1000)
                ),
            )
        finally:
            if ticket is not None:
                # Cancelled or cut: free the engine's buffer now, not at its 30-minute expiry.
                await capture.drop(self._http, self.base, ticket)
            if sealer is not None:
                sealer.wipe()

    async def _finish(
        self,
        send: SendFn,
        req: ChatRequest,
        ctx: ReceiptContext,
        rs: _Req,
        received_at: int,
        outcome: str,
        finish_reason: str | None,
        tokens: tuple[int, int, int],
        reason: str | None,
    ) -> None:
        finished_at = max(self._clock(), received_at)
        first = rs.first_token_at
        if first is not None:
            first = min(max(first, received_at), finished_at)
        if req.receipt_context is not None:
            receipt = self._receipts.build_v2(
                ctx,
                req,
                model=rs.model,
                answer_sha256=rs.answer.hexdigest(),
                outcome=outcome,
                finish_reason=finish_reason,
                tokens=tokens,
                toploc_commitment=rs.toploc_commitment,
                cache=rs.cache or cache_block(None, req.cache_scope),
                times={
                    "received_at": received_at,
                    "first_token_at": first,
                    "finished_at": finished_at,
                },
            )
            done: dict[str, Any] = {"request_id": req.request_id, "receipt": receipt}
            aci = self._aci_receipt(ctx, req, receipt, rs.answer.hexdigest(), received_at)
            if aci is not None:
                done["aci_receipt"] = aci
            await send("done", done)
            return
        receipt = self._receipts.build(
            ctx,
            request_id=req.request_id,
            client_nonce=req.client_nonce,
            outcome=outcome,
            finish_reason=finish_reason,
            input_tokens=tokens[0],
            cached_input_tokens=tokens[1],
            output_tokens=tokens[2],
            received_at=received_at,
            first_token_at=first,
            finished_at=finished_at,
        )
        await send("done", {"request_id": req.request_id, "receipt": receipt})

    def _aci_receipt(
        self,
        ctx: ReceiptContext,
        req: ChatRequest,
        v2: dict[str, Any],
        answer_sha256: str,
        received_at: int,
    ) -> dict[str, Any] | None:
        """The ACI receipt, or None if it can't be built or isn't a valid done member. The request
        has already been served: an extra receipt must never fail it."""
        try:
            aci = self._receipts.build_aci(
                ctx, req, v2, answer_sha256=answer_sha256, received_at=received_at
            )
            if aci is not None:
                check_body(
                    "done", {"request_id": req.request_id, "receipt": v2, "aci_receipt": aci}
                )
        except Exception:
            log.log(
                logging.ERROR,
                "aci_receipt_skipped",
                exc_info=True,
                extra=event_extra("aci_receipt_skipped", request_id=req.request_id),
            )
            return None
        return aci

    async def _add_proof(self, rs: _Req, bundler: ChunkBundler | AnswerSeal) -> None:
        """Asks the engine container's TOPLOC server for this answer's proof and sends it as one
        last chunk (`proof`, Engy's field); a sealed answer carries it inside the seal (a stream
        in its end piece). The receipt commits to its SHA-256. Any failure sends no proof (the
        commitment stays null)."""
        prompt = (rs.usage or {}).get("prompt_tokens")
        if not isinstance(prompt, int) or isinstance(prompt, bool) or prompt < 1:
            return
        try:
            resp = await self._http.post(
                toploc_url(self.base),
                json={"name": rs.toploc_name, "prompt_tokens": prompt},
                timeout=httpx.Timeout(60.0),
            )
            proof = resp.json() if resp.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            proof = None
        if not isinstance(proof, dict) or not isinstance(proof.get("proofs"), list):
            log_event(log, "toploc_failed", request_id=rs.request_id)
            return
        event = {
            "id": rs.chunk_id or rs.request_id,
            "object": "chat.completion.chunk",
            "created": rs.created or 0,
            "model": rs.model,
            "choices": [],
            "proof": {"toploc": proof},
        }
        rs.toploc_commitment = proof_commitment(event["proof"])
        await bundler.add("data: " + json.dumps(event, separators=(",", ":")) + "\n\n")

    async def _model_name(self, settings: dict[str, Any]) -> str | None:
        named = settings.get("served_model_name")
        if isinstance(named, str) and named:
            return named
        if self._model is not None and time.monotonic() - self._model[1] < MODEL_CACHE_S:
            return self._model[0]
        try:
            r = await self._http.get(f"{self.base}/v1/models", timeout=5.0)
            r.raise_for_status()
            name = str(r.json()["data"][0]["id"])
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
            self._model = None
            return None
        self._model = (name, time.monotonic())
        return name

    async def served_name(self) -> str | None:
        """The loaded model name, or None when nothing is loaded."""
        return await self._model_name(self._settings() or {})

    def bind_line(self, send: SendFn) -> None:
        self.cache.bind(send)

    def note_engine(self, info: dict[str, Any]) -> None:
        block = info.get("block_tokens")
        self.cache.configure(
            block_tokens=block if isinstance(block, int) else 0,
            enabled=bool(info.get("cache_events")),
        )

    def cache_joined(self) -> None:
        self.cache.joined()

    def cache_reset(self) -> None:
        self.cache.reset()

    async def _pump(
        self,
        req: ChatRequest,
        payload: dict[str, Any],
        rs: _Req,
        bundler: ChunkBundler | AnswerSeal,
        guard: CallGuard | None = None,
    ) -> None:
        """Stream from the engine, forwarding chunks. Records the outcome on `rs`. A GLM call
        guard, when given, sees every event first and decides what the customer gets."""
        try:
            async with self._http.stream(
                "POST",
                f"{self.base}/v1/chat/completions",
                json=payload,
                timeout=httpx.Timeout(10.0, read=self.request_timeout_s),
            ) as resp:
                rs.http_status = resp.status_code
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace").lower()
                    rs.error_code = self._classify(resp.status_code, body)
                    if resp.status_code == 404:
                        self._model = None
                    return
                async for data in iter_sse(resp.aiter_lines()):
                    if data == DONE:
                        rs.saw_done = True
                        break
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        rs.stream_broken = True
                        return
                    if not isinstance(obj, dict):
                        rs.stream_broken = True
                        return
                    if "error" in obj and not rs.cache_armed:
                        # vLLM refuses some requests only after the stream has begun: HTTP 200,
                        # one `{"error": {..., "code": 400}}` frame, then [DONE]. Nothing has gone
                        # to the customer yet, so class it like the same error over HTTP.
                        rs.error_code = self._classify_frame(obj["error"])
                        return
                    step_tokens = _step_tokens(obj)
                    stripped = without_token_ids(obj)
                    if stripped is not None:
                        obj = stripped
                        data = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
                    self._note_progress(obj, rs)
                    if rs.model != payload["model"] and obj.get("model") == payload["model"]:
                        obj["model"] = rs.model  # the public name (served name update)
                        data = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
                    if not rs.cache_armed:
                        rs.cache_armed = True
                        if not req.activation_capture:
                            self.cache.spawn(req, payload["messages"], str(payload["model"]))
                    if guard is None:
                        await self._forward(obj, data, stripped is not None, rs, bundler)
                        continue
                    try:
                        events = guard.feed(obj, step_tokens)
                    except UnclearCallsError:
                        rs.error_code = "tool_call_unclear"
                        log_event(log, "tool_call_unclear", request_id=req.request_id)
                        return
                    for event in events:
                        if event is not obj:
                            text = json.dumps(event, separators=(",", ":"), ensure_ascii=False)
                        else:
                            text = data
                        await self._forward(event, text, stripped is not None, rs, bundler)
                    if guard.recovered and events and _finished(events[-1]):
                        log_event(
                            log,
                            "tool_calls_recovered",
                            request_id=req.request_id,
                            calls=guard.recovered,
                        )
        except LineDownError:
            rs.line_down = True
        except httpx.HTTPError:
            if rs.http_status is None:
                rs.error_code = "engine_unavailable"
            else:
                rs.stream_broken = True
        except (ValueError, KeyError, TypeError):
            rs.stream_broken = True

    async def _forward(
        self,
        obj: dict[str, Any],
        data: str,
        had_ids: bool,
        rs: _Req,
        bundler: ChunkBundler | AnswerSeal,
    ) -> None:
        """Send one event to the customer (plain bundler or sealer) and add it to the answer."""
        self._note_answer(obj, rs)
        if had_ids and is_bare_step(obj):
            return  # a step only: counted, nothing for the customer
        if rs.hide_usage and "usage" in obj:
            obj = {key: value for key, value in obj.items() if key != "usage"}
            if not obj.get("choices"):
                return
            data = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
        if "\n" in data:  # an event is one `data:` line on the wire
            data = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
        await bundler.add(f"data: {data}\n\n")

    def _count(self, req: ChatRequest, rs: _Req) -> None:
        counts = self.features
        if req.params.get("tools"):
            counts.tool_requests += 1
        counts.tool_calls_parsed += rs.saw_tool_call
        counts.reasoning_replies += rs.saw_reasoning
        # Only an answer the model ended itself: one cut by max_tokens while thinking (the
        # platform's 1-token ready and idle checks among them) is not a blank answer.
        counts.blank_replies += (
            rs.completed
            and rs.finish_reason == "stop"
            and not rs.saw_answer
            and not rs.saw_tool_call
        )
        if _has_image(req.messages):
            counts.image_requests += 1
            counts.image_failed += not rs.completed
        counts.proofs_made += rs.toploc_commitment is not None

    def _note_progress(self, obj: dict[str, Any], rs: _Req) -> None:
        """What the engine generated, sent or not: first token, steps, ids, usage."""
        if isinstance(obj.get("id"), str):
            rs.chunk_id = obj["id"]
        if isinstance(obj.get("created"), int):
            rs.created = obj["created"]
        usage = obj.get("usage")
        if isinstance(usage, dict):
            rs.usage = usage
        choices = obj.get("choices")
        for choice in choices if isinstance(choices, list) else []:
            if not isinstance(choice, dict):
                continue
            if _delta_has_token(choice):
                rs.deltas += 1
                self.admission.generated(rs.request_id, rs.deltas)
            if rs.first_token_at is None and _generated_token(choice):
                rs.first_token_at = self._clock()
                rs.first_token_mono = time.monotonic()
                self.admission.first_token(rs.request_id)

    def _note_answer(self, obj: dict[str, Any], rs: _Req) -> None:
        """What the customer gets: the receipt's answer hash, what it carried, its finish."""
        rs.answer.add(obj)
        choices = obj.get("choices")
        for choice in choices if isinstance(choices, list) else []:
            if not isinstance(choice, dict):
                continue
            step = choice.get("delta")
            if isinstance(step, dict):
                rs.saw_tool_call = rs.saw_tool_call or bool(step.get("tool_calls"))
                rs.saw_answer = rs.saw_answer or bool(step.get("content"))
                rs.saw_reasoning = rs.saw_reasoning or bool(
                    step.get("reasoning_content") or step.get("reasoning")
                )
            fr = choice.get("finish_reason")
            if isinstance(fr, str):
                rs.finish_reason = fr

    @staticmethod
    def _classify_frame(error: Any) -> str:
        """An error frame that opens the stream, classed as `_classify` would its HTTP status;
        no usable status (5xx, missing, not a number) stays the engine's fault."""
        if not isinstance(error, dict):
            return "engine_unavailable"
        code = error.get("code")
        status = int(code) if isinstance(code, int | str) and str(code).isdigit() else 0
        return RequestServer._classify(status, str(error.get("message") or "").lower())

    @staticmethod
    def _classify(status: int, body: str) -> str:
        if 400 <= status < 500 and status not in (404, 408, 429):
            if any(m in body for m in _CONTEXT_MARKERS):
                return "context_length_exceeded"
            if any(m in body for m in _IMAGE_MARKERS):
                return "invalid_input"
            return "bad_request"
        return "engine_unavailable"
