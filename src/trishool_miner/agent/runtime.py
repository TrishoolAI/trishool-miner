"""AgentRuntime: wires keys, evidence, weights, SSH, engine, server and the line together."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import Any

import httpx

from trishool_miner.agent import ssh
from trishool_miner.agent.attest import AttestError, BindingContext, EvidenceCollector
from trishool_miner.agent.attest.dstack import DstackClient
from trishool_miner.agent.attest.fake import FakeDstack
from trishool_miner.agent.config import AgentConfig
from trishool_miner.agent.interfaces import Engine, LineDownError, ReceiptContext, Server
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.line.client import LineClient
from trishool_miner.agent.line.watchdog import Watchdog, make_reboot_fn, read_boot_id
from trishool_miner.agent.logs import log_event, register_secret
from trishool_miner.agent.weights import (
    ProgressEvent,
    WeightsError,
    WeightsLoader,
    unwrap_key,
    verify_manifest,
)
from trishool_miner.protocol.keys import b64url_decode
from trishool_miner.protocol.messages import (
    Admitted,
    Body,
    Challenge,
    Drain,
    LoadModel,
    Request,
    RestartEngine,
    SshClose,
    SshData,
    SshOpen,
    WeightsKey,
    dump_body,
)

log = logging.getLogger("trishool_miner.agent.runtime")

BOOTED, HARDWARE_VERIFIED, STARTING, ACTIVE, DRAINING, FAILED = (
    "booted",
    "hardware_verified",
    "starting",
    "active",
    "draining",
    "failed",
)
MAX_DRAIN_S = 900.0
DEFAULT_ENGINE_READY_S = 3600.0
PROGRESS_MIN_INTERVAL_S = 2.0


class AgentRuntime:
    def __init__(
        self,
        config: AgentConfig,
        engine: Engine,
        server: Server,
        *,
        keys: BoxKeys | None = None,
        dstack: Any = None,
        ssh_gateway: Any = None,
        watchdog: Watchdog | None = None,
        http: httpx.AsyncClient | None = None,
        gpu_health_fn: Any = None,
        gpu_runner: Any = None,
    ) -> None:
        self.config = config
        self.engine = engine
        self.server = server
        self.keys = keys or BoxKeys.generate()
        register_secret(config.miner_key)
        self.state = BOOTED
        self.loaded_release: str | None = None
        self._weight_report: dict[str, Any] = {}
        self._key_waiters: dict[str, asyncio.Future[WeightsKey]] = {}
        self._lifecycle = asyncio.Lock()
        self._lifecycle_tasks: set[asyncio.Task[None]] = set()
        self._stop = asyncio.Event()
        self._last_progress = 0.0
        self._last_step: str | None = None

        if dstack is None:
            dstack = (
                FakeDstack() if config.tee_mode == "fake" else DstackClient(config.dstack_socket)
            )
        self.dstack = dstack
        self.collector = EvidenceCollector(
            self.keys,
            dstack,
            gpu_runner=gpu_runner,
            weight_report=self._report,
            served_model=self.engine.served_model,
            expect_gpus=config.expect_gpus,
        )
        self.loader = WeightsLoader(config.data_dir, http=http, progress=self._on_progress)
        self.watchdog = watchdog or Watchdog(
            config.state_file,
            config.restart_after_s,
            config.reboot_after_s,
            reboot_fn=make_reboot_fn(config.reboot_command, config.data_dir),
            boot_id=read_boot_id(config.boot_id_file) if config.boot_id_file else None,
        )
        self.gateway = ssh_gateway or ssh.SshGateway(
            ssh.SshConfig(
                ca_public_keys=config.ssh_ca_pubkeys,
                principal=config.ssh_principal,
                home=str(config.data_dir),
            ),
            self._send,
        )
        self.client = LineClient(
            config,
            self.keys,
            self.collector,
            self,
            self.watchdog,
            host_key=getattr(self.gateway, "host_public_key", None),
            gpu_health_fn=gpu_health_fn,
        )

    # ---- helpers ----------------------------------------------------------------------------

    async def _send(self, type: str, body: dict[str, Any]) -> None:
        await self.client.send(type, body)

    async def _report(self) -> dict[str, Any]:
        return self._weight_report

    def current_model_release_id(self) -> str | None:
        return self.loaded_release

    def _ctx(self, model_release_id: str | None = None) -> BindingContext:
        c = self.client
        return BindingContext(
            miner_key_id=c.miner_key_id or "",
            hotkey=c.hotkey or "",
            server_id=c.server_id,
            model_release_id=model_release_id or self.loaded_release,
        )

    async def _status(
        self,
        state: str | None = None,
        step: str | None = None,
        detail: str | None = None,
        error_code: str | None = None,
    ) -> None:
        body = {
            "state": state or self.state,
            "step": step,
            "detail": detail,
            "error_code": error_code,
        }
        log_event(log, "status", state=body["state"], step=step, code=error_code)
        with contextlib.suppress(LineDownError):
            await self._send("status", body)

    async def _error(self, code: str, request_id: str | None = None) -> None:
        with contextlib.suppress(LineDownError):
            await self._send("error", {"request_id": request_id, "code": code, "message": ""})

    def receipt_context(self) -> ReceiptContext | None:
        """Receipt fields for the current admission; None until admitted with a loaded model.

        worker_id is the server_id (one box = one worker) -- to confirm with the platform team.
        """
        c = self.client
        manifest_hash = self._weight_report.get("manifest_hash")
        if (
            c.server_id is None
            or c.attestation_id is None
            or self.loaded_release is None
            or not manifest_hash
        ):
            return None
        return ReceiptContext(
            server_id=c.server_id,
            worker_id=c.server_id,
            attestation_id=c.attestation_id,
            box_release_id=self.config.box_release_id,
            patch_id=self.config.patch_id,
            model_release_id=self.loaded_release,
            weights_manifest_hash=str(manifest_hash),
        )

    async def heartbeat_snapshot(self) -> dict[str, Any]:
        try:
            ready = await self.engine.is_ready()
        except Exception:
            ready = False
        return {
            "state": self.state,
            "in_flight": self.server.in_flight,
            "queue": 0,
            "ready": ready,
            "model_release_id": self.engine.model_release_id,
        }

    # ---- line callbacks ---------------------------------------------------------------------

    async def on_admitted(self, admitted: Admitted) -> None:
        ready = False
        with contextlib.suppress(Exception):
            ready = await self.engine.is_ready()
        if self.loaded_release is not None and ready:
            if self.state == DRAINING and admitted.state != "active":
                return
            self.state = ACTIVE
            self.server.resume()
        elif self.state == BOOTED:
            self.state = HARDWARE_VERIFIED

    async def on_line_down(self) -> None:
        close_all = getattr(self.gateway, "close_all", None)
        if close_all is not None:
            await close_all("line_down")

    async def handle(self, type: str, body: Body) -> None:
        if isinstance(body, LoadModel):
            self._start_lifecycle(self._load_model(body))
        elif isinstance(body, RestartEngine):
            self._start_lifecycle(self._restart_engine(body.reason))
        elif isinstance(body, WeightsKey):
            fut = self._key_waiters.get(body.model_release_id)
            if fut is not None and not fut.done():
                fut.set_result(body)
            else:
                log_event(log, "weights_key_unexpected", release_id=body.model_release_id)
        elif isinstance(body, Drain):
            await self._drain(body)
        elif isinstance(body, Challenge):  # Recheck
            await self._recheck(body)
        elif isinstance(body, Request):
            await self._request(body)
        elif isinstance(body, SshOpen):
            await self.gateway.on_open(body.session_id)
        elif isinstance(body, SshData):
            await self.gateway.on_data(body.session_id, b64url_decode(body.data))
        elif isinstance(body, SshClose):
            await self.gateway.on_close(body.session_id, body.reason)

    def _start_lifecycle(self, coro: Any) -> None:
        async def guarded() -> None:
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log_event(
                    log, "lifecycle_error", level=logging.ERROR, error_type=type(exc).__name__
                )
                self.state = FAILED
                await self._status(FAILED, error_code="internal_error")

        task = asyncio.create_task(guarded())
        self._lifecycle_tasks.add(task)
        task.add_done_callback(self._lifecycle_tasks.discard)

    # ---- request / drain / recheck / restart ------------------------------------------------

    async def _request(self, req: Request) -> None:
        if self.state != ACTIVE or not self.server.accepting:
            await self._error("not_serving", req.request_id)
            return
        try:
            await self.server.handle(req, self._send)
        except LineDownError:
            log_event(log, "request_aborted", request_id=req.request_id, reason="line_down")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log_event(
                log,
                "request_failed",
                level=logging.ERROR,
                request_id=req.request_id,
                error_type=type(exc).__name__,
            )
            await self._error("internal_error", req.request_id)

    async def _drain(self, d: Drain) -> None:
        self.state = DRAINING
        log_event(log, "drain")
        await self._status(DRAINING)
        await self.server.drain(min(float(d.deadline_s), MAX_DRAIN_S))

    async def _recheck(self, ch: Challenge) -> None:
        try:
            ev = await asyncio.wait_for(
                self.collector.collect(ch, self._ctx()), self.config.recheck_window_s
            )
        except AttestError as exc:
            log_event(log, "recheck_failed", code=exc.code)
            await self._error(exc.code)
            return
        except TimeoutError:
            await self._error("recheck_timeout")
            return
        await self._send("evidence", dump_body(ev))

    async def _restart_engine(self, reason: str) -> None:
        async with self._lifecycle:
            prev = self.state
            self.state = STARTING
            await self._status(STARTING, step="engine_restart")
            try:
                await self.engine.restart(reason)
                await self.engine.wait_ready(DEFAULT_ENGINE_READY_S)
            except Exception as exc:
                self.state = FAILED
                await self._status(FAILED, error_code=getattr(exc, "code", "engine_failed"))
                return
            self.state = ACTIVE if prev in (ACTIVE, STARTING) else prev
            await self._status(self.state, step="engine_ready")

    # ---- load_model -------------------------------------------------------------------------

    async def _on_progress(self, ev: ProgressEvent) -> None:
        now = time.monotonic()
        if ev.step == self._last_step and now - self._last_progress < PROGRESS_MIN_INTERVAL_S:
            return
        self._last_step, self._last_progress = ev.step, now
        await self._status(STARTING, step=ev.step, detail=f"{ev.bytes_done}/{ev.bytes_total} bytes")

    async def _load_model(self, lm: LoadModel) -> None:
        release = lm.model_release_id
        async with self._lifecycle:
            manifest = lm.manifest.model_dump(mode="json")
            try:
                verify_manifest(manifest, lm.manifest_sig, self.config.control_key)
            except WeightsError as exc:
                await self._status(error_code=exc.code)
                return
            if (
                lm.manifest.model_release_id != release
                or lm.challenge.purpose != "load_model"
                or lm.challenge.model_release_id not in (None, release)
            ):
                await self._status(error_code="bad_load_model")
                return

            same = self.loaded_release == release and await self._engine_ready()
            if self.loaded_release is not None and self.loaded_release != release:
                self.state = DRAINING
                await self._status(DRAINING, step="switching_model")
                await self.server.drain(MAX_DRAIN_S)
            self.state = STARTING
            await self._status(STARTING, step="proof")

            loop = asyncio.get_running_loop()
            waiter: asyncio.Future[WeightsKey] = loop.create_future()
            self._key_waiters[release] = waiter
            try:
                try:
                    ev = await self.collector.collect(lm.challenge, self._ctx(release))
                    await self._send("evidence", dump_body(ev))
                except AttestError as exc:
                    self.state = HARDWARE_VERIFIED if self.loaded_release is None else FAILED
                    await self._error(exc.code)
                    await self._status(error_code=exc.code)
                    return
                except LineDownError:
                    self.state = FAILED
                    return

                if same:
                    self.state = ACTIVE
                    self.server.resume()
                    await self._status(ACTIVE, step="engine_ready")
                    return

                try:
                    wk = await asyncio.wait_for(waiter, self.config.weights_key_timeout_s)
                except TimeoutError:
                    self.state = FAILED
                    await self._status(FAILED, error_code="weights_key_timeout")
                    return
            finally:
                self._key_waiters.pop(release, None)

            await self._load_weights_and_start(lm, manifest, wk)

    async def _engine_ready(self) -> bool:
        try:
            return await self.engine.is_ready()
        except Exception:
            return False

    async def _load_weights_and_start(
        self, lm: LoadModel, manifest: dict[str, Any], wk: WeightsKey
    ) -> None:
        release = lm.model_release_id
        key: bytes | None = None
        try:
            key = unwrap_key(wk.wrapped_key, self.keys.exchange, self.keys.kex_pubkey, release)
            self._last_step = None
            report = await self.loader.load(manifest, key)
        except WeightsError as exc:
            self.state = FAILED
            await self._status(FAILED, error_code=exc.code)
            return
        finally:
            key = None  # drop the data key reference as soon as the load is over

        self._weight_report = report.to_message().model_dump(mode="json")
        settings = dict(lm.manifest.engine_settings)
        timeout = float(settings.get("ready_timeout_s", DEFAULT_ENGINE_READY_S))
        await self._status(STARTING, step="engine_starting")
        try:
            await self.engine.start(self.loader.model_dir(release), release, settings)
            await self.engine.wait_ready(timeout)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.state = FAILED
            await self._status(FAILED, error_code=getattr(exc, "code", "engine_failed"))
            return
        self.loaded_release = release
        self.state = ACTIVE
        self.server.resume()
        await self._status(ACTIVE, step="engine_ready")

    # ---- lifecycle --------------------------------------------------------------------------

    def request_stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        tasks = [
            asyncio.create_task(self.client.run()),
            asyncio.create_task(self.watchdog.run(self.config.watchdog_interval_s)),
        ]
        stop = asyncio.create_task(self._stop.wait())
        try:
            done, _ = await asyncio.wait([*tasks, stop], return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if t is not stop:
                    t.result()
        finally:
            await self.shutdown([*tasks, stop])

    async def shutdown(
        self, tasks: list[asyncio.Task[Any]] | None = None, drain_s: float = 30.0
    ) -> None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self.server.drain(drain_s), drain_s + 5)
        for t in list(self._lifecycle_tasks):
            t.cancel()
        for t in tasks or []:
            t.cancel()
        for t in tasks or []:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        with contextlib.suppress(Exception):
            await self.on_line_down()
