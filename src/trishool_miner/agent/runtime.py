"""AgentRuntime: wires keys, evidence, weights, SSH, engine, server and the line together."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

import httpx

from trishool_miner.agent import ssh
from trishool_miner.agent.attest import AttestError, Collector, EvidenceCollector
from trishool_miner.agent.attest.box_key import BoxKey
from trishool_miner.agent.attest.customer import CustomerAttestor
from trishool_miner.agent.attest.dstack import DstackClient
from trishool_miner.agent.attest.fake import FakeDstack
from trishool_miner.agent.attest.gpu import GpuTools, gpu_health
from trishool_miner.agent.attest.gpu_gate import GpuGate
from trishool_miner.agent.attest.gpu_report import GpuReportReader
from trishool_miner.agent.attest.gpu_setup import GpuSetupReader
from trishool_miner.agent.attest.operator_attest import OperatorEvidenceCollector, read_host_facts
from trishool_miner.agent.config import AgentConfig
from trishool_miner.agent.engine import crash_reason
from trishool_miner.agent.engine.errors import EngineError
from trishool_miner.agent.engine.features import FeatureCounts, settings_digest
from trishool_miner.agent.engine_liveness import (
    HEALTH_TIMEOUT_S,
    SERVING_CHECK_S,
    EngineLook,
    ServingWatch,
)
from trishool_miner.agent.engine_log_ship import EngineLogShipper
from trishool_miner.agent.engine_progress import EngineStartWatch
from trishool_miner.agent.health import NvmlReader
from trishool_miner.agent.interfaces import (
    Engine,
    LineDownError,
    NotQuietError,
    ReceiptContext,
    Server,
)
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.launcher_link import LauncherLink, relay_code
from trishool_miner.agent.launcher_watch import (
    BINDING_FALLBACK_DRILL_S,
    TRAINING,
    TRAINING_REFUSED,
    LauncherWatch,
)
from trishool_miner.agent.launcher_watch import POLL_S as LAUNCHER_POLL_S
from trishool_miner.agent.line.client import LineClient
from trishool_miner.agent.line.watchdog import (
    FAULT_GPU_BROKEN,
    FAULT_GPU_GONE,
    HEAL_CONTAINER,
    Watchdog,
    make_container_heal_fn,
    make_reboot_fn,
    read_boot_id,
)
from trishool_miner.agent.logs import event_extra, log_event, register_secret
from trishool_miner.agent.name_layer import (
    Aliases,
    differs_only_live,
    served_name_of,
)
from trishool_miner.agent.serve.policy import (
    BadRequestError,
    CustomerInputError,
    parse_request,
)
from trishool_miner.agent.serve.sealed import accept_e2e
from trishool_miner.agent.ssh.training_access import TrainingAccess
from trishool_miner.agent.ssh.training_files import TrainingFiles
from trishool_miner.agent.ssh.training_logins import SshdLogins, close_cut_sessions
from trishool_miner.agent.ssh.training_pipe import TrainingPipe, tcp_connect
from trishool_miner.agent.steps import heartbeat_step
from trishool_miner.agent.training_order import TrainingOrders
from trishool_miner.agent.weights import (
    TICKET_SOURCES,
    HfLoader,
    ProgressEvent,
    TicketTokens,
    WeightsError,
    WeightsLoader,
    exchange_ticket,
    manifest_hash,
    unwrap_key,
    unwrap_ticket,
    unwrap_urls,
    valid_release_id,
    validate_weights,
    verify_manifest,
)
from trishool_miner.agent.weights.cache import ModelCache, room_needed
from trishool_miner.agent.weights.links import SignedLinks
from trishool_miner.agent.weights.rate import DownloadRate
from trishool_miner.agent.xid import first_fault_since_boot, latch_fault
from trishool_miner.protocol import keyset, signing
from trishool_miner.protocol.e2e import E2EError, open_request
from trishool_miner.protocol.objects import (
    CleanArgs,
    DrainArgs,
    LauncherOrderArgs,
    LoadModelArgs,
    RecheckArgs,
    RestartEngineArgs,
    ServedNameUpdateArgs,
    Shape,
    TrainingArgs,
    WeightHashes,
    WeightsSpec,
)
from trishool_miner.protocol.receipt_v2 import plain_sha256
from trishool_miner.protocol.request_rules import read_rules

# The modes that may take a private model's ticket (see _check_weights).
PRIVATE_MODEL_MODES = frozenset({"dstack", "operator"})
log = logging.getLogger("trishool_miner.agent.runtime")
T = TypeVar("T")

BOOTED, HARDWARE_VERIFIED, STARTING, ACTIVE, DRAINING, FAILED = (
    "booted",
    "hardware_verified",
    "starting",
    "active",
    "draining",
    "failed",
)
OK = "ok"
# served_name_update answers (box_protocol_v1.md "Served name update").
NOT_SERVING = "not_serving"
NAME_UPDATE_MISMATCH = "name_update_mismatch"
MAX_DRAIN_S = 900.0
# The box's own drains (a model switch while serving, "Empty this box") give running answers the
# platform's 3-minute drain (hub boxline.DrainLimitSeconds, platform servers.DRAIN_LIMIT), not the
# 15-minute cap a drain order may ask for.
SELF_DRAIN_S = 180.0
DEFAULT_ENGINE_READY_S = 3600.0
# Download progress: a step change goes out at once; the same step at most every 30 s, and at
# least every 30 s while a load runs (even when no byte moved).
PROGRESS_REPORT_S = 30.0
# Load steps that move bytes from the model repo: their status adds speed and start time.
DOWNLOAD_STEPS = frozenset({"downloading", "download_resuming"})
# While the engine starts: how often GPU memory and the supervisor's progress are read.
ENGINE_PROGRESS_S = 5.0
# An exit is noticed on the next poll, so this stays well under the 30 s bound.
ENGINE_WATCH_S = 5.0
WATCHER_RETRY_S = 5.0
# After an engine crash outside a load, restart only the engine at these waits, then give up and
# wait for the hub. The hub doesn't restart a failed engine by itself.
ENGINE_HEAL_DELAYS_S = (10.0, 60.0, 300.0)
# A stop (SIGTERM; a spot preemption gives about 30 s) drains answers for SHUTDOWN_DRAIN_S, then
# ends the rest; the whole stop, closing the line included, fits in SHUTDOWN_BUDGET_S.
SHUTDOWN_DRAIN_S = 20.0
# A delete counts as verified when the free space grew by at least this share of what the
# deleted folders held (filesystems round to blocks; less means something still holds space).
DELETE_FREED_MIN_PERCENT = 90
# A replace order waits this long for the old engine to exit before deleting its model.
ENGINE_STOP_S = 120.0
# N49: how long receipts keep naming the previous check after a recheck's evidence goes out. The
# platform records the new check as passed only once it has verified it (about a second, more
# under load or clock skew), and a receipt may only name a check that passed before its request
# arrived. The previous check stays valid meanwhile: a refused recheck ends the line and revokes
# every check of the box. Rechecks come every 10 minutes.
RECHECK_SWITCH_MS = 30_000
SHUTDOWN_BUDGET_S = 25.0
# The GPU-fault latch on the data disk: {boot_id, xid}.
GPU_FAULT_FILE = "gpu_fault.json"
RESTART_SAID_FILE = "engine_restart_said.json"
# How long reading what the engine serves may take (two local HTTP calls).
OBSERVE_S = 5.0
SHUTDOWN_REASON = "shutdown"
# The hub ends a line whose recheck brings no evidence in 150 s: answer before that.
RECHECK_BUDGET_S = 140.0
# A full GPU recheck waits this long for no answer in flight, then answers `busy` (no evidence).
# Collection itself is ppcie.COLLECT_TIMEOUT_S, so both fit inside the recheck budget and inside
# a join challenge's 60 s.
QUIET_WAIT_S = 20.0
TIMEOUT = "timeout"
BUSY = "busy"
GIVES_UP_MISMATCH = "gives_up_mismatch"
# Slow vs stuck U1 (out-of-step N5): the starting engine showed no sign of life, also after one
# restart.
ENGINE_START_STALLED = "engine_start_stalled"
GPU_FAULT = "gpu_fault"
# The step a status says when nothing is in progress.
# While training is open the box keeps saying so (TS7): the platform opens access only after it.
RESTING_STEPS = {"active": "serving", "hardware_verified": "idle", "training": "training_open"}


# Why a hub ticket re-ask that could not be sent is tried again after this long.
TICKET_RESEND_S = 5.0
# The hub answers at most one re-ask per 10 s per box, and during its own outage answers none:
# asks are spaced at least REASK_MIN_S apart and repeated after ASK_RETRY_S of silence, until
# the 120 s `weights_key_timeout_s` is up.
REASK_MIN_S = 10.0
ASK_RETRY_S = 30.0
_REFUSED_CODES = frozenset(
    {
        "bad_manifest",
        "bad_manifest_sig",
        "key_unwrap_failed",
        "bad_weights",
        "ticket_unwrap_failed",
        "private_needs_tee",
        "hf_access_denied",
        "urls_unwrap_failed",
        "weights_grant_refused",
        "weights_links_refused",
    }
)


def proof_kind(tee_mode: str) -> str:
    """How this box's hardware is proven: its own signed report without a TEE, else NRAS."""
    return "self_report" if tee_mode == "operator" else "nras"


def _echo(nonce: Any) -> dict[str, str]:
    """The attest's nonce for its answer, so the hub matches the answer to its request. Only a
    well-formed one (64 lowercase hex): the hub refuses anything else, and a malformed attest is
    answered bad_nonce without it."""
    return {"nonce": nonce} if keyset.nonce_shape_ok(nonce) else {}


def _weights_detail(exc: WeightsError) -> dict[str, Any] | None:
    """A refused grant says why (window_over, not_proven, release_retired)."""
    if exc.code == "weights_grant_refused" and exc.path:
        return {"reason": exc.path}
    return None


def _order_code(weights_code: str) -> str:
    """The `order_result.code` for a weights failure (the status keeps the detailed code)."""
    if weights_code in ("weights_hash_mismatch", "weights_mismatch"):
        return "weights_hash_mismatch"
    if weights_code in _REFUSED_CODES:
        return "refused"
    if weights_code in ("hf_ticket_timeout", "weights_urls_timeout"):
        return "unknown_model"
    return "engine_error"


# The heartbeat's progress fields per heartbeat step (taken from the step's status detail):
# download bytes, a re-hash's hashed bytes, or an engine start's GPU memory and phase.
_STEP_FIELDS = {
    "downloading": ("bytes_done", "bytes_total"),
    "checking_files": ("bytes_hashed", "bytes_to_hash"),
    "engine_starting": ("gpu_mem_loaded_bytes", "engine_phase"),
}


def _request_fault(exc: BadRequestError) -> str:
    """A request outside the allow-list is the customer's (`invalid_input`, a 400 that never
    counts against the box); any other unusable payload stays a box-side `engine_error`."""
    return exc.code if isinstance(exc, CustomerInputError) else "engine_error"


def _step_fields(step: str | None, detail: dict[str, Any]) -> dict[str, Any] | None:
    names = _STEP_FIELDS.get(step or "", ())
    fields = {name: detail[name] for name in names if isinstance(detail.get(name), int | str)}
    return fields or None


class AgentRuntime:
    def __init__(
        self,
        config: AgentConfig,
        engine: Engine,
        server: Server,
        *,
        keys: BoxKeys | None = None,
        dstack: Any = None,
        box_key: BoxKey | None = None,
        host_facts: Any = None,
        ssh_gateway: Any = None,
        watchdog: Watchdog | None = None,
        http: httpx.AsyncClient | None = None,
        gpu_health_fn: Any = None,
        gpu_runner: Any = None,
        engine_watch_s: float = ENGINE_WATCH_S,
        heal_delays_s: tuple[float, ...] = ENGINE_HEAL_DELAYS_S,
        recheck_budget_s: float = RECHECK_BUDGET_S,
        clock_ms: Callable[[], int] | None = None,
        gpu_reader: Any = None,
        engine_progress_s: float = ENGINE_PROGRESS_S,
        serving_check_s: float = SERVING_CHECK_S,
        launcher: LauncherLink | None = None,
        launcher_poll_s: float = LAUNCHER_POLL_S,
    ) -> None:
        self.config = config
        self.engine = engine
        if hasattr(engine, "on_step"):
            engine.on_step = self._engine_step
        # The engine's last start-up step (engine_up, a warm-up try…): (step, detail, since).
        self._engine_sub_step: tuple[str, dict[str, Any], float] | None = None
        self.server = server
        # Whole-box NVML reads, shared with the heartbeat (one reader, never two at once).
        self.gpu_reader = gpu_reader or NvmlReader()
        self._engine_progress_s = engine_progress_s
        self._serving_check_s = serving_check_s
        # Whole-box GPU memory in use at the last read while the engine started (MiB): what a
        # start-up crash report says it was when it failed.
        self._engine_gpu_mib: int | None = None
        # The engine wait of the release loaded last (its signed manifest's ready_timeout_s,
        # computed from the model's size): a restart or reload of it waits as long.
        self._ready_timeout_s = DEFAULT_ENGINE_READY_S
        # The automatic restart last said (supervisor run key, count), kept on the data disk:
        # each is said exactly once, also across an agent restart (vectors rev 15).
        self._restart_file = config.data_dir / RESTART_SAID_FILE
        self._restart_said: tuple[str, int] | None = self._read_restart_said()
        self._clock_ms = clock_ms or (lambda: time.time_ns() // 1_000_000)
        self.keys = keys or BoxKeys.generate(self._clock_ms())
        self._e2e_lock = asyncio.Lock()
        register_secret(config.miner_key)
        self.state = BOOTED
        # v1 box: the launcher restarts and swaps the engine container; the agent follows it.
        if launcher is None and config.launcher_url:
            launcher = LauncherLink(config.launcher_url)
        self.launcher_watch = (
            LauncherWatch(
                self,
                launcher,
                launcher_poll_s,
                fallback_drill=(config.binding_fallback_drill_after_s, BINDING_FALLBACK_DRILL_S)
                if config.binding_fallback_drill_after_s > 0
                else None,
            )
            if launcher is not None
            else None
        )
        # Binding 2: a TEE box whose launcher can swap the engine binds that engine into every
        # quote, so "Update measured and signed" names the engine that runs.
        self.binds_engine = (
            config.confidential
            and self.launcher_watch is not None
            and config.tee_mode != "operator"
        )
        # What the engine really serves, read from it (never from memory) at start-up, before
        # every order and in every status that is not a download tick. `loaded_release` below
        # is this process's own note, checked against it.
        self.serving_release = ""  # a model folder name; "" when nothing serves
        self.proof_kind = proof_kind(config.tee_mode)
        # target_gen (box state design §2.2): the gen of the last model job that finished well,
        # the highest gen taken (a lower one is stale), the gen of the job running. All belong to
        # the server row the box was admitted as, and start at 0 with every agent process.
        self.observed_gen = 0
        self._highest_gen = 0
        self._running_gen: int | None = None
        self._gen_server_id: str | None = None
        # A GPU hardware fault (design §12a) seen in this boot: kept on the data disk with the
        # boot it happened in, so a restarted agent still never self-heals. A reboot clears it.
        self._boot_id = read_boot_id(config.boot_id_file)
        self._fault_file = config.data_dir / GPU_FAULT_FILE
        self._gpu_fault = self._read_gpu_fault()
        # The model folder a download is writing into, so its partials show as active.
        self._load_folder: str | None = None
        self.loaded_release: str | None = None
        # The release the engine still serves while a load of another one runs (keep orders
        # leave it running). A failed load keeps it, so the platform's roll back takes the
        # engine back at once instead of checking files and starting again.
        self._kept_release: str | None = None
        self._weight_report: dict[str, Any] = {}
        # Whether dstack took the weights RTMR3 event (dstack 0.6.x refuses it: EmitEvent removed).
        self.weights_event_recorded: bool | None = None
        self._key_waiters: dict[str, asyncio.Future[dict[str, Any]]] = {}
        # served_aliases (and their end) by release, from its last load or name update: other
        # names a sealed body may give the model.
        self._served_aliases: dict[str, Aliases] = {}
        # The manifest of the release the engine serves, as the last load or name update gave
        # it; None until an engine this process started (or adopted) is ready.
        self._loaded_manifest: dict[str, Any] | None = None
        # The name layer (agent/name_layer.py): the public name a served name update set. None:
        # the engine's own name. Gone with any engine start for new settings or another release.
        self._public_name: str | None = None
        # Receipts keep naming the manifest hash the current check measured until a check
        # collected after the update is named: (that hash, the update's number).
        self._name_updates = 0
        self._receipt_hash_hold: tuple[str, int] | None = None
        self._ticket_waiters: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._url_waiters: dict[str, asyncio.Future[dict[str, Any]]] = {}
        # The Merkle root of the Hugging Face weights being served; None for wenc releases.
        self.weights_root: str | None = None
        # When this agent last started (or restarted) the engine, unix seconds; None if it never
        # did (nothing loaded, or an engine adopted from before an agent restart).
        self.engine_started_at: int | None = None
        self._model_dir: Path | None = None
        self._http = http
        self._lifecycle = asyncio.Lock()
        self._stop = asyncio.Event()
        self._engine_watch_s = engine_watch_s
        self._heal_delays_s = heal_delays_s
        self._recheck_budget_s = recheck_budget_s
        # A recheck's attestation id, when receipts start naming it (N49), and how many name
        # updates there had been when its evidence was collected.
        self._next_check: tuple[str, int, int] | None = None
        self._last_progress = 0.0
        self._last_step: str | None = None
        self._last_event: ProgressEvent | None = None
        self._monotonic: Callable[[], float] = time.monotonic
        # The running load's download speed and start (unix s), sent while it downloads (#216).
        self._download_rate = DownloadRate()
        self._download_started_at: int | None = None
        # Per release being loaded: a grant challenge or refusal for a pending re-ask.
        self._grant_events: dict[str, asyncio.Queue[tuple[str, dict[str, Any]]]] = {}
        self._last_ask: dict[str, float] = {}
        self._reask_min_s = REASK_MIN_S
        self._ask_retry_s = ASK_RETRY_S
        self._step = ""  # the step of the last `starting` status, repeated after a reconnect
        self.engine_log = EngineLogShipper(
            config.data_dir / "engine" / "control", self._send, lambda: self.client.connected
        )
        # The code of the last `failed` status, repeated after a reconnect (never a bare failed).
        self._failure = ""
        # The heartbeat's step and download bytes, from the latest status.
        self._heartbeat_step: str | None = None
        self._step_bytes: dict[str, Any] | None = None
        self._order_task: asyncio.Task[str] | None = None
        self._held_fault: str | None = None
        self._held_send: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

        # The one owner of nvidia-smi: proofs, heartbeats and the watchdog all go through it.
        self.gpu_tools = GpuTools(gpu_runner)
        # Operator mode (a Trishool-run box with no TEE) never opens the dstack socket.
        self.box_key: BoxKey | None = None
        # One AttestGpu at a time: PPCIe rechecks and customers' fresh GPU evidence share it.
        self.gpu_gate = GpuGate()
        self.collector: Collector
        if config.tee_mode == "operator":
            self.box_key = box_key or BoxKey.load_or_create(config.data_dir)
            dstack = None
            self.collector = OperatorEvidenceCollector(
                self.keys,
                self.box_key,
                {"agent": config.agent_image_digest, "engine": config.engine_image_digest},
                self.gpu_tools,
                host_facts or (lambda: read_host_facts(Path("/proc"), config.data_dir)),
                weight_report=self._report,
                served_model=self.engine.served_model,
                expect_gpus=config.expect_gpus,
                gpu_report=GpuReportReader() if config.gpu_report else None,
                gpu_setup=(
                    GpuSetupReader() if config.operator_gpu_setup and config.expect_gpus else None
                ),
            )
        else:
            if dstack is None:
                dstack = (
                    FakeDstack()
                    if config.tee_mode == "fake"
                    else DstackClient(config.dstack_socket)
                )
            self.collector = EvidenceCollector(
                self.keys,
                dstack,
                gpu_runner=self.gpu_tools,
                weight_report=self._report,
                served_model=self.engine.served_model,
                expect_gpus=config.expect_gpus,
                gpu_proof=config.gpu_proof,
                quiet=self._quiet_moment,
                gpu_setup=GpuSetupReader() if config.gpu_setup and config.expect_gpus else None,
                gpu_gate=self.gpu_gate,
                engine=(
                    self.launcher_watch.bound_engine
                    if self.binds_engine and self.launcher_watch is not None
                    else None
                ),
            )
        self.dstack = dstack
        self.loader = WeightsLoader(config.data_dir, http=http, progress=self._on_progress)
        self.hf_loader = HfLoader(config.data_dir, http=http, progress=self._on_progress)
        self.cache = ModelCache(config.data_dir)
        # TRISHOOL_FAULT_HEAL=container (own-host releases): heal a fault by restarting the
        # engine and agent containers; unset (Phala, older releases): the reboot chain as before.
        container_heal = config.fault_heal == HEAL_CONTAINER
        self.watchdog = watchdog or Watchdog(
            config.state_file,
            config.restart_after_s,
            config.reboot_after_s,
            reboot_fn=make_reboot_fn(
                config.reboot_command, config.data_dir, host_fallbacks=not container_heal
            ),
            heal_fn=make_container_heal_fn(config.launcher_url) if container_heal else None,
            fault_drill_after_s=config.fault_drill_after_s or None,
            boot_id=read_boot_id(config.boot_id_file) if config.boot_id_file else None,
            expect_gpus=config.expect_gpus,
            busy_probe=self._lifecycle.locked,
            gpu_probe=self._gpu_probe,
        )
        # §12a B: a latched hardware XID is a confirmed GPU fault for the hourly reboot. Only a
        # known XID: an unreadable latch refuses model orders but never reboots the box.
        self.watchdog.set_hardware_fault(lambda: self._latch_gpu_fault() > 0)
        # Confidential has no engineer shell. Every other release constructs the gateway,
        # so an empty CA list still fails inside it.
        if config.confidential:
            self.gateway = None
        else:
            self.gateway = ssh_gateway or ssh.SshGateway(
                ssh.SshConfig(
                    ca_public_keys=config.ssh_ca_pubkeys,
                    principal=config.ssh_principal,
                    home=str(config.data_dir),
                ),
                self._send,
            )
        self.training = TrainingAccess(signing.to_text(self.keys.session_pubkey))
        # The training container is its own sshd, apart from the engineer shell: a confidential
        # box (no shell) still trains (TEE training, 15 Dec).
        self.training_pipe = (
            TrainingPipe(self._send, tcp_connect(config.training_sshd), windowed=True)
            if config.training_sshd
            else None
        )
        self.training_files = TrainingFiles(config.training_access_dir)
        self.training_logins = SshdLogins(config.training_sshd_log)
        self.training_orders = TrainingOrders(
            launcher_state=self._launcher_state,
            set_job=self.set_training_job,
            end_job=self._end_training_job,
            report=self._report_training_step,
        )
        self.watchdog.set_report(self._on_watchdog_fault)
        self.attestor = CustomerAttestor(
            dstack,
            self.keys,
            self._clock_ms,
            self._attest_subject,
            box_key=self.box_key,
            gpu_gate=self.gpu_gate,
            expect_gpus=config.expect_gpus,
        )
        self.client = LineClient(
            config,
            self.keys,
            self.collector,
            self,
            self.watchdog,
            host_key=getattr(self.gateway, "host_public_key", None),
            gpu_health_fn=gpu_health_fn or self._gpu_health,
            clock_ms=self._clock_ms,
        )

    # ---- helpers ----------------------------------------------------------------------------

    async def _send(self, type: str, body: dict[str, Any]) -> None:
        await self.client.send(type, body)

    async def _report(self) -> dict[str, Any]:
        return self._weight_report

    def current_model_release_id(self) -> str | None:
        return self.loaded_release

    def _now_s(self) -> int:
        return self._clock_ms() // 1000

    def current_engine_started_at(self) -> int | None:
        return self.engine_started_at

    def disk_models(self) -> tuple[int, dict[str, int]]:
        return self.cache.version, self.cache.report()

    def current_weights_root(self) -> str | None:
        return self.weights_root if self.state == ACTIVE else None

    def current_settings_digest(self) -> str | None:
        """The engine settings the serving engine started with, as a digest; after a served
        name update, with the public name."""
        return settings_digest(self._shown_settings()) if self.state == ACTIVE else None

    def _shown_settings(self) -> dict[str, Any]:
        """The engine settings as the box shows them: the name update's manifest under a name
        layer, else what the engine started with."""
        if self._public_name is not None and self._loaded_manifest is not None:
            return dict(self._loaded_manifest["engine_settings"])
        return self.engine.engine_settings

    def feature_counts(self) -> dict[str, Any]:
        """Feature counts and the admission table's counts for the heartbeat."""
        counts = getattr(self.server, "features", None)
        fields: dict[str, Any] = counts.fields() if isinstance(counts, FeatureCounts) else {}
        admission = getattr(self.server, "admission", None)
        if admission is not None:
            fields.update(admission.heartbeat_fields())
        return fields

    def _attest_subject(self) -> dict[str, Any]:
        """Card subject; a binding-2 box adds the engine its launcher runs, as the launcher
        last said (machine-readable proof data; the card changes with it)."""
        subject: dict[str, Any] = self._model_subject()
        engine = self.launcher_watch.last_engine() if self.launcher_watch is not None else None
        if self.binds_engine and engine is not None:
            subject["engine"] = engine
        return subject

    def _model_subject(self) -> dict[str, str]:
        """Model fields are absent while loading or until every weight file passed."""
        replica = self.client.server_id or ""
        if self.state == STARTING or self.loaded_release is None:
            return keyset.subject(replica, self.config.box_release_id)
        manifest_hash = self._weight_report.get("manifest_hash")
        files = self._weight_report.get("files")
        checked = (
            isinstance(manifest_hash, str)
            and bool(manifest_hash)
            and isinstance(files, dict)
            and bool(files)
            and all(isinstance(item, str) and len(item) == 64 for item in files.values())
        )
        if not checked:
            return keyset.subject(replica, self.config.box_release_id)
        return keyset.subject(
            replica, self.config.box_release_id, self.loaded_release, str(manifest_hash)
        )

    async def _rotate_e2e(self) -> None:
        """New end-to-end key, then a `keys` message when the line is up."""
        async with self._e2e_lock:
            public, not_after = self.keys.rotate_e2e(self._clock_ms())
            with contextlib.suppress(LineDownError):
                await self._send("keys", {"e2e_key": public, "not_after": not_after})

    async def _e2e_lifetime(self) -> None:
        """Replace the end-to-end key when its 24 hours are up. The receipt key stays."""
        while not self._stop.is_set():
            delay_s = (self.keys.e2e_not_after - self._clock_ms()) / 1000
            if delay_s > 0:
                try:
                    await asyncio.wait_for(self._stop.wait(), delay_s)
                except TimeoutError:
                    pass
                else:
                    return
            if self._stop.is_set() or self._clock_ms() < self.keys.e2e_not_after:
                continue
            await self._rotate_e2e()

    async def _status(
        self,
        state: str | None = None,
        step: str = "",
        error_code: str = "",
        detail: dict[str, Any] | None = None,
        *,
        inventory: bool = False,
        observe: bool = True,
    ) -> bool:
        """Whether the status went out (False: the line was down). `inventory`: say what is on
        disk too. It also goes with every new `starting` step,
        never with a download tick (the same step again). `observe`: read the engine afresh
        first (not for a download tick or the periodic GPU status, which a hung engine must
        not hold up)."""
        state = state or self.state
        if self.launcher_watch is not None:
            error_code = self.launcher_watch.wipe_code(step, error_code)
        body: dict[str, Any] = {
            "state": state,
            "step": step or RESTING_STEPS.get(state, ""),
            "error_code": error_code,
            "detail": detail or {},
        }
        if observe and body["state"] != STARTING:
            await self._observe()
        if step == "engine_ready" and self._running_gen is not None:
            self.observed_gen = self._running_gen  # a load's or restart's end: gen reached
        new_step = body["state"] == STARTING and bool(step) and step != self._step
        if inventory or new_step:
            body["inventory"] = await asyncio.to_thread(self._inventory)
        body["observed_gen"] = self.observed_gen
        if self._running_gen is not None:
            body["job_gen"] = self._running_gen
        body["serving_release"] = self.serving_release
        body["proof_kind"] = self.proof_kind
        body["engine_digest"] = (
            self.launcher_watch.running_digest() if self.launcher_watch is not None else ""
        )
        if self.launcher_watch is not None and self.launcher_watch.info is not None:
            body["detail"] = {**body["detail"], "launcher": dict(self.launcher_watch.info)}
        if body["state"] == ACTIVE and self.weights_root:
            body["detail"] = {**body["detail"], "weights_root": self.weights_root}
        if self.config.deletes_at_ms:
            body["detail"] = {**body["detail"], "deletes_at": self.config.deletes_at_ms}
        if body["state"] == STARTING and step:
            self._step = step
        if body["state"] == FAILED and error_code:
            self._failure = error_code
        self._note_step(body["state"], step, body["detail"])
        log_event(log, "status", state=body["state"], step=step, code=error_code)
        try:
            await self._send("status", body)
        except LineDownError:
            return False
        return True

    async def _observe(self) -> None:
        """What the engine serves now. An engine that does not answer in time serves nothing."""
        try:
            self.serving_release = await asyncio.wait_for(self.engine.serving_release(), OBSERVE_S)
        except TimeoutError:
            log_event(log, "engine_observe_timeout", level=logging.WARNING)
            self.serving_release = ""

    def _inventory(self) -> dict[str, Any]:
        partials = [
            {
                "name": p.name,
                "bytes": p.size,
                "active": p.name.split("/", 1)[0] == self._load_folder,
            }
            for p in self.cache.reportable_partials()
        ]
        return {
            "folders": self.cache.report(),
            "partials": partials,
            "free_bytes": self.cache.usage()[1],
        }

    def _note_step(self, state: str, step: str, detail: dict[str, Any]) -> None:
        if state not in (DRAINING, STARTING):
            self._heartbeat_step, self._step_bytes = None, None
            return
        if not step:
            return  # a periodic status repeats the state: the step stays
        self._heartbeat_step = heartbeat_step(step)
        self._step_bytes = _step_fields(self._heartbeat_step, detail)

    def step_report(self) -> dict[str, Any]:
        """Heartbeat fields: the step while Draining or Updating, bytes while downloading."""
        if self._heartbeat_step is None:
            return {}
        return {"step": self._heartbeat_step, **(self._step_bytes or {})}

    async def _refuse_state(self, request_id: str) -> None:
        """Not active: the admission table's `state` refusal (counted, detail when on)."""
        admission = getattr(self.server, "admission", None)
        if admission is None:
            await self._failed(request_id, "overloaded")
            return
        await self.server.refuse(self._send, request_id, admission.refuse_state(request_id))

    async def _failed(self, request_id: str, code: str) -> None:
        with contextlib.suppress(LineDownError):
            await self._send("failed", {"request_id": request_id, "code": code})

    async def _request_failed(
        self, request_id: str, exc: BadRequestError, body: dict[str, Any]
    ) -> None:
        """A request the box can't take. A customer's fault the gate can name goes out as
        request_refused when the platform sent rules (it words that refusal as for a plain
        request); to an older platform, which sends none, it stays invalid_input."""
        refused = exc.refused if isinstance(exc, CustomerInputError) else None
        if refused is None or body.get("rules") is None:
            await self._failed(request_id, _request_fault(exc))
            return
        with contextlib.suppress(LineDownError):
            await self._send(
                "failed", {"request_id": request_id, "code": "request_refused", **refused.fields()}
            )

    async def report_status(self, detail: dict[str, Any]) -> None:
        """Periodic status (GPU health) from the heartbeat task."""
        await self._status(detail=detail, observe=False)

    async def _engine_detail(self) -> dict[str, Any]:
        detail: dict[str, Any] = {}
        if self.launcher_watch is not None and self.launcher_watch.digest:
            detail["engine_digest"] = self.launcher_watch.digest  # F5: the engine that runs
        describe = getattr(self.engine, "describe", None)
        if describe is None:
            return detail
        try:
            info = await describe()
        except Exception:
            log.debug("engine_describe_failed", exc_info=True)
            return detail
        if not isinstance(info, dict):
            return detail
        note = getattr(self.server, "note_engine", None)
        if note is not None:
            note(info)
        return {"engine": info, **detail}

    def note_engine_digest(self, digest: str) -> None:
        """F5: after a swap the evidence names the engine that really runs, not the compose's."""
        set_digest = getattr(self.collector, "set_image_digest", None)
        if set_digest is not None:
            set_digest("engine", digest)

    def in_flight(self) -> int:
        return self.server.in_flight

    def attestation_for_receipts(self) -> str | None:
        """The check receipts name: the newest recheck once its grace has passed (N49)."""
        if self._next_check is not None and self._clock_ms() >= self._next_check[1]:
            report_data, _, updates = self._next_check
            self.client.attestation_id = report_data
            self._next_check = None
            hold = self._receipt_hash_hold
            if hold is not None and updates >= hold[1]:
                self._receipt_hash_hold = None  # this check measured the new manifest hash
        return self.client.attestation_id

    def receipt_context(self) -> ReceiptContext | None:
        """Receipt fields for the current admission; None until admitted with a loaded model and
        a proof that names served.tee (fail closed: no proven label, no receipts).

        worker_id is the server_id: one box is one worker.
        """
        c = self.client
        attestation_id = self.attestation_for_receipts()
        manifest_hash = self._weight_report.get("manifest_hash")
        if self._receipt_hash_hold is not None:
            manifest_hash = self._receipt_hash_hold[0]
        served_tee = self.collector.served_tee
        if (
            c.server_id is None
            or attestation_id is None
            or self.loaded_release is None
            or not manifest_hash
            or served_tee is None
        ):
            return None
        return ReceiptContext(
            server_id=c.server_id,
            worker_id=c.server_id,
            attestation_id=attestation_id,
            box_release_id=self.config.box_release_id,
            patch_id=self.config.patch_id,
            model_release_id=self.loaded_release,
            weights_manifest_hash=str(manifest_hash),
            keyset_digest=keyset.fingerprint(self.attestor.card()),
            weights_root=self.weights_root,
            served_tee=served_tee,
        )

    # ---- line callbacks ---------------------------------------------------------------------

    async def on_admitted(self) -> None:
        if self.client.server_id != self._gen_server_id:
            # Another server row (or the first admission): the gens of an old row mean nothing.
            self._gen_server_id = self.client.server_id
            self.observed_gen, self._highest_gen = 0, 0
        await self._observe()
        ready = False
        with contextlib.suppress(Exception):
            ready = await self.engine.is_ready()
        bind = getattr(self.server, "bind_line", None)
        if bind is not None:
            bind(self._send)
        loading = self._order_task is not None and not self._order_task.done()
        if self._held_fault:
            self.state = FAILED
        elif self.loaded_release is not None and ready and not loading:
            if self.state == DRAINING:
                return  # a drain stays in force until the platform says otherwise
            self.state = ACTIVE
            self.server.resume()
        elif self.state == BOOTED:
            self.state = HARDWARE_VERIFIED
        if self._held_fault:
            await self._status(FAILED, error_code=self._held_fault, inventory=True)
            return
        detail = await self._engine_detail() if self.state == ACTIVE else None
        joined = getattr(self.server, "cache_joined", None)
        if joined is not None:
            joined()
        step = self._step if self.state == STARTING else ""
        code = self._failure if self.state == FAILED else ""
        await self._status(step=step, error_code=code, detail=detail, inventory=True)
        await self._say_last_restart_again()

    async def report_launcher(self) -> None:
        """The launcher's id, seq or phase changed: say the box's status again with them, its
        state, step and failure unchanged."""
        step = self._step if self.state == STARTING else ""
        code = self._failure if self.state == FAILED else ""
        detail = await self._engine_detail() if self.state == ACTIVE else None
        await self._status(step=step, error_code=code, detail=detail, observe=False)

    async def on_line_down(self) -> None:
        close_all = getattr(self.gateway, "close_all", None)
        if close_all is not None:
            await close_all("line_down")
        if self.training_pipe is not None:
            await self.training_pipe.close_all("line_down")

    async def handle(self, type: str, body: dict[str, Any]) -> None:
        if type == "attest":
            result = await self.attestor.run(body["nonce"], body.get("gpu_evidence"))
            with contextlib.suppress(LineDownError):
                await self._send("attest_result", {**result, **_echo(body["nonce"])})
        elif type == "request":
            await self._request(body)
        elif type == "e2e_request":
            await self._e2e_request(body)
        elif type == "cancel":
            self.server.cancel(body["request_id"])
        elif type == "weights_key":
            fut = self._key_waiters.get(body["model_release_id"])
            if fut is not None and not fut.done():
                fut.set_result(body)
            else:
                log_event(log, "weights_key_unexpected", release_id=body["model_release_id"])
        elif type in ("grant_challenge", "grant_refused"):
            events = self._grant_events.get(body["model_release_id"])
            if events is not None:
                events.put_nowait((type, body))
            else:
                log_event(log, f"{type}_unexpected", release_id=body["model_release_id"])
        elif type in ("hf_ticket", "weights_urls"):
            waiters = self._ticket_waiters if type == "hf_ticket" else self._url_waiters
            fut = waiters.get(body["model_release_id"])
            if fut is not None and not fut.done():
                fut.set_result(body)
            else:
                log_event(log, f"{type}_unexpected", release_id=body["model_release_id"])
        elif type == "ssh_open":
            if TrainingAccess.wants_training(body):
                await self._open_training(body["session_id"])
            elif self.gateway is None:
                await self._send(
                    "ssh_close", {"session_id": body["session_id"], "reason": "ssh_disabled"}
                )
            else:
                await self.gateway.on_open(body["session_id"])
        elif type == "training_keys":
            before = set(self.training.allowed_keys)
            why = self.training.take_keys(body)
            if why is None:
                await self._training_list_changed(before)
            log_event(
                log,
                "training_keys_ignored" if why else "training_keys",
                reason=why or "",
                target_gen=body["target_gen"],
                list_seq=body["list_seq"],
                keys=len(body["keys"]),
            )
        elif type == "training_host_cert":
            why = self.training.take_cert(body)
            if why is None and self.training_pipe is not None:
                self.training_files.write_cert(body["cert"])
            log_event(
                log,
                "training_host_cert_ignored" if why else "training_host_cert",
                reason=why or "",
                target_gen=body["target_gen"],
            )
        elif type == "ssh_window":
            if self.training_pipe is not None:
                self.training_pipe.on_window(body["session_id"], body["bytes"])
        elif type == "ssh_data":
            data = signing.from_text(body["data"])
            pipe = self._training_session(body["session_id"])
            if pipe is not None:
                await pipe.on_data(body["session_id"], data)
            elif self.gateway is not None:
                await self.gateway.on_data(body["session_id"], data)
        elif type == "ssh_close":
            pipe = self._training_session(body["session_id"])
            if pipe is not None:
                await pipe.on_close(body["session_id"], body["reason"])
            elif self.gateway is not None:
                await self.gateway.on_close(body["session_id"], body["reason"])

    def _training_session(self, session_id: str) -> TrainingPipe | None:
        """The pipe, when this session is one of its training sessions."""
        pipe = self.training_pipe
        return pipe if pipe is not None and pipe.has(session_id) else None

    async def _open_training(self, session_id: str) -> None:
        reason = self.training.open_refusal()
        pipe = self.training_pipe
        if reason is None and pipe is None:
            reason = "training_unavailable"  # no training container on this box
        if reason is None and pipe is not None:
            await pipe.open(session_id)
            return
        log_event(log, "training_ssh_refused", session=session_id, reason=reason)
        await self._send("ssh_close", {"session_id": session_id, "reason": reason})

    async def set_training_job(self, target_gen: int, step: str) -> None:
        """A training job's step (from the training order). A new job starts clean: no sessions,
        no allow-list, and a fresh host key, whose public half goes to the platform."""
        new_job = self.training.job_gen != target_gen
        self.training.set_job(target_gen, step)
        pipe = self.training_pipe
        if pipe is None:
            return
        if new_job:
            await pipe.close_all("training_closed")
            self.training_files.clear()
            await self.send_training_host_key(target_gen, self.training_files.new_host_key())
        if self.training.open_refusal() == "training_closed":
            for session_id in pipe.session_ids():
                await pipe.close(session_id, "training_closed")

    async def _end_training_job(self) -> None:
        """End: every session out, the job's files gone, nothing let in until a new claim."""
        pipe = self.training_pipe
        if pipe is not None:
            for session_id in pipe.session_ids():
                await pipe.close(session_id, "training_closed")
        self.training_files.clear()
        self.training.clear_job()

    async def _report_training_step(self, step: str) -> None:
        await self._status(TRAINING, step=step, observe=False)

    async def _launcher_state(self) -> dict[str, Any] | None:
        watch = self.launcher_watch
        return None if watch is None else await watch.link.state()

    async def _training_list_changed(self, before: set[str]) -> None:
        """Cut access at the box (training design §7.1): sshd gets the new list for new logins,
        and when a key left it, every open session not shown to be on a key still allowed ends."""
        pipe = self.training_pipe
        if pipe is None:
            return
        allowed = set(self.training.allowed_keys)
        self.training_files.write_keys(self.training.allowed_keys)
        if before - allowed:
            await close_cut_sessions(pipe, self.training_logins, allowed)

    async def send_training_host_key(self, target_gen: int, host_key: str) -> None:
        """Tell the platform this job's training sshd host key; its certificate comes back as
        training_host_cert and is kept only if it certifies this key."""
        self.training.host_key_sent(target_gen, host_key)
        await self._send("training_host_key", {"target_gen": target_gen, "host_key": host_key})

    # ---- orders -----------------------------------------------------------------------------

    async def run_order(self, action: str, args: Shape, expires_at: int) -> str:
        """Do what a verified order says; the return value is `order_result.code`.

        `load_model` and `restart_engine` run in a task the runtime owns, not the line's: a
        line drop cancels the line's tasks, and must not abort a download or an engine start.
        If the line drops first, that connection's `order_result` is lost; the `status` sent
        after the next `admitted` says where the box is (`starting` with its step, or `active`).
        """
        if isinstance(args, LauncherOrderArgs):
            if self.launcher_watch is None:
                return "launcher_unavailable"
            return relay_code(await self.launcher_watch.link.send_order(args.order))
        if isinstance(args, ServedNameUpdateArgs):
            return await self._served_name_update(args)
        if isinstance(args, TrainingArgs):
            if self.training_pipe is None or self.launcher_watch is None:
                return "training_unavailable"  # no training container or no launcher
            return await self.training_orders.run(args)
        await self._observe()
        refused_for = self._gpu_fault_code() if _model_action(args) else None
        if refused_for is not None:
            # §12a: a model action can't fix a GPU; nothing is touched until a reboot.
            log_event(log, "order_refused", level=logging.WARNING, reason=refused_for)
            self.state = FAILED
            await self._status(FAILED, error_code=refused_for, observe=False)
            return GPU_FAULT
        if isinstance(args, LoadModelArgs | RestartEngineArgs | CleanArgs):
            gen = args.target_gen
            if gen is not None:
                answer = await self._known_gen(args, gen)
                if answer is not None:
                    return answer
            if self._order_task is not None and not self._order_task.done():
                return "busy"
            if gen is not None:
                self._highest_gen = gen
            task = asyncio.create_task(self._gen_job(gen, action, args, expires_at))
            self._order_task = task
            return await asyncio.shield(task)
        return await self._run_order(action, args, expires_at)

    async def _gen_job(
        self,
        gen: int | None,
        action: str,
        args: LoadModelArgs | RestartEngineArgs | CleanArgs,
        expires_at: int,
    ) -> str:
        """A model job and its gen. The gen is held by the job, not the line: a line drop
        cancels the line's wait for the answer, never the job, so a re-send after the line is
        back still finds it running."""
        self._running_gen = gen
        try:
            code = await self._lifecycle_order(action, args, expires_at)
        finally:
            self._running_gen = None
        if gen is not None and code == OK and self.observed_gen != gen:
            self.observed_gen = gen  # a job that ends without becoming active (clean)
            await self._status(inventory=isinstance(args, CleanArgs))
        return code

    async def _known_gen(
        self, args: LoadModelArgs | RestartEngineArgs | CleanArgs, gen: int
    ) -> str | None:
        """The answer for a gen the box has seen (vectors `box_state.gen_decisions`, rev 7), with
        a status: lower is stale; the running job's gen is in progress; the gen of a job that
        ended (well or not) is `ok` when the box already holds what it asked for, else the job
        runs again under that gen, resuming what is on disk (every recovery re-sends the same
        gen; the platform's rate limit stops loops). None: run the order. `run_order` has just
        read the engine, so the statuses here don't read it again."""
        step = self._step if self.state == STARTING else ""
        if gen < self._highest_gen:
            log_event(log, "order_stale", count=gen)
            await self._status(step=step, observe=False)
            return "stale"
        if gen == self._running_gen:
            await self._status(step=step, observe=False)
            return "in_progress"
        if gen == self._highest_gen and gen > 0 and self._still_done(args):
            self.observed_gen = gen
            await self._status(observe=False)
            return OK
        return None

    def _still_done(self, args: LoadModelArgs | RestartEngineArgs | CleanArgs) -> bool:
        """The box is still where that job left it (content, not the number, is the truth)."""
        if isinstance(args, CleanArgs):
            return set(self.cache.report()) <= set(args.keep)
        if self.state != ACTIVE or not self.serving_release:
            return False
        if isinstance(args, RestartEngineArgs):
            return True
        settings = dict(args.manifest.engine_settings)
        return self.serving_release == self._folder_of(args) and self._shown_settings() == settings

    def _folder_of(self, args: LoadModelArgs) -> str:
        """The model folder a load fills: hf-<root>, the files' release, or the release."""
        if args.weights is not None:
            return self.hf_loader.model_dir(args.weights.merkle_root).name
        return self.loader.model_dir(args.weights_release_id or args.model_release_id).name

    async def _lifecycle_order(self, action: str, args: Shape, expires_at: int) -> str:
        """Run a load or restart. If it is cancelled (agent stop), never leave a `starting` that
        nothing will finish: with no model loaded the box is back to `hardware_verified`; with
        one, the engine may be half started or stopped, so it fails closed."""
        try:
            return await self._run_order(action, args, expires_at)
        except asyncio.CancelledError:
            if self.state in (STARTING, DRAINING):
                self.state = HARDWARE_VERIFIED if self.loaded_release is None else FAILED
                await self._status(error_code="load_interrupted")
            raise

    async def _run_order(self, action: str, args: Shape, expires_at: int) -> str:
        try:
            if isinstance(args, DrainArgs):
                return await self._drain(args)
            if isinstance(args, RestartEngineArgs):
                return await self._restart_engine(args.reason)
            if isinstance(args, RecheckArgs):
                return await self._recheck(
                    args.nonce, expires_at, args.full_gpu, args.switch_evidence
                )
            if isinstance(args, LoadModelArgs):
                return await self._load_model(args, expires_at)
            if isinstance(args, CleanArgs):
                return await self._clean(args)
        except asyncio.CancelledError:
            raise
        except LineDownError:
            return "engine_error"
        except Exception:
            log.log(
                logging.ERROR,
                "order_error",
                exc_info=True,
                extra=event_extra("order_error", action=action),
            )
            self.state = FAILED
            await self._status(FAILED, error_code="internal_error")
            return "engine_error"
        return "refused"

    async def _request(self, body: dict[str, Any]) -> None:
        rid = body["request_id"]
        try:
            req = parse_request(rid, body["payload"])
        except BadRequestError as exc:
            await self._request_failed(rid, exc, body)
            return
        req.receipt_context = body.get("receipt")
        req.time_limit_s = body.get("time_limit_s")
        req.resume = body.get("resume") is True
        req.rules = read_rules(body.get("rules"))
        req.received_sha256 = plain_sha256(body["payload"])
        if self.state != ACTIVE:
            await self._refuse_state(rid)
            return
        try:
            await self.server.handle(req, self._send)
        except LineDownError:
            log_event(log, "request_aborted", request_id=rid, reason="line_down")
        except asyncio.CancelledError:
            raise
        except Exception:
            log.log(
                logging.ERROR,
                "request_failed",
                exc_info=True,
                extra=event_extra("request_failed", request_id=rid),
            )
            await self._failed(rid, "engine_error")

    async def _e2e_request(self, body: dict[str, Any]) -> None:
        """Open a sealed request. A normal `request` never comes through here."""
        rid = body["request_id"]
        if self.state != ACTIVE:
            await self._refuse_state(rid)
            return
        # The cheap admission checks run before anything is decrypted (D10).
        precheck = getattr(self.server, "precheck", None)
        if precheck is not None:
            refusal = await precheck(rid)
            if refusal is not None:
                await self.server.refuse(self._send, rid, refusal)
                return
        elif not self.server.accepting:
            await self._failed(rid, "overloaded")
            return
        if self.config.ssh_ca_pubkeys:
            await self._failed(rid, "e2e_not_confidential")
            return
        try:
            # Marked used only once admitted, so a refused capsule may be sent again (D10).
            opened = open_request(self.keys, body["blob"], self._clock_ms(), claim=False)
            served = getattr(self.server, "served_name", None)
            model = await served() if served is not None else None
            if model is not None and self._public_name is not None:
                model = self._public_name
            window = self._served_aliases.get(self.loaded_release or "", Aliases())
            aliases = window.accepted(self._clock_ms())
            req = accept_e2e(rid, opened, body["headers"], body["trishool"], model, aliases)
            req.prechecked = precheck is not None
            req.receipt_context = body.get("receipt")
            req.time_limit_s = body.get("time_limit_s")
            req.resume = body.get("resume") is True
            req.rules = read_rules(body.get("rules"))
        except E2EError as exc:
            await self._failed(rid, exc.code)
            return
        except BadRequestError as exc:
            await self._request_failed(rid, exc, body)
            return
        try:
            await self.server.handle(req, self._send)
        except LineDownError:
            log_event(log, "request_aborted", request_id=rid, reason="line_down")
        except asyncio.CancelledError:
            raise
        except Exception:
            log.log(
                logging.ERROR,
                "request_failed",
                exc_info=True,
                extra=event_extra("request_failed", request_id=rid),
            )
            await self._failed(rid, "engine_error")

    async def _drain(self, args: DrainArgs) -> str:
        self.state = DRAINING
        log_event(log, "drain")
        await self._status(DRAINING, step="draining")
        await self.server.drain(min(float(args.deadline_s), MAX_DRAIN_S))
        return OK

    def _quiet_moment(self) -> contextlib.AbstractAsyncContextManager[None]:
        return self.server.quiet_moment(QUIET_WAIT_S)

    async def _recheck(
        self,
        nonce: str,
        expires_at: int,
        full_gpu: bool = False,
        switch_evidence: str = "required",
    ) -> str:
        updates = self._name_updates  # evidence collected from here on has the current hash
        try:
            ev = await asyncio.wait_for(
                self.collector.collect(
                    nonce,
                    expires_at,
                    self.loaded_release,
                    full_gpu=full_gpu,
                    switch_evidence=switch_evidence,
                ),
                self._recheck_budget_s,
            )
        except TimeoutError:
            log_event(log, "recheck_failed", level=logging.WARNING, code=TIMEOUT)
            return TIMEOUT
        except NotQuietError:
            # Never proven mid-answer: the platform asks again later, or drains the box first.
            log_event(log, "recheck_not_quiet")
            return BUSY
        except AttestError as exc:
            log_event(log, "recheck_failed", code=exc.code)
            return "refused"
        await self._send("evidence", {"nonce": nonce, "evidence": ev})
        # Receipts name this check once the platform has had time to record it (N49): it keeps it
        # (or refuses the box, which ends the line), and its quote is the freshest one to look up.
        self._next_check = (ev["report_data"], self._clock_ms() + RECHECK_SWITCH_MS, updates)
        return OK

    async def _restart_engine(
        self,
        reason: str,
        step: str = "engine_restart",
        gone: Callable[[], Awaitable[None]] | None = None,
    ) -> str:
        """Restart the engine and wait for it to serve. `gone`, when given, returns once the
        engine's container has exited (v1 box launcher): the start then fails `engine_crash`
        at once instead of waiting out the release's ready timeout (#202 T6)."""
        if self._lifecycle.locked():
            return "busy"
        async with self._lifecycle:
            prev = self.state
            self.state = STARTING
            reset = getattr(self.server, "cache_reset", None)
            if reset is not None:
                reset()
            await self._status(STARTING, step=step)
            started = self._now_s()
            watcher = asyncio.create_task(self._watch_engine_start(step))
            try:
                await self.engine.restart(reason)
                await self._until_ready(watcher, self._ready_timeout_s, gone)
            except Exception as exc:
                log.warning("engine_restart_failed", exc_info=True)
                self.state = FAILED
                await self._status(
                    FAILED,
                    error_code=getattr(exc, "code", "engine_failed"),
                    detail=self._crash_detail(exc),
                )
                return "engine_error"
            finally:
                watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await watcher
            self.engine_started_at = started
            # A good restart of a loaded engine serves again, also after an engine crash (FAILED).
            serving = prev in (ACTIVE, STARTING) or (
                prev == FAILED and self.loaded_release is not None and not self._held_fault
            )
            self.state = ACTIVE if serving else prev
            detail = await self._engine_detail() if self.state == ACTIVE else None
            await self._status(self.state, step="engine_ready", detail=detail)
            return OK

    # ---- load_model -------------------------------------------------------------------------

    async def _on_progress(self, ev: ProgressEvent) -> None:
        self._last_event = ev
        now = self._monotonic()
        if ev.step in DOWNLOAD_STEPS:
            self._download_rate.note(now, ev.bytes_done)
            if self._download_started_at is None:
                self._download_started_at = self._clock_ms() // 1000
        if ev.step == self._last_step and now - self._last_progress < PROGRESS_REPORT_S:
            return
        await self._send_progress(ev, now)

    async def _send_progress(self, ev: ProgressEvent, now: float) -> None:
        self._last_step, self._last_progress = ev.step, now
        detail: dict[str, Any] = {"bytes_done": ev.bytes_done, "bytes_total": ev.bytes_total}
        if ev.step in DOWNLOAD_STEPS:
            self._download_rate.note(now, ev.bytes_done)  # a resend with no new bytes: slower
            detail["bytes_per_s"] = self._download_rate.bytes_per_s()
            detail["download_started_at"] = self._download_started_at
        if ev.files_total is not None:
            detail["files_done"] = ev.files_done or 0
            detail["files_total"] = ev.files_total
        if ev.bytes_to_hash is not None:
            detail["bytes_hashed"] = ev.bytes_hashed or 0
            detail["bytes_to_hash"] = ev.bytes_to_hash
            detail["files_hashed"] = ev.files_hashed or 0
            detail["files_to_hash"] = ev.files_to_hash or 0
        await self._status(STARTING, step=ev.step, detail=detail)

    async def _progress_ticker(
        self, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    ) -> None:
        """While a load runs: the latest progress again whenever 30 s passed without a report."""
        while True:
            await sleep(PROGRESS_REPORT_S)
            now = self._monotonic()
            if self._last_event is not None and now - self._last_progress >= PROGRESS_REPORT_S:
                await self._send_progress(self._last_event, now)

    async def _loading(self, folder: Path, work: Awaitable[T]) -> T:
        """A download into `folder`: its partials show as active in the inventory meanwhile."""
        self._load_folder = folder.name
        try:
            return await self._with_progress(work)
        finally:
            self._load_folder = None

    async def _with_progress(self, work: Awaitable[T]) -> T:
        self._last_step, self._last_event = None, None
        self._download_rate.reset()
        self._download_started_at = None
        ticker = asyncio.create_task(self._progress_ticker())
        try:
            return await work
        finally:
            self._download_rate.reset()
            self._download_started_at = None
            ticker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await ticker

    async def _load_model(self, args: LoadModelArgs, expires_at: int) -> str:
        release = args.model_release_id
        if self._lifecycle.locked():
            return "busy"
        async with self._lifecycle:
            manifest = args.manifest.model_dump(mode="json")
            files_id = args.weights_release_id
            if args.manifest.model_release_id != release or (
                files_id is not None and not valid_release_id(files_id)
            ):
                await self._status(error_code="bad_load_model")
                return "refused"
            try:
                verify_manifest(manifest, args.manifest_sig, self.config.control_key)
                if args.weights is not None:
                    self._check_weights(args.weights)
            except WeightsError as exc:
                await self._status(error_code=exc.code)
                return _order_code(exc.code)
            # Signed with the order; kept by release so another release's load can't widen them.
            self._served_aliases[release] = Aliases(tuple(args.served_aliases), args.aliases_until)
            if self._gives_up_other(args):
                # Load class (review U1): the box keeps serving as it was, nothing is deleted,
                # and the platform re-sends with `gives_up` from the reported serving_release.
                log_event(log, "replace_refused", reason="gives_up_not_served")
                await self._status(error_code=GIVES_UP_MISMATCH)
                return GIVES_UP_MISMATCH
            private = args.weights is not None and args.weights.source in TICKET_SOURCES

            same = await self._serves(release)
            returning = same and self.loaded_release != release
            if same:
                self.loaded_release, self._kept_release = release, None
            settings = dict(args.manifest.engine_settings)
            # The same release with only a new served name or admission table: switch the
            # manifest the agent reads, no engine restart.
            name_only = (
                same and self._shown_settings() != settings and self._live_only_change(manifest)
            )
            # The same release with new engine settings: restart only the engine, in place.
            new_settings = same and not name_only and self._shown_settings() != settings
            if new_settings or (self.loaded_release is not None and self.loaded_release != release):
                self.state = DRAINING
                await self._status(DRAINING, step="switching_model")
                await self.server.drain(SELF_DRAIN_S)
            if name_only:
                # Before the proof, so its evidence already names the new manifest hash.
                self._switch_name(release, manifest)
            self.state = STARTING
            if returning:
                await self._status(STARTING, step="returning")
            await self._status(STARTING, step="proof")

            loop = asyncio.get_running_loop()
            waiter: asyncio.Future[dict[str, Any]] = loop.create_future()
            self._key_waiters[release] = waiter
            if private:
                # Registered before the evidence goes out: the ticket may beat the next line.
                self._ticket_waiters[release] = loop.create_future()
            try:
                try:
                    # The GPUs were proven at this TD's join; a load proves the TDX side only.
                    ev = await self.collector.collect(
                        args.nonce, expires_at, release, full_gpu=False
                    )
                    await self._send("evidence", {"nonce": args.nonce, "evidence": ev})
                except AttestError as exc:
                    self.state = HARDWARE_VERIFIED if self.loaded_release is None else FAILED
                    await self._status(error_code=exc.code)
                    return "refused"
                except LineDownError:
                    # Said once the line is back (on_admitted), never a failed with no reason.
                    self.state = FAILED
                    self._failure = "line_dropped_during_proof"
                    return "engine_error"

                if new_settings:
                    return await self._restart_with_settings(release, manifest)
                if name_only:
                    await self._measure_new_manifest(release)
                if same:
                    self.state = ACTIVE
                    self.server.resume()
                    await self._status(
                        ACTIVE, step="engine_ready", detail=await self._engine_detail()
                    )
                    await self._rotate_e2e()
                    return OK

                if args.weights is not None:
                    return await self._load_hf_and_start(args, manifest, args.weights)
                try:
                    wk = await asyncio.wait_for(waiter, self.config.weights_key_timeout_s)
                except TimeoutError:
                    self.state = FAILED
                    await self._status(FAILED, error_code="weights_key_timeout")
                    return "unknown_model"
            finally:
                self._key_waiters.pop(release, None)
                self._ticket_waiters.pop(release, None)

            return await self._load_weights_and_start(args, manifest, wk)

    def _gives_up_other(self, args: LoadModelArgs) -> bool:
        """A replace that names what it gives up, while the engine serves another folder: the
        platform approved deleting that one, not this one (nothing is deleted)."""
        if args.disk != "replace" or args.gives_up is None or not self.serving_release:
            return False
        return self.serving_release not in (args.gives_up, self._folder_of(args))

    def _check_weights(self, spec: WeightsSpec) -> None:
        validate_weights(spec)
        # Without a TEE nothing keeps a private model's files or its token from the host. Only a
        # TEE box or an operator-attested box (run by Trishool) may take a ticket: an allow-list,
        # so any other mode, including one added later, is refused.
        if spec.source in TICKET_SOURCES and self.config.tee_mode not in PRIVATE_MODEL_MODES:
            raise WeightsError("private_needs_tee")

    async def _restart_with_settings(self, release: str, manifest: dict[str, Any]) -> str:
        """The loaded weights, a new engine generation with these settings. No weights reload,
        no agent restart. A failure reports FAILED and the box stays up for the next order."""
        settings = dict(manifest["engine_settings"])
        timeout = float(settings.get("ready_timeout_s", DEFAULT_ENGINE_READY_S))
        self._ready_timeout_s = timeout  # restarts of this release wait as long
        reset = getattr(self.server, "cache_reset", None)
        if reset is not None:
            reset()
        await self._status(STARTING, step="engine_settings")
        started = self._now_s()
        # A settings change is an engine start too: the same no-progress watch (U1) applies.
        watcher = asyncio.create_task(self._watch_engine_start("engine_settings"))
        try:
            await self.engine.start(
                self._model_dir or self.loader.model_dir(release), release, settings
            )
            await self._until_ready(watcher, timeout)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("engine_start_failed", exc_info=True)
            if getattr(exc, "code", "") in ("engine_start_timeout", ENGINE_START_STALLED):
                await self._stop_late_engine()
            self.state = FAILED
            code = getattr(exc, "code", "engine_failed")
            await self._status(FAILED, error_code=code, detail=self._crash_detail(exc))
            return "engine_error"
        finally:
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await watcher
        self.engine_started_at = started
        self._loaded_manifest = manifest
        self._set_public_name(None)  # the engine now runs under the manifest's own name
        self.state = ACTIVE
        self.server.resume()
        await self._status(ACTIVE, step="engine_ready", detail=await self._engine_detail())
        await self._rotate_e2e()
        return OK

    # ---- served name update -----------------------------------------------------------------

    async def _served_name_update(self, args: ServedNameUpdateArgs) -> str:
        """A new public name for the serving release, with no engine restart and no drain
        (agent/name_layer.py). Each refusal changes nothing."""
        release = args.model_release_id
        manifest = args.manifest.model_dump(mode="json")
        if args.manifest.model_release_id != release:
            return "refused"
        try:
            verify_manifest(manifest, args.manifest_sig, self.config.control_key)
        except WeightsError as exc:
            log_event(log, "name_update_refused", level=logging.WARNING, reason=exc.code)
            return "refused"
        if self._lifecycle.locked() or (
            self._order_task is not None and not self._order_task.done()
        ):
            return BUSY
        if not self._serves_loaded(release):
            log_event(log, "name_update_refused", reason=NOT_SERVING)
            return NOT_SERVING
        # 30 Dec: the admission table too (LIVE_KEYS), as a same-release load_model takes it:
        # the hub sends an approved release's admission change this way, no drain.
        if not self._live_only_change(manifest):
            log_event(log, "name_update_refused", reason=NAME_UPDATE_MISMATCH)
            return NAME_UPDATE_MISMATCH
        async with self._lifecycle:
            self._served_aliases[release] = Aliases(tuple(args.served_aliases), args.aliases_until)
            self._switch_name(release, manifest)
        await self._measure_new_manifest(release)
        await self._rotate_e2e()  # a new card for the new manifest hash; the hub rechecks
        return OK

    def _serves_loaded(self, release: str) -> bool:
        """Active, and the engine serves exactly this release from the folder it was loaded
        from (`run_order` has just read the engine)."""
        running = self._running_model_dir()
        return (
            self.state == ACTIVE
            and self.loaded_release == release
            and running is not None
            and self.serving_release == running.name
        )

    def _live_only_change(self, manifest: dict[str, Any]) -> bool:
        loaded = self._loaded_manifest
        return loaded is not None and differs_only_live(loaded, manifest)

    def _switch_name(self, release: str, manifest: dict[str, Any]) -> None:
        """The loaded manifest becomes this one: its served name is the public name, and the
        card and settings digest follow at once. Receipts keep the hash the current check
        measured until a check made after this one is named."""
        old_hash = self._weight_report.get("manifest_hash")
        new_hash = manifest_hash(manifest)
        self._loaded_manifest = manifest
        self._set_public_name(served_name_of(manifest))
        if new_hash != old_hash:
            self._name_updates += 1
            held = self._receipt_hash_hold[0] if self._receipt_hash_hold is not None else old_hash
            if isinstance(held, str) and held:
                self._receipt_hash_hold = (held, self._name_updates)
            self._weight_report = {**self._weight_report, "manifest_hash": new_hash}
        log_event(log, "served_name_updated", release_id=release)

    async def _measure_new_manifest(self, release: str) -> None:
        """The new manifest hash into RTMR3 where dstack takes it, as a load does."""
        try:
            await self.collector.measure_weights(release, str(self._weight_report["manifest_hash"]))
            self.weights_event_recorded = True
        except AttestError as exc:
            self.weights_event_recorded = False
            log_event(log, "weights_event_unavailable", code=exc.code)

    def _set_public_name(self, name: str | None) -> None:
        """The name layer's public name; its settings (admission) follow: None means the
        engine's own, a name means the loaded manifest's."""
        self._public_name = name
        set_public = getattr(self.server, "set_public_name", None)
        if set_public is not None:
            set_public(name)
        set_live = getattr(self.server, "set_live_settings", None)
        if set_live is not None:
            live = None if name is None or self._loaded_manifest is None else self._loaded_manifest
            set_live(None if live is None else dict(live["engine_settings"]))

    async def _adopt_engine(self, model_dir: Any, release: str, settings: dict[str, Any]) -> bool:
        """Model resume (D62): this agent restarted, but the engine container still serves this
        release from these weights (just checked against the manifest), so it is taken over
        rather than restarted. Only when nothing is loaded in this process yet."""
        adopt = getattr(self.engine, "adopt", None)
        if adopt is None or self.loaded_release is not None:
            return False
        try:
            return bool(await adopt(model_dir, release, settings))
        except Exception:
            log.warning("engine_adopt_failed", exc_info=True)
            return False

    async def _watch_engine_start(self, step: str) -> None:
        """While the engine starts: GPU memory loaded, the supervisor's phase and how long
        nothing moved, in a status at once on a new phase and every 30 s otherwise (out-of-step
        N2, N3). Past the no-progress window (U1, N5 live) the engine is restarted once; past it
        again this returns, and the start fails `engine_start_stalled`. A slow start that shows
        any sign of life never gets here."""
        watch = EngineStartWatch(now=self._monotonic())
        self._engine_gpu_mib = None
        self._engine_sub_step = None
        # The memory in use before the engine loads anything is what "loaded" counts from.
        watch.observe(await self._read_gpu(), {}, self._monotonic())
        sent_at, last_phase, restarted = self._monotonic(), None, False
        while True:
            await asyncio.sleep(self._engine_progress_s)
            now = self._monotonic()
            fields = watch.observe(await self._read_gpu(), await self._start_progress(), now)
            phase = (fields.get("engine_phase"), fields.get("engine_phase_done"))
            if phase != last_phase or now - sent_at >= PROGRESS_REPORT_S:
                last_phase, sent_at = phase, now
                now_step, now_detail = self._start_step_now(step, now)
                await self._status(STARTING, step=now_step, detail={**fields, **now_detail})
            if not watch.would_give_up(now):
                continue
            log_event(
                log,
                "engine_start_stalled",
                level=logging.WARNING,
                idle_s=fields["idle_s"],
                restarted=restarted,
            )
            if restarted:
                return
            restarted = True
            await self.engine.restart(ENGINE_START_STALLED)
            self._engine_sub_step = None
            watch.restarted(self._monotonic())
            step = "engine_restart"
            await self._status(STARTING, step=step, detail=fields)

    async def _engine_step(self, step: str, detail: dict[str, Any]) -> None:
        """A start-up step the engine reached (box protocol, Status steps): sent at once, and
        kept so the start's regular status repeats it rather than the step the start began with."""
        self._engine_sub_step = (step, detail, self._monotonic())
        await self._status(STARTING, step=step, detail=detail)

    def _start_step_now(self, began_with: str, now: float) -> tuple[str, dict[str, Any]]:
        """The step a regular start status names: the engine's last start-up step, if any. A
        warm-up try says how long it has run (`elapsed_ms`), so a long try reads as progress."""
        if self._engine_sub_step is None:
            return began_with, {}
        step, detail, since = self._engine_sub_step
        if step == "warm_up":
            return step, {**detail, "elapsed_ms": int((now - since) * 1000)}
        return step, dict(detail)

    async def _until_ready(
        self,
        watcher: asyncio.Task[None],
        timeout_s: float,
        gone: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """The engine's wait_ready, unless the start watch gives up first (U1): then the start
        fails `engine_start_stalled`; or the engine's container exits first: `engine_crash`.
        A watch that fails by a bug never fails a start."""
        ready = asyncio.create_task(self.engine.wait_ready(timeout_s))
        exited = asyncio.create_task(gone()) if gone is not None else None
        try:
            waits = {ready, watcher} if exited is None else {ready, watcher, exited}
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            if not ready.done() and exited is not None and exited.done():
                if exited.exception() is None:
                    raise EngineError("engine_crash")
                log.error("engine_exit_watch_failed", exc_info=exited.exception())
                await asyncio.wait({ready, watcher}, return_when=asyncio.FIRST_COMPLETED)
            if ready.done() or watcher.exception() is not None:
                if not ready.done():
                    log.error("engine_start_watch_failed", exc_info=watcher.exception())
                await ready
                return
            raise EngineError("engine_start_stalled")
        finally:
            for task in (ready, exited):
                if task is not None:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task

    async def _read_gpu(self) -> dict[str, int]:
        gpu = await self.gpu_reader.read()
        if isinstance(gpu.get("gpu_mem_used_mib"), int):
            self._engine_gpu_mib = gpu["gpu_mem_used_mib"]
        return gpu

    def _crash_detail(self, exc: BaseException) -> dict[str, Any] | None:
        """A crash report for `status.detail.crash` (box protocol, Status): the engine's codes
        and numbers, plus the GPU memory in use at the last read before it failed."""
        crash = getattr(exc, "crash", None)
        if not isinstance(crash, dict):
            return None
        if self._engine_gpu_mib is not None:
            numbers = {**crash.get("numbers", {}), "gpu_mem_used_mib": self._engine_gpu_mib}
            crash = crash_reason.clean({**crash, "numbers": numbers}) or crash
        return {"crash": crash}

    async def _start_progress(self) -> dict[str, Any]:
        read = getattr(self.engine, "start_progress", None)
        if read is None:
            return {}
        try:
            return dict(await read())
        except Exception:
            log.debug("engine_progress_failed", exc_info=True)
            return {}

    async def _engine_ready(self) -> bool:
        try:
            return await self.engine.is_ready()
        except Exception:
            log.debug("engine_ready_probe_failed", exc_info=True)
            return False

    async def _load_weights_and_start(
        self, args: LoadModelArgs, manifest: dict[str, Any], wk: dict[str, Any]
    ) -> str:
        release = args.model_release_id
        # Only a model that was loaded moves aside: a re-sent order (loaded is already None)
        # must not wipe which release the still-running engine serves (N62).
        if self.loaded_release is not None and self.loaded_release != release:
            # The old model is being replaced and the platform has moved this box to the new
            # release: a proof in this window (a recheck) names no model, never the old one,
            # which the platform would refuse for good.
            self._kept_release, self.loaded_release = self.loaded_release, None
        files_id = args.weights_release_id or release
        key: bytes | None = None
        try:
            wrapped = {name: wk[name] for name in ("epk", "nonce", "ct")}
            key = unwrap_key(wrapped, self.keys.exchange, self.keys.kex_pubkey, release)
            links = None
            if "urls" in wk:
                if "urls_expires_at" not in wk:
                    raise WeightsError("urls_unwrap_failed")  # links always come with their end
                urls = unwrap_urls(wk["urls"], self.keys.exchange, self.keys.kex_pubkey, release)
                expires_at = int(wk["urls_expires_at"])
                links = SignedLinks(urls, expires_at, self._links_source(release), self._clock_ms)
            total = sum(f.size for f in args.manifest.files)
            folder = self.loader.model_dir(files_id)
            await self._make_room(args, folder, total)
            report = await self._loading(
                folder, self.loader.load(manifest, key, links=links, files_id=files_id)
            )
        except WeightsError as exc:
            self.state = FAILED
            await self._status(FAILED, error_code=exc.code, detail=_weights_detail(exc))
            return _order_code(exc.code)
        finally:
            key = None  # drop the data key reference as soon as the load is over
        return await self._start_loaded(
            args, report.to_message(), self.loader.model_dir(files_id), None
        )

    async def _load_hf_and_start(
        self, args: LoadModelArgs, manifest: dict[str, Any], spec: WeightsSpec
    ) -> str:
        """Hugging Face weights at the pinned commit (or the copy already on disk for this
        root). A private repo's token comes from the platform's ticket, in memory only."""
        release = args.model_release_id
        # Only a model that was loaded moves aside: a re-sent order (loaded is already None)
        # must not wipe which release the still-running engine serves (N62).
        if self.loaded_release is not None and self.loaded_release != release:
            # as in _load_weights_and_start: never name the old model
            self._kept_release, self.loaded_release = self.loaded_release, None
        tokens = None
        if spec.source in TICKET_SOURCES:
            # A gated repo's token is for the account (resource), a private repo's for the repo.
            resource = spec.resource or spec.repo
            tokens = TicketTokens(resource, self._ticket_source(release), self._exchange)
        folder = self.hf_loader.model_dir(spec.merkle_root)
        try:
            on_disk = await asyncio.to_thread(self.hf_loader.on_disk, spec)
            if tokens is not None and not on_disk:
                # Swap the first ticket now: it lives ~5 minutes, a cache check can take longer.
                # Every file already on disk: the check needs no token, so none is swapped and
                # a network cut cannot fail the load (disk before network, N62).
                await tokens.header()
            total = sum(f.size for f in spec.manifest)
            donors = await asyncio.to_thread(self.hf_loader.donors, spec)
            await self._make_room(args, folder, total, donors)
            report = await self._loading(folder, self.hf_loader.load(spec, tokens))
        except WeightsError as exc:
            self.state = FAILED
            await self._status(FAILED, error_code=exc.code, detail=_weights_detail(exc))
            return _order_code(exc.code)
        finally:
            tokens = None
        hashes = WeightHashes(manifest_hash=manifest_hash(manifest), files=report.files)
        return await self._start_loaded(args, hashes, folder, spec.merkle_root)

    async def _make_room(
        self, args: LoadModelArgs, target: Path, total: int, donors: dict[str, int] | None = None
    ) -> None:
        """Free disk for the new model as the order says. `keep`: older unprotected models go,
        oldest first, never the running one. `replace`: the running model goes first, room or
        not, after its engine has stopped (an open file's space is not freed), then
        others if still needed. Raises disk_full, deleting nothing, when that is not enough.
        `donors` ({folder: bytes}) hold files the load will hard-link: they take no new space
        and are never deleted to make it, not even the running model under `replace`."""
        donors = donors or {}
        running = self._running_model_dir()
        current = running.name if running is not None and running != target else None
        if current in donors:
            current = None
        protected = {target.name, *args.protect, *donors}
        have = await asyncio.to_thread(self.cache.folder_bytes, target.name)
        need = room_needed(total, have + sum(donors.values()))
        if args.disk == "replace" and current is not None:
            first = [current]
        else:
            first = []
            protected |= {current} if current else set()
        victims = await asyncio.to_thread(self.cache.plan_room, need, protected, first)
        if not victims:
            return
        if current in victims:
            # Unload first. A running engine holds its files open, so their space is freed
            # only once its process is gone; stop() returns only then.
            await self._status(STARTING, step="unloading_old_model")
            try:
                await self.engine.stop(ENGINE_STOP_S)
            except EngineError as exc:
                raise WeightsError(exc.code) from exc
            self._model_dir = None
            self.serving_release = ""  # stopped: nothing serves until the new release does
            self._kept_release = None
            self.weights_root = None
            self.engine_started_at = None
        # After any unload, so the heartbeat words keep their order (unloading, then deleting).
        await self._status(STARTING, step="making_room")
        await self._status(STARTING, step="deleting_old_model")
        free_before = (await asyncio.to_thread(self.cache.usage))[1]
        held = await asyncio.to_thread(self._delete_models, victims)
        log_event(
            log, "models_deleted", **self._delete_ids(args), count=len(victims), bytes_freed=held
        )
        await self._status(STARTING, step="old_model_deleted", detail={"bytes_freed": held})
        await self._verify_delete(victims, held, free_before, self._delete_ids(args))

    def _delete_models(self, victims: list[str]) -> int:
        """Delete these model folders; the bytes they held."""
        held = sum(self.cache.folder_bytes(name) for name in victims)
        self.cache.remove(victims)
        return held

    def _delete_ids(self, args: LoadModelArgs) -> dict[str, str]:
        """The box and the release being loaded, for the delete's log lines."""
        return {"server_id": self.client.server_id or "", "release_id": args.model_release_id}

    async def _verify_delete(
        self,
        victims: list[str],
        held: int,
        free_before: int,
        ids: dict[str, str],
        state: str = STARTING,
    ) -> None:
        """After a delete: the folders are gone and off the disk list (measured afresh, so the
        next heartbeat carries it), and the free space grew by what they held. A folder still
        there stops the load (the download would not fit); too little space freed is said and
        the download goes on, since a real shortfall ends in disk_full."""
        listed = await asyncio.to_thread(self.cache.report)
        free_after = (await asyncio.to_thread(self.cache.usage))[1]
        gained = max(free_after - free_before, 0)
        detail = {"bytes_expected": held, "bytes_freed": gained}
        survivors = [name for name in victims if name in listed]
        if survivors:
            await self._delete_check_failed(
                "folder_still_there", detail, ids, len(survivors), state
            )
            raise WeightsError("delete_failed")
        if gained * 100 < held * DELETE_FREED_MIN_PERCENT:
            await self._delete_check_failed("freed_less_than_expected", detail, ids, 0, state)
            return
        log_event(log, "delete_verified", **ids, bytes_freed=gained, free_bytes=free_after)
        await self._status(
            state,
            step="delete_verified",
            detail={"bytes_freed": gained, "free_bytes": free_after},
        )

    async def _delete_check_failed(
        self, reason: str, detail: dict[str, int], ids: dict[str, str], left: int, state: str
    ) -> None:
        log_event(
            log, "delete_verify_failed", logging.WARNING, **ids, reason=reason, count=left, **detail
        )
        await self._status(state, step="delete_verify_failed", error_code=reason, detail=detail)

    async def _clean(self, args: CleanArgs) -> str:
        """Delete every model folder not in the keep-list. Refused, deleting nothing, when the
        list leaves out the folder the engine was started from (a serving or kept release, or
        one an engine heal restarts): that needs the platform's explicit reset (§9 Q3)."""
        if self._lifecycle.locked():
            return "busy"
        async with self._lifecycle:
            if args.reset:
                return await self._empty_box()
            keep = set(args.keep)
            running = self._running_model_dir()
            if running is not None and running.name not in keep:
                log_event(log, "clean_refused", reason="serving_not_kept")
                return "refused"
            models = await asyncio.to_thread(self.cache.models)
            victims = [model.name for model in models if model.name not in keep]
            if not victims:
                return OK
            ids = {"server_id": self.client.server_id or "", "release_id": ""}
            await self._status(step="deleting_old_model")
            free_before = (await asyncio.to_thread(self.cache.usage))[1]
            held = await asyncio.to_thread(self._delete_models, victims)
            log_event(log, "models_deleted", **ids, count=len(victims), bytes_freed=held)
            await self._status(step="old_model_deleted", detail={"bytes_freed": held})
            try:
                await self._verify_delete(victims, held, free_before, ids, self.state)
            except WeightsError:
                return "engine_error"
            return OK

    async def _empty_box(self) -> str:
        """The staff full reset ("Empty this box"): stop the engine, delete every model folder,
        then wait Unassigned (`hardware_verified` / `idle`) for a model by the normal path. Same
        box, no re-join. The platform drains first; new requests stop here in any case."""
        if self.state == ACTIVE:
            self.state = DRAINING
            # Said before the wait for running answers.
            await self._status(DRAINING, step="draining", observe=False)
            await self.server.drain(SELF_DRAIN_S)
        ids = {"server_id": self.client.server_id or "", "release_id": ""}
        if self.serving_release or self._running_model_dir() is not None:
            await self._status(step="unloading_old_model", observe=False)
            try:
                await self.engine.stop(ENGINE_STOP_S)
            except EngineError as exc:
                log_event(log, "box_empty_failed", **ids, reason=exc.code)
                self.state = FAILED
                await self._status(FAILED, error_code=exc.code)
                return "engine_error"
        self._forget_model()
        victims = [model.name for model in await asyncio.to_thread(self.cache.models)]
        if victims:
            await self._status(step="deleting_old_model", observe=False)
            free_before = (await asyncio.to_thread(self.cache.usage))[1]
            held = await asyncio.to_thread(self._delete_models, victims)
            log_event(log, "models_deleted", **ids, count=len(victims), bytes_freed=held)
            await self._status(step="old_model_deleted", detail={"bytes_freed": held})
            try:
                await self._verify_delete(victims, held, free_before, ids, self.state)
            except WeightsError as exc:
                # Every exit ends in a defined state with a status: never `draining` with the
                # engine stopped and nothing to heal it.
                log_event(log, "box_empty_failed", **ids, reason=exc.code)
                self.state = FAILED
                await self._status(FAILED, error_code=exc.code)
                return "engine_error"
        self.state = HARDWARE_VERIFIED
        log_event(log, "box_emptied", **ids, count=len(victims))
        return OK

    def _forget_model(self) -> None:
        """The engine is stopped: nothing is loaded, kept or served any more."""
        self.loaded_release, self._kept_release, self._model_dir = None, None, None
        self.weights_root, self.engine_started_at = None, None
        self._weight_report = {}
        self.serving_release = ""
        self._loaded_manifest, self._receipt_hash_hold = None, None
        self._set_public_name(None)

    async def _serves(self, release: str) -> bool:
        """The engine is up and serving this release: the loaded one, or the one a failed
        keep load left running."""
        if self.loaded_release == release:
            return await self._engine_ready()
        if self.loaded_release is not None or self._kept_release != release:
            return False
        return await self._engine_ready() and await self.engine.served_model() == release

    def _running_model_dir(self) -> Path | None:
        """The folder the engine serves from: this process's load, or (after an agent restart)
        the one the engine's last start names."""
        if self._model_dir is not None:
            return self._model_dir
        named = getattr(self.engine, "running_model_dir", None)
        return named() if named is not None else None

    def _ticket_source(self, release: str) -> Callable[[], Awaitable[str]]:
        """The first ticket is the one the load's proof brought; later ones are asked for."""
        first = True

        async def next_ticket() -> str:
            nonlocal first
            fut = self._ticket_waiters.get(release)
            if first and fut is not None:
                body = await self._await_answer(release, self._ticket_waiters, fut, "hf_ticket")
            else:
                body = await self._ask_again(release, self._ticket_waiters, "hf_ticket")
            first = False
            wrapped = body["ticket"]
            if not isinstance(wrapped, dict):
                raise WeightsError("ticket_unwrap_failed")
            return unwrap_ticket(wrapped, self.keys.exchange, self.keys.kex_pubkey, release)

        return next_ticket

    def _links_source(self, release: str) -> Callable[[], Awaitable[tuple[dict[str, str], int]]]:
        async def new_links() -> tuple[dict[str, str], int]:
            body = await self._ask_again(release, self._url_waiters, "weights_urls")
            urls = unwrap_urls(body["urls"], self.keys.exchange, self.keys.kex_pubkey, release)
            return urls, int(body["expires_at"])

        return new_links

    async def _ask_again(
        self, release: str, waiters: dict[str, asyncio.Future[dict[str, Any]]], answer: str
    ) -> dict[str, Any]:
        """Send `{answer}_request` for the release and wait for the platform's `{answer}`. The
        platform may first send `grant_challenge`: the box answers with a fresh proof bound to
        the release, so only a box still proven gets the grant. `grant_refused` ends the load."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.config.weights_key_timeout_s
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        waiters[release] = fut
        events: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
        self._grant_events[release] = events
        try:
            await self._send_ask(release, answer, deadline)
            next_ask = loop.time() + self._ask_retry_s
            while not fut.done():
                event = asyncio.ensure_future(events.get())
                await asyncio.wait(
                    {fut, event},
                    timeout=max(min(deadline, next_ask) - loop.time(), 0.0),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not event.done():
                    event.cancel()
                    if fut.done():
                        break
                    if loop.time() >= deadline:
                        raise WeightsError(f"{answer}_timeout")
                    # Silence: the platform may be in an outage; it expects the box to ask again.
                    await self._send_ask(release, answer, deadline)
                    next_ask = loop.time() + self._ask_retry_s
                    continue
                kind, body = event.result()
                if kind == "grant_refused":
                    raise WeightsError("weights_grant_refused", str(body["code"]))
                await self._prove_for_grant(release, body)
            return fut.result()
        finally:
            waiters.pop(release, None)
            self._grant_events.pop(release, None)

    async def _send_ask(self, release: str, answer: str, deadline: float) -> None:
        loop = asyncio.get_running_loop()
        while True:
            wait = self._last_ask.get(release, float("-inf")) + self._reask_min_s - loop.time()
            if wait > 0:
                if loop.time() + wait > deadline:
                    raise WeightsError(f"{answer}_timeout")
                await asyncio.sleep(wait)
            try:
                await self._send(f"{answer}_request", {"model_release_id": release})
                self._last_ask[release] = loop.time()
                return
            except LineDownError:
                if loop.time() + TICKET_RESEND_S > deadline:
                    raise WeightsError(f"{answer}_timeout") from None
                await asyncio.sleep(TICKET_RESEND_S)

    async def _prove_for_grant(self, release: str, challenge: dict[str, Any]) -> None:
        try:
            evidence = await self.collector.collect(
                challenge["nonce"], challenge["expires_at"], release, full_gpu=False
            )
            await self._send("evidence", {"nonce": challenge["nonce"], "evidence": evidence})
        except AttestError as exc:
            raise WeightsError("weights_grant_refused", exc.code) from None
        except LineDownError:
            raise WeightsError("weights_grant_refused", "line_down") from None

    async def _await_answer(
        self,
        release: str,
        waiters: dict[str, asyncio.Future[dict[str, Any]]],
        fut: asyncio.Future[dict[str, Any]],
        answer: str,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        try:
            return await asyncio.wait_for(
                fut, self.config.weights_key_timeout_s if timeout_s is None else timeout_s
            )
        except TimeoutError:
            raise WeightsError(f"{answer}_timeout") from None
        finally:
            waiters.pop(release, None)

    async def _exchange(self, ticket: str, repo: str) -> Any:
        if self._http is not None:
            return await exchange_ticket(self._http, ticket, repo)
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=15.0)) as client:
            return await exchange_ticket(client, ticket, repo)

    async def _start_loaded(
        self,
        args: LoadModelArgs,
        hashes: WeightHashes,
        model_dir: Path,
        weights_root: str | None,
    ) -> str:
        """Weights checked and on disk: record them, then start (or adopt) the engine."""
        release = args.model_release_id
        # Another engine start: a name layer and its held receipt hash end here.
        self._loaded_manifest, self._receipt_hash_hold = None, None
        self._set_public_name(None)
        self._weight_report = hashes.model_dump(mode="json")
        self.weights_root = weights_root
        self._model_dir = model_dir
        # dstack 0.6.0 removed EmitEvent (apps can no longer extend RTMR3), so on today's images
        # the event is refused. The weights stay bound by the signed manifest and every receipt;
        # the event is extra evidence where dstack allows it, never a reason to stop serving.
        try:
            await self.collector.measure_weights(release, str(self._weight_report["manifest_hash"]))
            self.weights_event_recorded = True
        except AttestError as exc:
            self.weights_event_recorded = False
            log_event(log, "weights_event_unavailable", code=exc.code)
        settings = dict(args.manifest.engine_settings)
        timeout = float(settings.get("ready_timeout_s", DEFAULT_ENGINE_READY_S))
        self._ready_timeout_s = timeout  # restarts of this release wait as long
        reset = getattr(self.server, "cache_reset", None)
        if reset is not None:
            reset()
        adopted = await self._adopt_engine(model_dir, release, settings)
        await self._status(STARTING, step="engine_adopted" if adopted else "engine_starting")
        started = self._now_s()
        step = "engine_adopted" if adopted else "engine_starting"
        watcher = asyncio.create_task(self._watch_engine_start(step))
        try:
            if not adopted:
                await self.engine.start(model_dir, release, settings)
            await self._until_ready(watcher, timeout)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("engine_start_failed", exc_info=True)
            if getattr(exc, "code", "") in ("engine_start_timeout", ENGINE_START_STALLED):
                await self._stop_late_engine()
            self.state = FAILED
            code = getattr(exc, "code", "engine_failed")
            await self._status(FAILED, error_code=code, detail=self._crash_detail(exc))
            return "engine_error"
        finally:
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await watcher
        # An adopted engine started before this agent: its start time comes from its metrics.
        self.engine_started_at = None if adopted else started
        self.loaded_release, self._kept_release = release, None
        self._loaded_manifest = args.manifest.model_dump(mode="json")
        with contextlib.suppress(OSError):
            self.cache.mark_used(model_dir.name)
        self.state = ACTIVE
        self.server.resume()
        await self._status(ACTIVE, step="engine_ready", detail=await self._engine_detail())
        await self._rotate_e2e()
        return OK

    # ---- lifecycle --------------------------------------------------------------------------

    def request_stop(self) -> None:
        self._stop.set()

    def _on_watchdog_fault(self, code: str) -> None:
        """A local fault stayed up (the hour already had a reboot). Send it when the line is up."""
        self._held_fault = code
        self.state = FAILED
        loop = self._loop
        if loop is None or not loop.is_running():
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._schedule_held_fault)

    def _schedule_held_fault(self) -> None:
        self._held_send = asyncio.create_task(self._send_held_fault())

    async def _send_held_fault(self) -> None:
        code = self._held_fault
        if not code:
            return
        self.state = FAILED
        await self._status(FAILED, error_code=code)

    async def _gpu_health(self) -> list[dict[str, Any]]:
        return await gpu_health(self.gpu_tools)

    async def _gpu_probe(self) -> list[dict[str, Any]] | None:
        try:
            return await gpu_health(self.gpu_tools)
        except Exception:
            log.debug("gpu_probe_failed", exc_info=True)
            return None

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        await self._sweep()
        if self._held_fault:
            self._held_send = asyncio.create_task(self._send_held_fault())
        tasks = [
            asyncio.create_task(self.client.run()),
            asyncio.create_task(
                self._contained(
                    "watchdog", lambda: self.watchdog.run(self.config.watchdog_interval_s)
                )
            ),
            asyncio.create_task(self._contained("engine_watch", self._watch_engine)),
            asyncio.create_task(self._contained("engine_live", self._watch_engine_live)),
            asyncio.create_task(self._contained("e2e_lifetime", self._e2e_lifetime)),
            # The engine log goes to the platform always, start-up and serving.
            asyncio.create_task(self._contained("engine_log", self.engine_log.run)),
        ]
        if self.launcher_watch is not None:
            tasks.append(asyncio.create_task(self._contained("launcher", self.launcher_watch.run)))
        stop = asyncio.create_task(self._stop.wait())
        try:
            done, _ = await asyncio.wait([*tasks, stop], return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if t is not stop:
                    t.result()
        finally:
            await self.shutdown([*tasks, stop])

    async def _sweep(self) -> None:
        """Start-up: old partial downloads go (none runs yet), only inside `models`."""
        swept = await asyncio.to_thread(self.cache.sweep_partials)
        if swept:
            log_event(log, "partials_swept", count=len(swept))

    async def _contained(
        self, name: str, watcher: Callable[[], Awaitable[None]], retry_s: float = WATCHER_RETRY_S
    ) -> None:
        """Run one watcher until stop. An error in it is logged and the watcher started again
        after retry_s: a bug in a side task must not take down the line or a load."""
        while not self._stop.is_set():
            try:
                await watcher()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.log(
                    logging.ERROR,
                    "watcher_failed",
                    exc_info=True,
                    extra=event_extra("watcher_failed", watcher=name),
                )
            else:
                return
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop.wait(), retry_s)

    async def _watch_engine(self) -> None:
        """While the box is active, notice an engine exit and fail within one poll."""
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), self._engine_watch_s)
            except TimeoutError:
                pass
            else:
                return
            self._hardware_fault()  # latch a GPU fault as soon as it is seen
            if self.state != ACTIVE:
                continue
            await self._say_engine_restarted()
            code = self._engine_exit_code()
            if not code or self.state != ACTIVE:
                continue
            if self.launcher_watch is not None and self.launcher_watch.busy():
                continue  # the launcher is swapping or restarting it: its work, not a crash
            self.state = FAILED
            await self._status(FAILED, error_code=code, detail=self._serving_crash())
            await self._heal_engine()

    async def _watch_engine_live(self) -> None:
        """While the box is active, notice an engine that is alive but stuck (slow vs stuck S1):
        it fails `engine_hung`, which takes it out of routing at once (as a crash does), and the
        same self-heal restarts the engine. The watch starts afresh each time the box is active."""
        watch: ServingWatch | None = None
        restarting_since: float | None = None
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), self._serving_check_s)
            except TimeoutError:
                pass
            else:
                return
            if self.state != ACTIVE:
                watch, restarting_since = None, None
                continue
            look = await self._engine_look()
            if look is None or self.state != ACTIVE:
                continue
            now = self._monotonic()
            if self._supervisor_restarting():
                # GPU-4 (13 Dec): the engine crashed (an exit 0 after EngineDeadError too) and the
                # supervisor is restarting it. A failing /health is that restart, not a hang:
                # stand down, so no second restart throws it away; the crash watch says it once
                # it is back. Only as long as an engine start may take, then the watch resumes.
                restarting_since = now if restarting_since is None else restarting_since
                if now - restarting_since < self._ready_timeout_s:
                    watch = None
                    continue
            else:
                restarting_since = None
            watch = watch or ServingWatch(now=now, no_progress_s=self.config.engine_no_progress_s)
            reason = watch.observe(look, self.in_flight(), now)
            if reason is None:
                continue
            log_event(
                log,
                "engine_hung",
                level=logging.WARNING,
                reason=reason,
                idle_s=watch.idle_s(now),
                in_flight=self.in_flight(),
            )
            watch = None
            self.state = FAILED
            await self._status(FAILED, error_code="engine_hung")
            await self._heal_engine()

    def _supervisor_restarting(self) -> bool:
        probe = getattr(self.engine, "restarting", None)
        if probe is None:
            return False
        try:
            return probe() is True
        except Exception:
            log.debug("engine_restarting_probe_failed", exc_info=True)
            return False

    async def _engine_look(self) -> EngineLook | None:
        look = getattr(self.engine, "liveness", None)
        if look is None:
            return None
        return await look(HEALTH_TIMEOUT_S)

    async def _say_engine_restarted(self) -> None:
        """Operator 10 Dec (b): the engine crashed while serving and its automatic restart came
        back: one status, "engine restarted after a crash", with the crash it recovered from
        (codes only) and how many times this start restarted so far (vectors rev 15). The box
        keeps serving; nothing is failed."""
        report = getattr(self.engine, "restart_report", None)
        seen = report() if report is not None else None
        if seen is None or seen[:2] == self._restart_said:
            return
        run, count, crash = seen
        detail = {"crash": crash, "restarts": count, "restart_id": run}
        if not await self._status(ACTIVE, step="engine_restarted", detail=detail):
            return  # the line was down: said on a later look, never lost
        log_event(log, "engine_restarted", reason=crash["reason"], count=count)
        self._restart_said = (run, count)
        try:
            self._restart_file.write_text(json.dumps({"run": run, "count": count}))
        except OSError:
            log.warning("engine_restart_unwritable", exc_info=True)

    async def _say_last_restart_again(self) -> None:
        """After admitted: the last restart said, once more. A status written into a line the
        hub had already closed is lost and nothing acknowledges it (bsr-test crash-5); the
        platform drops repeats by (restart_id, restarts). Only while the box is active and the
        engine's record is still that restart."""
        report = getattr(self.engine, "restart_report", None)
        seen = report() if report is not None else None
        if self.state != ACTIVE or seen is None or seen[:2] != self._restart_said:
            return
        run, count, crash = seen
        detail = {"crash": crash, "restarts": count, "restart_id": run}
        await self._status(ACTIVE, step="engine_restarted", detail=detail)

    def _read_restart_said(self) -> tuple[str, int] | None:
        """The last automatic restart said, from the data disk; None if none or unreadable
        (then a restart may be said once more, never lost)."""
        try:
            saved = json.loads(self._restart_file.read_text())
            return str(saved["run"]), int(saved["count"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _serving_crash(self) -> dict[str, Any] | None:
        """The engine's own report of a crash while serving (codes only), if it has one."""
        report = getattr(self.engine, "crash_report", None)
        crash = report() if report is not None else None
        return {"crash": crash} if isinstance(crash, dict) else None

    async def _heal_engine(self) -> None:
        """Restart only the engine (never the agent or the box), at each wait in turn. Stops as
        soon as it serves again, or when anything else acts on the box (an order holds the
        lifecycle lock or changes the state). After the last try it stays failed for the hub."""
        for delay in self._heal_delays_s:
            try:
                await asyncio.wait_for(self._stop.wait(), delay)
            except TimeoutError:
                pass
            else:
                return
            if self.state != FAILED or self._lifecycle.locked():
                return
            if self._hardware_fault():
                # Design §12a: no self-heal after a GPU fault; a person or the miner acts first.
                log_event(log, "engine_heal_skipped", level=logging.WARNING, reason="gpu_fault")
                return
            log_event(log, "engine_heal", delay_s=delay)
            if self.launcher_watch is not None:
                result = await self.launcher_watch.heal_restart("self_heal")
            else:
                result = await self._restart_engine("self_heal")
            if result == TRAINING_REFUSED:
                # D27: a training claim owns the box; the engine is stopped on purpose.
                log_event(log, "engine_heal_skipped", reason=TRAINING_REFUSED)
                return
            if result == OK and self.state == ACTIVE:
                return
        log_event(log, "engine_heal_gave_up", level=logging.WARNING)
        await self._status(FAILED, error_code="engine_heal_gave_up")

    def _hardware_fault(self) -> bool:
        """A GPU hardware fault in this boot: latched here and on the data disk."""
        return bool(self._latch_gpu_fault()) or self._gpu_fault < 0

    def gpu_fault_xid(self) -> int | None:
        """The first §12a GPU fault XID latched in this boot, 0 = none: in every heartbeat
        (vectors rev 12.1, R15). It never changes within a boot. None while a latch it could
        not read hides what it was: the field is left out (rev 14)."""
        latched = self._latch_gpu_fault()
        return None if latched == 0 and self._gpu_fault < 0 else latched

    def join_gpu_fault_xid(self) -> int | None:
        """For the join's `declared` (R17): the latch of this boot, else the since-boot kernel
        log reduced to its first §12a XID (0 = none seen); None when the box cannot tell (no
        readable since-boot source, or a latch it could not read): the field is then left out."""
        if self._gpu_fault < 0:
            return None
        latched = self._latch_gpu_fault()
        if latched:
            return latched
        watcher = self.client.xid_watcher()
        if watcher is not None and watcher.knows_since_boot():
            return 0
        return first_fault_since_boot(self.config.data_dir / "engine" / "control")

    def _latch_gpu_fault(self) -> int:
        watcher = self.client.xid_watcher()
        seen = watcher.hardware_fault() if watcher is not None else 0
        latched = max(self._gpu_fault, 0)
        first = latch_fault(latched, seen)
        if first != latched:
            self._gpu_fault = first
            log_event(log, "gpu_fault_latched", level=logging.WARNING, code=str(first))
            try:
                self._fault_file.parent.mkdir(parents=True, exist_ok=True)
                self._fault_file.write_text(json.dumps({"boot_id": self._boot_id, "xid": first}))
            except OSError:
                log.warning("gpu_fault_unwritable", exc_info=True)
        return first

    def _gpu_fault_code(self) -> str | None:
        """Why model orders are refused (§12a), or None: the watchdog's own GPU fault, else a
        latched hardware XID. A latch that could not be read counts (fail closed)."""
        if self._held_fault in (FAULT_GPU_GONE, FAULT_GPU_BROKEN):
            return self._held_fault
        return FAULT_GPU_BROKEN if self._hardware_fault() else None

    def _read_gpu_fault(self) -> int:
        """The fault latched earlier in this boot, else 0. A latch from another boot is
        dropped (the box rebooted, so its GPUs are proven again at join). One that can't be
        read is -1: model orders are refused (fail closed), though no XID can be named."""
        try:
            text = self._fault_file.read_text()
        except FileNotFoundError:
            return 0
        except OSError:
            return -1
        try:
            saved = json.loads(text)
            boot, xid = saved["boot_id"], int(saved["xid"])
        except (ValueError, KeyError, TypeError):
            return -1
        if boot != self._boot_id:
            self._fault_file.unlink(missing_ok=True)
            return 0
        return xid

    async def _stop_late_engine(self) -> None:
        """An engine that never got ready is stopped: it must not turn ready later, unreported."""
        try:
            await self.engine.stop(ENGINE_STOP_S)
        except EngineError:
            log.warning("late_engine_stop_failed", exc_info=True)

    async def _drain_for_stop(self) -> None:
        if self.state == ACTIVE:
            self.state = DRAINING
            log_event(log, "drain", reason=SHUTDOWN_REASON)
            await self._status(DRAINING)
        await self.server.drain(SHUTDOWN_DRAIN_S)

    def _engine_exit_code(self) -> str | None:
        probe = getattr(self.engine, "exit_error", None)
        if probe is None:
            return None
        try:
            code = probe()
        except Exception:
            log.debug("engine_exit_probe_failed", exc_info=True)
            return None
        return code if isinstance(code, str) and code else None

    async def shutdown(self, tasks: list[asyncio.Task[Any]] | None = None) -> None:
        """Stop: an active box tells the hub it is draining (no new answers come), lets running
        answers finish, then closes the line saying why, so the hub moves traffic at once
        instead of waiting for a ping timeout."""
        pending = list(tasks or [])
        try:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._drain_for_stop(), SHUTDOWN_BUDGET_S)
            with contextlib.suppress(Exception):
                await self.client.close(SHUTDOWN_REASON)
            order = self._order_task
            if order is not None and not order.done():
                pending.append(order)
            for task in pending:
                task.cancel()
            for task in pending:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        finally:
            with contextlib.suppress(Exception):
                await self.on_line_down()


def _model_action(args: Shape) -> bool:
    """An order a GPU fault refuses: loads, engine restarts and cleans that keep folders. The
    staff full reset still runs (it only deletes); drains and rechecks are always answered."""
    if isinstance(args, LoadModelArgs | RestartEngineArgs):
        return True
    return isinstance(args, CleanArgs) and not args.reset
