"""Engine-container supervisor. STDLIB ONLY; runs as a script: `python3 supervisor.py`.

Deployed next to controlfile.py and engine_cmd.py in the engine image. Waits for `start.json` in
the control dir (shared encrypted data volume), validates it, writes the checked settings to
`engine.json`, runs the command that engine_cmd builds from that file (never one from start.json)
and keeps `state.json` current. Ready = /health is 200 and /v1/models lists the served model name.
The image says which engine it holds (TRISHOOL_ENGINE: vllm, the default, or sglang); a start
for the other engine is refused, so the log guard always matches the engine that runs.

Privacy: the VM console is host-readable, so this process prints ONLY state lines
(`engine_state=...`, `engine_exit code=N`). vLLM runs at INFO with request logging forced off
(engine_cmd), an allow-listed environment (`engine_env`) and no core dumps.
The engine log (settled: all of it, start-up and serving, never a tail): every
line vLLM prints goes through engine_log's guard (lines that can carry request text withheld,
line and rate caps with markers, never blocking the engine) into a ~1 MiB spool in the control
dir, with our state lines, phases and exit codes; the agent sends it to the platform.
The start-up phase each line maps to (`phase=loading_weights 9/20`, an allow-list in
start_phase) also goes to a size-capped rotating file `<data>/engine/logs/engine.log` on the
encrypted disk; `TRISHOOL_ENGINE_LOG=memory` (a confidential release) keeps those in a
size-capped memory buffer and opens no file there.
An engine that says a child of it died but lives on (crash_reason.child_died; SGLang hung 12
minutes that way in the TEE test of 24 Dec) is ended at once before ready, and after ready once
/health also fails (CHILD_DIED_CONFIRM_S): the usual crash path and automatic restart follow.
Start-up lines (never one after ready) also go through crash_reason, so a start-up crash leaves
a safe reason (codes and numbers only) in `state.json`, and through start_phase, so a start in
progress shows its phase, counter and the engine's CPU time there (`progress`, every
TRISHOOL_ENGINE_PROGRESS_S, 5 s). Output is split on carriage returns too: progress bars redraw.

Env: TRISHOOL_DATA_DIR (/data), TRISHOOL_CONTROL_DIR (<data>/engine/control),
TRISHOOL_ENGINE_LOG_DIR (<data>/engine/logs), TRISHOOL_ENGINE_LOG (unset: the file above;
`memory`: the buffer), TRISHOOL_ENGINE_HEALTH_URL
(http://127.0.0.1:8000/health), TRISHOOL_ENGINE_LOG_MAX_BYTES (50 MB), TRISHOOL_SUPERVISOR_POLL_S
(1.0), TRISHOOL_ENGINE_KILL_AFTER_S (30), TRISHOOL_ENGINE_FILE (/run/trishool/engine.json),
TRISHOOL_MEMORY_PEAK_FILE (/sys/fs/cgroup/memory.peak: the container's host-RAM peak, if any),
TRISHOOL_ENGINE_EAGER (unset; `1`, set by the CPU compose: run vLLM with --enforce-eager),
TRISHOOL_ENGINE_LOOPBACK (unset; `1`, set by the one-container box: vLLM listens on 127.0.0.1),
TRISHOOL_ENGINE (vllm; `sglang`, set by the SGLang engine image),
TRISHOOL_WEIGHTS_DIR (/weights; read-only mount of <data>/models), TRISHOOL_AGENT_UID /
TRISHOOL_AGENT_GID (10001; owner of the control dir, so the non-root agent can write `start.json`).

GPU XIDs: this process runs as root and the release grants the engine container CAP_SYSLOG and
/dev/kmsg read-only (dstack's guest kernel restricts the kernel log to CAP_SYSLOG; the agent is
non-root and cannot read it). A background thread follows /dev/kmsg and writes only the XID codes
and GPU ids to `xid.json` for the agent. Nothing from the kernel log is printed or logged.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import logging
import logging.handlers
import math
import os
import re
import resource
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import controlfile as cf  # type: ignore[import-not-found,unused-ignore]
import crash_reason  # type: ignore[import-not-found,unused-ignore]
import engine_cmd  # type: ignore[import-not-found,unused-ignore]
import engine_log  # type: ignore[import-not-found,unused-ignore]
import start_phase  # type: ignore[import-not-found,unused-ignore]

LOG_BACKUPS = 1  # engine.log + engine.log.1 -> 2 x cap
# The engine's environment is an allow-list (vLLM 0.34.0 image, read in its config, plus ours):
# what it needs to find CUDA, its GPUs and its cache. Anything else, among it every switch that
# logs, traces, profiles, dumps or sends data (VLLM_*, OTEL_*, NCCL_DEBUG_FILE, CUDA core dumps),
# is left out because it is not named. The privacy switches below are fixed, whatever was given.
ENGINE_ENV_KEPT = frozenset(
    {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "LANGUAGE",  # locale, like LANG (the SGLang 1.0.1 base)
        "TZ",
        "CUDA_HOME",
        "CUDA_VERSION",
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
        "NVIDIA_REQUIRE_CUDA",
        "NVARCH",
        "NV_CUDA_CUDART_VERSION",
        "TORCH_CUDA_ARCH_LIST",
        "VLLM_ENABLE_CUDA_COMPATIBILITY",
        "VLLM_CUDA_COMPATIBILITY_PATH",  # where that switch finds the CUDA compat libs (vLLM 0.35)
        "VIRTUAL_ENV",  # the vLLM CPU base's venv (a path; PATH already names it)
        "VLLM_CPU_KVCACHE_SPACE",  # the CPU box's KV cache size in GiB (CPU compose only)
        # vLLM's limit on one engine step (default 300 s). On a CPU box the first request
        # carries ~150-170 s of one-time warm-up, and with TOPLOC on it passed 300 s: the engine
        # was killed and restarted for ever (Phala Sierra Forest, 13 Dec). CPU compose only.
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS",
    }
)
# Names that decide which code the engine loads, kept only with an exact value read from a
# pinned base image; any other value is dropped at run time and fails the image build.
# LD_PRELOAD: the vLLM v0.35.0 x86 CPU base preloads its allocator and OpenMP runtime.
# LD_LIBRARY_PATH: the vLLM v0.34.0 and v0.35.0 GPU bases (their CUDA layers), read 12 Dec; the
# CPU base sets none.
ENGINE_ENV_PINNED = {
    "LD_PRELOAD": frozenset(
        {"/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4:/opt/venv/lib/libiomp5.so"}
    ),
    "LD_LIBRARY_PATH": frozenset(
        {
            "/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/cuda/lib64:"
            "/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64",
            # The SGLang 1.0.1 GPU base (lmsysorg/sglang@sha256:a5e89fd8…, read 24 Dec).
            "/opt/amazon/efa/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:"
            "/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
        }
    ),
    # The SGLang 1.0.1 GPU base, read 24 Dec: Triton's assembler, the CUDA stubs its kernel
    # builds link against, and torch.distributed's NCCL switch as the base ships it.
    "TRITON_PTXAS_PATH": frozenset({"/usr/local/cuda/bin/ptxas"}),
    "LIBRARY_PATH": frozenset({"/usr/local/cuda/lib64/stubs"}),
    "TORCH_DIST_USE_NCCL2": frozenset({"0"}),
}
ENGINE_ENV_FIXED = {
    # INFO: no request text (request logging is off). All of it is streamed, guarded
    # (engine_log; settled): never discarded, never a tail.
    "VLLM_LOGGING_LEVEL": "INFO",
    "VLLM_NO_USAGE_STATS": "1",
    "DO_NOT_TRACK": "1",
    "HF_HUB_OFFLINE": "1",
    "PYTHONUNBUFFERED": "1",
    # Media URLs are refused anyway (engine_cmd.MEDIA_FLAGS); no redirect may lead elsewhere.
    "VLLM_MEDIA_URL_ALLOW_REDIRECTS": "0",
}
# SGLang (1.0.1, read in its environ.py): its switches are SGLANG_*, left out unless named here.
# Its crash diagnostics are on by default and are switched off: a py-spy dump of every scheduler
# and a GPU core dump trigger when a scheduler crashes (GPU memory holds prompts). Our logging
# config puts `[file.py:line]` on every line (the log guard matches on it); the folder on
# PYTHONPATH holds only sitecustomize.py (SGLang 1.0.0 crashed with a logging config without it).
SGLANG_LOGGING_CONFIG = "/opt/trishool/sglang/logging.json"
SGLANG_SITE_DIR = "/opt/trishool/sglang/site"
SGLANG_ENV_FIXED = {
    "SGLANG_LOGGING_CONFIG_PATH": SGLANG_LOGGING_CONFIG,
    "PYTHONPATH": SGLANG_SITE_DIR,
    "SGLANG_PYSPY_DUMP_BEFORE_CRASH": "0",
    "SGLANG_CUDA_COREDUMP_BEFORE_CRASH": "0",
    "SGLANG_CUDA_COREDUMP": "0",
}
# Where compiled code goes, under <data>/engine/cache, whatever the image or compose says: the
# engine's /tmp is a noexec tmpfs, so code compiled there cannot be loaded (the CPU engine crashed
# that way). vLLM's own cache, then torch.compile (Inductor), Triton kernels, torch C++/CUDA
# extensions, the CUDA driver's JIT cache and FlashInfer's JIT kernels (which otherwise go under
# the home folder). Kernels only: no request data is written there.
ENGINE_COMPILE_CACHES = {
    "VLLM_CACHE_ROOT": "",
    "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
    "TRITON_CACHE_DIR": "triton",
    "TORCH_EXTENSIONS_DIR": "torch_extensions",
    "CUDA_CACHE_PATH": "cuda",
    "FLASHINFER_WORKSPACE_BASE": "flashinfer",
}
DEFAULT_CACHE_ROOT = "/data/engine/cache"
# Outside the data volume: a hardened container needs its folder as a tmpfs (read-only root).
ENGINE_FILE = "/run/trishool/engine.json"
# Engine output with no line break is cut into pieces of at most this size (memory stays bounded).
MAX_PENDING = 1024 * 1024
SIGNALS = {
    signal.SIGKILL: "SIGKILL",
    signal.SIGTERM: "SIGTERM",
    signal.SIGSEGV: "SIGSEGV",
    signal.SIGABRT: "SIGABRT",
    signal.SIGBUS: "SIGBUS",
    signal.SIGINT: "SIGINT",
}
KMSG_PATH = "/dev/kmsg"
# A child of the engine died (crash_reason.child_died) but the engine lives on. Before ready
# nothing a customer sent has reached it, so the line is taken at its word and the engine is
# ended at once. After ready a customer might make it print such a line, so it counts only when
# /health has also failed for CHILD_DIED_CONFIRM_S; a line /health never backs within
# CHILD_DIED_WINDOW_S is dropped. Either way the agent's own check (/health failing 3 times, 30 s)
# stays the backstop.
CHILD_DIED_CONFIRM_S = 3.0
CHILD_DIED_WINDOW_S = 30.0
# Dev only (the release render and lint refuse it in a release): TRISHOOL_ENGINE_DRILL=
# kill9_after_s=N SIGKILLs the engine's process group, child_after_s=N one SGLang child process,
# N seconds after the engine is ready, once per supervisor run. It proves the automatic restart
# and the dead-child path live on a box nobody can get a shell on.
ENGINE_DRILL_ENV = "TRISHOOL_ENGINE_DRILL"
_DRILL = re.compile(r"(kill9|child)_after_s=([0-9]+(?:\.[0-9]+)?)")
# The child the drill kills, by the name SGLang gives it (setproctitle), first match wins.
DRILL_CHILDREN = ("sglang::detokenizer", "sglang::scheduler")
# Never printed: the root logger has no handler here and Python's last-resort one starts at WARNING.
log = logging.getLogger("trishool_supervisor.xid")


class MemoryLogHandler(logging.Handler):
    """Size-capped log that stays in memory. It never opens a file."""

    def __init__(self, max_bytes: int) -> None:
        super().__init__()
        self.max_bytes = max_bytes
        self.buffer = bytearray()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = (self.format(record) + "\n").encode("utf-8", "replace")
        except (TypeError, ValueError, KeyError):  # a bad format string or arguments
            self.handleError(record)
            return
        self.buffer.extend(line)
        extra = len(self.buffer) - self.max_bytes
        if extra > 0:
            del self.buffer[:extra]


def say(line: str) -> None:
    print(line, flush=True)


def _open_kmsg() -> Any:
    return open(KMSG_PATH, encoding="utf-8", errors="replace")


# Names the vLLM 0.34.0 image (read in its config) or a build step sets that the engine does not
# get, reviewed: package-manager settings, build labels, usage-stats source, shell bookkeeping.
ENGINE_ENV_DROPPED_KNOWN = frozenset(
    {
        "DEBIAN_FRONTEND",
        "CRIU_CUDA_PLUGIN_DIR",
        "UV_HTTP_TIMEOUT",
        "UV_INDEX_STRATEGY",
        "UV_LINK_MODE",
        "UV_PYTHON_INSTALL_DIR",
        "UV_CACHE_DIR",
        "UV_COMPILE_BYTECODE",
        "UV_OVERRIDE",
        "VLLM_USAGE_SOURCE",
        "VLLM_BUILD_COMMIT",
        "VLLM_BUILD_PIPELINE",
        "VLLM_BUILD_URL",
        "VLLM_IMAGE_TAG",
        "SGLANG_BUILD_COMMIT",
        "SGLANG_BUILD_URL",
        "SGLANG_IMAGE_TAG",
        "SGLANG_RUST_BUILD_MODE",  # how the image was built
        "UV_PYTHON_PREFERENCE",
        # The SGLang 1.0.1 base's version labels and a build-time source folder (24 Dec):
        # nothing reads them at run time.
        "FLASHINFER_VERSION",
        "NCCL_VERSION",
        "NVIDIA_PRODUCT_NAME",
        "GDRCOPY_HOME",
        "NV_CUDA_CUDART_DEV_VERSION",
        "NV_CUDA_LIB_VERSION",
        "NV_CUDA_NSIGHT_COMPUTE_DEV_PACKAGE",
        "NV_CUDA_NSIGHT_COMPUTE_VERSION",
        "NV_CUDNN_PACKAGE",
        "NV_CUDNN_PACKAGE_DEV",
        "NV_CUDNN_PACKAGE_DEV_HEADERS",
        "NV_CUDNN_PACKAGE_NAME",
        "NV_CUDNN_VERSION",
        "NV_LIBCUBLAS_DEV_PACKAGE",
        "NV_LIBCUBLAS_DEV_PACKAGE_NAME",
        "NV_LIBCUBLAS_DEV_VERSION",
        "NV_LIBCUBLAS_PACKAGE",
        "NV_LIBCUBLAS_PACKAGE_NAME",
        "NV_LIBCUBLAS_VERSION",
        "NV_LIBCUSPARSE_DEV_VERSION",
        "NV_LIBCUSPARSE_VERSION",
        "NV_LIBNCCL_DEV_PACKAGE",
        "NV_LIBNCCL_DEV_PACKAGE_NAME",
        "NV_LIBNCCL_DEV_PACKAGE_VERSION",
        "NV_LIBNCCL_PACKAGE",
        "NV_LIBNCCL_PACKAGE_NAME",
        "NV_LIBNCCL_PACKAGE_VERSION",
        "NV_LIBNPP_DEV_PACKAGE",
        "NV_LIBNPP_DEV_VERSION",
        "NV_LIBNPP_PACKAGE",
        "NV_LIBNPP_VERSION",
        "NV_NVML_DEV_VERSION",
        "NV_NVTX_VERSION",
        "TRISHOOL_ENGINE",  # read by this supervisor, never the engine's
        ENGINE_DRILL_ENV,  # read by this supervisor, never the engine's
        # The vLLM CPU base's compiler and build-cache settings (12 Dec): build-time only.
        "CC",
        "CXX",
        "CCACHE_DIR",
        "CMAKE_CXX_COMPILER_LAUNCHER",
        "COMPILER_PATH",
        "MAX_JOBS",
        "SCCACHE_BUCKET",
        "SCCACHE_REGION",
        "SCCACHE_S3_NO_CREDENTIALS",
        "SCCACHE_IDLE_TIMEOUT",
        "TARGETARCH",
        "HOSTNAME",
        # BuildKit adds these to every build step (its own tracing): never the engine's.
        "TRACEPARENT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
        "OTEL_TRACES_EXPORTER",
        "PWD",
        "OLDPWD",
        "SHLVL",
        "_",
    }
)


def unreviewed_env(image_env: dict[str, str]) -> list[str]:
    """Names in the image's environment nobody reviewed: neither kept, fixed nor known to be
    dropped. The image build fails on any (a new base image must be looked at first)."""
    reviewed = ENGINE_ENV_KEPT | set(ENGINE_ENV_FIXED) | ENGINE_ENV_DROPPED_KNOWN
    reviewed |= set(SGLANG_ENV_FIXED)
    reviewed |= set(ENGINE_COMPILE_CACHES)
    reviewed |= set(_pinned_values(image_env))
    return sorted(name for name in image_env if name not in reviewed)


def _pinned_values(environ: dict[str, str]) -> dict[str, str]:
    """The pinned names whose value is exactly one their base image sets."""
    return {
        name: environ[name]
        for name, allowed in ENGINE_ENV_PINNED.items()
        if environ.get(name) in allowed
    }


def engine_env(
    environ: dict[str, str], *, cache_root: str = DEFAULT_CACHE_ROOT, engine: str = "vllm"
) -> dict[str, str]:
    """The engine's environment: the allow-listed names it was given, then the fixed ones, with
    every compiled-code cache under `cache_root`."""
    kept = {name: value for name, value in environ.items() if name in ENGINE_ENV_KEPT}
    caches = {
        name: str(Path(cache_root) / sub) if sub else cache_root
        for name, sub in ENGINE_COMPILE_CACHES.items()
    }
    fixed = {**ENGINE_ENV_FIXED, **(SGLANG_ENV_FIXED if engine == engine_cmd.SGLANG else {})}
    return {**kept, **_pinned_values(environ), **caches, **fixed}


def image_engine(environ: dict[str, str]) -> str:
    """The engine this image holds: TRISHOOL_ENGINE, set by the image (measured), never a release.
    Anything but `sglang` is vLLM."""
    return engine_cmd.SGLANG if environ.get("TRISHOOL_ENGINE", "").strip() == "sglang" else "vllm"


def installed_engine_version(engine: str) -> str | None:
    """The engine's version from its package metadata (never imported), build label dropped."""
    if engine == engine_cmd.VLLM:
        return engine_log.installed_vllm_version()
    try:
        version = importlib.metadata.version(engine)
    except importlib.metadata.PackageNotFoundError:
        return None
    return version.split("+", 1)[0]


def log_ruleset(engine: str, version: str | None) -> Any:
    """The audited log ruleset for this engine and version, or None (every line withheld).
    `ruleset_for_engine` comes with the SGLang log audit; until then SGLang has none."""
    pick = getattr(engine_log, "ruleset_for_engine", None)
    if pick is not None:
        return pick(engine, version)
    return engine_log.ruleset_for(version) if engine == engine_cmd.VLLM else None


def no_core_dumps() -> None:
    """A crashed engine's memory holds prompts: no core file, ever. Soft and hard limit 0, so
    nothing this process starts can raise it (the compose sets the same, the lint requires it)."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def exit_line(code: int | None) -> str:
    """`engine_exit code=N`, with the signal's name when a signal ended the engine."""
    if code is not None and code < 0:
        return f"engine_exit code={code} signal={SIGNALS.get(-code, -code)}"
    return f"engine_exit code={code}"


def phase_line(report: dict[str, Any]) -> str:
    """What engine.log keeps of a start: a list word and its counter, never engine text."""
    counter = f" {report['done']}/{report['total']}" if "done" in report else ""
    return f"phase={report['phase']}{counter}"


class XidFollower:
    """Follows the kernel log and keeps `xid.json` current: per GPU, the XID count, the latest code
    and the first hardware fault. The log is read from boot, so earlier XIDs count too."""

    def __init__(self, control_dir: Path, open_kmsg: Any = _open_kmsg) -> None:
        self.control_dir = control_dir
        self._open_kmsg = open_kmsg
        self.gpus: dict[str, dict[str, int]] = {}
        self._seq = 0

    def run(self) -> None:
        try:
            handle = self._open_kmsg()
        except OSError:
            log.debug("kmsg_unavailable", exc_info=True)
            cf.write_xid(self.control_dir, "none", {})
            return
        cf.write_xid(self.control_dir, "kmsg", {})
        with handle:
            while True:
                try:
                    line = handle.readline()
                except OSError:  # EPIPE: records overwritten while reading; carry on
                    continue
                if not line:
                    return  # the end of a log that is not a live kmsg
                found = cf.parse_xid(line)
                if found is None:
                    continue
                gpu, code = found
                self._seq += 1
                entry = self.gpus.setdefault(gpu, {"count": 0, "last": 0, "seq": 0})
                entry["count"] += 1
                entry["last"], entry["seq"] = code, self._seq
                if code in cf.HARDWARE_FAULT_XIDS and "fault" not in entry:
                    entry["fault"], entry["fault_seq"] = code, self._seq  # the first one stays
                cf.write_xid(self.control_dir, "kmsg", self.gpus)

    def guarded(self) -> None:
        """The thread body: a failure only stops the XID report, never the supervisor."""
        try:
            self.run()
        except Exception:
            log.debug("xid_follow_failed", exc_info=True)
            with contextlib.suppress(OSError):
                cf.write_xid(self.control_dir, "none", {})


class Supervisor:
    def __init__(
        self,
        data_dir: Path,
        control_dir: Path,
        log_dir: Path,
        engine_file: Path = Path(ENGINE_FILE),
        weights_dir: Path = Path("/weights"),
        health_url: str = "http://127.0.0.1:8000/health",
        poll_s: float = 1.0,
        kill_after_s: float = 30.0,
        log_max_bytes: int = 50 * 1024 * 1024,
        log_memory: bool = False,
        memory_peak_file: Path = Path("/sys/fs/cgroup/memory.peak"),
        progress_s: float = 5.0,
        eager: bool = False,
        loopback: bool = False,
        engine: str = "vllm",
        drill: tuple[str, float] | None = None,
        proc_root: Path = Path("/proc"),
    ) -> None:
        self.engine = engine
        self.drill, self.proc_root = drill, proc_root
        self._drill_fired = False  # once per supervisor run
        self.data_dir, self.control_dir, self.log_dir = data_dir, control_dir, log_dir
        self.engine_file, self.weights_dir = engine_file, weights_dir
        self.health_url, self.poll_s, self.kill_after_s = health_url, poll_s, kill_after_s
        self.log_memory, self.eager, self.loopback = log_memory, eager, loopback
        self.memory_peak_file = memory_peak_file
        self._watch = crash_reason.StartupWatch()
        self._phase = start_phase.StartPhase(engine)
        self.progress_s = progress_s
        # The crash the engine was last restarted from by this process, for this generation.
        self._last_crash: dict[str, Any] | None = None
        self._last_crash_gen: int | None = None
        # This generation's automatic restarts that came back ready, for "engine restarted after
        # a crash" (operator 10 Dec): the count and the crash the last one came back from.
        self._restarts: dict[str, Any] | None = None
        self._restarts_gen: int | None = None
        # One id per supervisor process: a restarted engine container counts from 1 again, and
        # the agent must tell its first restart from one it already said.
        self._run = secrets.token_hex(4)
        self.models_url = health_url.removesuffix("/health") + "/v1/models"
        self._served_name = ""
        self._stop = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._toploc: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        # When this run's engine last said a child of it died (set by the reader thread), and
        # since when /health has failed after it.
        self._child_died_at: float | None = None
        self._unhealthy_since: float | None = None
        self._logger = self._make_logger(log_max_bytes)
        # The guard's rules are those audited for this engine's own version; with
        # none, every line is withheld. The image build already refuses an unaudited vLLM.
        self.engine_version = installed_engine_version(engine)
        self.engine_log = engine_log.EngineLog(
            engine_log.SpoolWriter(control_dir, self._run),
            engine_log.LogGuard(log_ruleset(engine, self.engine_version)),
        )

    # ---- helpers ----------------------------------------------------------------------------

    def _make_logger(self, max_bytes: int) -> logging.Logger:
        lg = logging.Logger("trishool.engine.output")  # detached: never propagates to console
        handler: logging.Handler
        if self.log_memory:
            handler = MemoryLogHandler(max_bytes)
        else:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            handler = logging.handlers.RotatingFileHandler(
                self.log_dir / "engine.log", maxBytes=max_bytes, backupCount=LOG_BACKUPS
            )
        handler.setFormatter(logging.Formatter("%(message)s"))
        lg.addHandler(handler)
        lg.setLevel(logging.INFO)
        return lg

    def _say(self, line: str) -> None:
        say(line)
        self.engine_log.note(line)

    def _phase_changed(self, report: dict[str, Any]) -> None:
        self._logger.info(phase_line(report))
        self.engine_log.note(phase_line(report))

    def _state(self, gen: int, state: str, **kw: Any) -> None:
        if self._last_crash is not None and self._last_crash_gen == gen:
            kw.setdefault("last_crash", self._last_crash)
        if self._restarts is not None and self._restarts_gen == gen:
            kw.setdefault("restarts", self._restarts)
        cf.write_state(self.control_dir, gen, state, **kw)

    def _ready(self) -> bool:
        try:
            with urllib.request.urlopen(self.health_url, timeout=2) as r:  # noqa: S310
                if r.status != 200:
                    return False
            with urllib.request.urlopen(self.models_url, timeout=2) as r:  # noqa: S310
                listed = json.load(r)["data"]
            return any(entry["id"] == self._served_name for entry in listed)
        except (OSError, ValueError, KeyError, TypeError):  # down, not JSON, or not the API shape
            return False

    def _healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.health_url, timeout=2) as r:  # noqa: S310
                return bool(r.status == 200)
        except OSError:
            return False

    def _child_gone(self, ready: bool) -> bool:
        """The engine said a child of it died: end it now? (CHILD_DIED_CONFIRM_S)"""
        said_at = self._child_died_at
        if said_at is None:
            return False
        if not ready:
            return True
        now = time.monotonic()
        if self._healthy():
            self._unhealthy_since = None
            if now - said_at > CHILD_DIED_WINDOW_S:
                self._child_died_at = None  # /health never backed it: not a dead child
            return False
        if self._unhealthy_since is None:
            self._unhealthy_since = now
        return now - self._unhealthy_since >= CHILD_DIED_CONFIRM_S

    def _weights_path(self, model_dir: str) -> Path | None:
        try:
            relative = Path(model_dir).resolve().relative_to((self.data_dir / "models").resolve())
        except ValueError:
            return None
        return self.weights_dir / relative

    def _write_engine_file(self, start: dict[str, Any]) -> list[str] | None:
        """Write engine.json for this generation and return the command read back from it."""
        weights = self._weights_path(start["model_dir"])
        if weights is None or engine_cmd.engine_of(start.get("engine")) != self.engine:
            return None
        body: dict[str, Any] = {"model_dir": str(weights), "settings": start["settings"]}
        if self.engine != engine_cmd.VLLM:
            body["engine"] = self.engine
        if start.get("cache_events") is True:
            body["cache_events"] = True
        if self.eager:
            body["eager"] = True
        if self.loopback:
            body["loopback"] = True
        cf.write_json_atomic(self.engine_file, body, 0o644)
        _, settings = engine_cmd.load_engine_file(self.engine_file)
        self._served_name = engine_cmd.served_model_name(settings)
        if engine_cmd.toploc_enabled(settings):
            self._start_toploc()
        return engine_cmd.argv_from_file(self.engine_file)

    def _start_toploc(self) -> None:
        """The TOPLOC proof server (toploc_server.py next to this file), once, when a release
        turns TOPLOC on. It only reads hidden-state files vLLM writes in this container."""
        if self._toploc is not None and self._toploc.poll() is None:
            return
        script = Path(__file__).with_name("toploc_server.py")
        if not script.exists():
            self._say("toploc=unavailable")
            return
        self._toploc = subprocess.Popen(  # noqa: S603
            [sys.executable, str(script)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._say("toploc=started")

    def _spawn(self, argv: list[str]) -> subprocess.Popen[bytes]:
        env = engine_env(
            dict(os.environ),
            cache_root=str(self.data_dir / "engine" / "cache"),
            engine=self.engine,
        )
        proc = subprocess.Popen(  # noqa: S603
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        assert proc.stdout is not None  # noqa: S101
        stream = proc.stdout
        watch = self._watch = crash_reason.StartupWatch()
        phase = self._phase = start_phase.StartPhase(self.engine)
        self._child_died_at = self._unhealthy_since = None

        self._phase_changed(phase.report())

        def take(raw: bytes, ending: str = "\n") -> None:
            # Every line goes to the guarded engine log (it never blocks); the crash reason and
            # the phase read it in memory.
            line = raw.decode("utf-8", "replace")
            if line:
                self.engine_log.take(line, ending)
                if crash_reason.child_died(line):
                    self._child_died_at = time.monotonic()
                watch.feed(line)
                before = phase.report()
                phase.feed(line)
                if phase.report() != before:
                    self._phase_changed(phase.report())

        def pump() -> None:
            # Split on carriage returns too: a progress bar redraws its line without a newline.
            pending = b""
            while chunk := stream.read1(65536):  # type: ignore[attr-defined]
                lines, pending = engine_log.split_output(pending + chunk)
                for raw, ending in lines:
                    take(raw, ending)
                if len(pending) > MAX_PENDING:  # one endless line: read it in pieces
                    take(pending)
                    pending = b""
            take(pending)

        self._reader = threading.Thread(target=pump, daemon=True)
        self._reader.start()
        return proc

    def _progress(self) -> dict[str, Any]:
        report = self._phase.report()
        if self._proc is not None:
            with contextlib.suppress(OSError):
                report["cpu_ticks"] = start_phase.engine_cpu_ticks(self._proc.pid)
        return report

    def _terminate(self, now: bool = False) -> int | None:
        """End the engine: SIGTERM, SIGKILL after kill_after_s; `now`: SIGKILL at once (an
        engine whose child died has nothing left to finish)."""
        proc = self._proc
        if proc is None:
            return None
        if proc.poll() is None and now:
            self._signal(proc, signal.SIGKILL)
            proc.wait()
        if proc.poll() is None:
            self._signal(proc, signal.SIGTERM)
            try:
                proc.wait(self.kill_after_s)
            except subprocess.TimeoutExpired:
                self._signal(proc, signal.SIGKILL)
                proc.wait()
        if self._reader is not None:
            self._reader.join(2)
        self._proc = None
        return proc.returncode

    @staticmethod
    def _signal(proc: subprocess.Popen[bytes], sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            with contextlib.suppress(ProcessLookupError):
                proc.send_signal(sig)

    def say_drill_armed(self) -> None:
        assert self.drill is not None  # noqa: S101
        kind, after_s = self.drill
        self._say(f"engine_drill armed={kind} after_s={after_s:g} (dev only)")

    def _drill_after_s(self) -> float:
        return math.inf if self.drill is None or self._drill_fired else self.drill[1]

    def _fire_drill(self, gen: int) -> None:
        """The dev-only engine drill, once per supervisor run."""
        assert self.drill is not None and self._proc is not None  # noqa: S101
        self._drill_fired = True
        kind = self.drill[0]
        if kind == "kill9":
            self._say(f"engine_drill fired=kill9 generation={gen} pid={self._proc.pid}")
            self._signal(self._proc, signal.SIGKILL)
            return
        pid = fire_child_drill(self.proc_root, self._proc.pid)
        if pid is None:
            self._say(f"engine_drill no_target=child generation={gen}")
        else:
            self._say(f"engine_drill fired=child generation={gen} pid={pid}")

    def _memory_peak_mib(self) -> int | None:
        try:
            return int(self.memory_peak_file.read_text().strip()) // (1024 * 1024)
        except (OSError, ValueError):
            return None

    def stop(self) -> None:
        self._stop = True

    # ---- main loop --------------------------------------------------------------------------

    def _grant_agent_control(self) -> None:
        # The agent runs as a different, non-root uid and must create/replace start.json here.
        if os.geteuid() != 0:
            return
        uid = int(os.environ.get("TRISHOOL_AGENT_UID", "10001"))
        gid = int(os.environ.get("TRISHOOL_AGENT_GID", "10001"))
        try:
            os.chown(self.control_dir, uid, gid)
            os.chmod(self.control_dir, 0o750)  # noqa: S103
            if (self.control_dir / cf.START_FILE).exists():
                os.chown(self.control_dir / cf.START_FILE, uid, gid)
        except OSError:
            self._say("engine_state=control_dir_not_writable")

    def run(self) -> int:
        self.control_dir.mkdir(parents=True, exist_ok=True)
        self._grant_agent_control()
        # A start.json left from a previous boot is stale: wait for the agent to (re)write it.
        stale = cf.read_start(self.control_dir)
        handled = int(stale["generation"]) if stale else -1
        cf.write_state(self.control_dir, max(handled, 0), cf.IDLE)
        self.engine_log.start()
        if log_ruleset(self.engine, self.engine_version) is None:
            name = "SGLang" if self.engine == engine_cmd.SGLANG else "vLLM"
            unaudited = f"{name} {self.engine_version} has no audited log ruleset"
            self.engine_log.note(
                f"{unaudited if self.engine_version else name + ' version unknown'}: "
                "every engine line is withheld"
            )
        self._say("engine_state=idle")
        threading.Thread(
            target=XidFollower(self.control_dir).guarded, name="xid", daemon=True
        ).start()
        while not self._stop:
            start = cf.read_start(self.control_dir)
            if start is None or start.get("generation") == handled:
                time.sleep(self.poll_s)
                continue
            handled = start["generation"] if isinstance(start.get("generation"), int) else handled
            self._serve_generation(start)
        self._terminate()
        self.engine_log.drain()
        return 0

    def _serve_generation(self, start: dict[str, Any]) -> None:
        gen = int(start["generation"])
        if start.get("stop") is True:
            self._state(gen, cf.IDLE)
            self._say(f"engine_state=idle generation={gen}")
            return
        err = cf.validate_start(start, self.data_dir)
        if err is not None:
            self._state(gen, cf.EXITED, error=err)
            self._say(f"engine_state=exited generation={gen} error={err}")
            return
        try:
            argv = self._write_engine_file(start)
        except (OSError, engine_cmd.SettingsError):
            argv = None
        if argv is None:
            self._state(gen, cf.EXITED, error="engine_file_failed")
            self._say(f"engine_state=exited generation={gen} error=engine_file_failed")
            return
        retried = False
        while not self._stop:
            self._state(gen, cf.STARTING)
            self._say(f"engine_state=starting generation={gen}")
            try:
                self._proc = self._spawn(argv)
            except OSError:
                self._state(gen, cf.EXITED, error="spawn_failed")
                self._say(f"engine_state=exited generation={gen} error=spawn_failed")
                return
            ready = False
            ready_at = 0.0
            child_died = False
            progress_at = 0.0
            while not self._stop:
                cur = cf.read_start(self.control_dir)
                if cur is not None and cur.get("generation") != gen:
                    # restart requested (or new start); the main loop picks up the new file
                    self._terminate()
                    self._state(gen, cf.IDLE)
                    self._say("engine_state=stopped")
                    return
                code = self._proc.poll()
                if code is not None:
                    break
                if self._child_gone(ready):
                    child_died = True
                    self._say(f"engine_child_died generation={gen}")
                    break
                if ready and time.monotonic() - ready_at >= self._drill_after_s():
                    self._fire_drill(gen)
                if not ready and time.monotonic() - progress_at >= self.progress_s:
                    progress_at = time.monotonic()
                    self._state(gen, cf.STARTING, progress=self._progress())
                if not ready and self._ready():
                    ready, ready_at = True, time.monotonic()
                    self._watch.ready()  # from here on no engine line is read for a reason
                    before = self._phase.report()
                    self._phase.ready()
                    if self._phase.report() != before:  # SGLang already said api_up
                        self._phase_changed(self._phase.report())
                    retried = False  # recovered: a later crash gets a fresh automatic restart
                    if self._last_crash is not None and self._last_crash_gen == gen:
                        count = self._restarts["count"] if self._restarts_gen == gen else 0
                        self._restarts = {
                            "run": self._run,
                            "count": count + 1,
                            "crash": self._last_crash,
                        }
                        self._restarts_gen = gen
                    self._last_crash = None  # it belonged to that restart, never to a later one
                    self._state(gen, cf.READY, pid=self._proc.pid)
                    self._say(f"engine_state=ready generation={gen}")
                time.sleep(self.poll_s)
            else:
                return
            code = self._terminate(now=child_died)
            self._say(exit_line(code))
            # Codes and numbers only, also for a crash while serving (crash markers only are read
            # after ready); the phase reached says which.
            crash = self._watch.result(
                code, self._memory_peak_mib(), self._phase.report(), ended_by_us=child_died
            )
            if retried:
                self._state(gen, cf.EXITED, exit_code=code, crash=crash)
                self._say(f"engine_state=exited generation={gen}")
                return
            self._last_crash, self._last_crash_gen = crash, gen  # shown while the restart runs
            retried = True  # one automatic restart


def drill_from_env(environ: dict[str, str]) -> tuple[str, float] | None:
    """The dev-only engine drill: (kind, seconds after ready), or None (absent or malformed)."""
    match = _DRILL.fullmatch(environ.get(ENGINE_DRILL_ENV, "").strip())
    return (match[1], float(match[2])) if match else None


def _processes(proc_root: Path) -> dict[int, tuple[int, str]]:
    """pid -> (parent pid, first word of its command line), read from /proc."""
    table: dict[int, tuple[int, str]] = {}
    with contextlib.suppress(OSError):
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text()
                name = (entry / "cmdline").read_bytes().split(b"\0", 1)[0]
            except OSError:
                continue  # gone meanwhile
            parent = int(stat.rsplit(")", 1)[1].split()[1])
            table[int(entry.name)] = (parent, name.decode("utf-8", "replace").strip())
    return table


def drill_child(proc_root: Path, engine_pid: int) -> int | None:
    """The SGLang child the child drill kills: a descendant of the engine named in
    DRILL_CHILDREN (the detokenizer first), or None."""
    table = _processes(proc_root)

    def below_engine(pid: int) -> bool:
        seen: set[int] = set()
        while pid not in seen and pid in table:
            seen.add(pid)
            pid = table[pid][0]
            if pid == engine_pid:
                return True
        return False

    for wanted in DRILL_CHILDREN:
        for pid in sorted(table):
            name = table[pid][1]
            exact = name == wanted
            scheduler = wanted.endswith("scheduler") and name.startswith(wanted)
            if (exact or scheduler) and below_engine(pid):
                return pid
    return None


def fire_child_drill(proc_root: Path, engine_pid: int) -> int | None:
    """SIGKILL the drill's SGLang child; its pid, or None when there is none."""
    pid = drill_child(proc_root, engine_pid)
    if pid is not None:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    return pid


def eager_from_env(environ: dict[str, str]) -> bool:
    """TRISHOOL_ENGINE_EAGER=1 is set by the CPU compose (measured), never by a release."""
    return environ.get("TRISHOOL_ENGINE_EAGER", "").strip() == "1"


def loopback_from_env(environ: dict[str, str]) -> bool:
    """TRISHOOL_ENGINE_LOOPBACK=1 is set by the one-container box image, never by a release."""
    return environ.get("TRISHOOL_ENGINE_LOOPBACK", "").strip() == "1"


def main() -> int:
    no_core_dumps()
    data = Path(os.environ.get("TRISHOOL_DATA_DIR", "/data"))
    sup = Supervisor(
        data,
        Path(os.environ.get("TRISHOOL_CONTROL_DIR", str(data / "engine" / "control"))),
        Path(os.environ.get("TRISHOOL_ENGINE_LOG_DIR", str(data / "engine" / "logs"))),
        engine_file=Path(os.environ.get("TRISHOOL_ENGINE_FILE", ENGINE_FILE)),
        weights_dir=Path(os.environ.get("TRISHOOL_WEIGHTS_DIR", "/weights")),
        health_url=os.environ.get("TRISHOOL_ENGINE_HEALTH_URL", "http://127.0.0.1:8000/health"),
        poll_s=float(os.environ.get("TRISHOOL_SUPERVISOR_POLL_S", "1.0")),
        kill_after_s=float(os.environ.get("TRISHOOL_ENGINE_KILL_AFTER_S", "30")),
        log_max_bytes=int(os.environ.get("TRISHOOL_ENGINE_LOG_MAX_BYTES", str(50 * 1024 * 1024))),
        log_memory=os.environ.get("TRISHOOL_ENGINE_LOG", "").strip() == "memory",
        memory_peak_file=Path(
            os.environ.get("TRISHOOL_MEMORY_PEAK_FILE", "/sys/fs/cgroup/memory.peak")
        ),
        progress_s=float(os.environ.get("TRISHOOL_ENGINE_PROGRESS_S", "5.0")),
        eager=eager_from_env(dict(os.environ)),
        loopback=loopback_from_env(dict(os.environ)),
        engine=image_engine(dict(os.environ)),
        drill=drill_from_env(dict(os.environ)),
    )
    if sup.drill is not None:
        sup.say_drill_armed()
    signal.signal(signal.SIGTERM, lambda *_: sup.stop())
    signal.signal(signal.SIGINT, lambda *_: sup.stop())
    return sup.run()


if __name__ == "__main__":
    sys.exit(main())
