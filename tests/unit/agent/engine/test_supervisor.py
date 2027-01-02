from __future__ import annotations

import ast
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import ANY

import pytest

from trishool_miner.agent.engine import controlfile as cf
from trishool_miner.agent.engine import engine_cmd
from trishool_miner.agent.engine import supervisor as sup
from trishool_miner.agent.engine.engine_log import MARK, SPOOL_DIR, SpoolReader
from trishool_miner.agent.engine.supervisor import MemoryLogHandler, Supervisor

pytestmark = pytest.mark.skipif(
    shutil.which("python3") is None or sys.platform == "win32", reason="needs python3 + posix"
)

SUPERVISOR = Path(cf.__file__).with_name("supervisor.py")
FAKE_VLLM_SRC = Path(__file__).with_name("fake_vllm.py")


SETTINGS = {"served_model_name": "m", "max_model_len": 4096}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class Rig:
    data: Path
    control: Path
    model_dir: Path
    port: int
    proc: subprocess.Popen[str]
    gen: int = 0

    def request(self, mode: str = "ok") -> int:
        (self.model_dir / "mode").write_text(mode)
        self.gen += 1
        cf.write_start(self.control, self.gen, str(self.model_dir), "rel", SETTINGS)
        return self.gen

    def wait_state(self, gen: int, state: str, timeout: float = 20.0) -> dict[str, object]:
        end = time.time() + timeout
        while time.time() < end:
            st = cf.read_state(self.control)
            if st and st["generation"] == gen and st["state"] == state:
                return st
            time.sleep(0.05)
        raise AssertionError(f"state {state}/{gen} not reached; have {cf.read_state(self.control)}")

    def runs(self) -> list[str]:
        p = self.data / "models" / "runs.txt"
        return p.read_text().split() if p.exists() else []

    def stop(self) -> str:
        self.proc.send_signal(signal.SIGTERM)
        try:
            out, _ = self.proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            out, _ = self.proc.communicate()
        return out


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[Callable[..., Rig]]:
    made: list[Rig] = []

    def make(vllm_version: str | None = "0.35.0", **extra: str) -> Rig:
        data = tmp_path / "data"
        # The engine's vLLM as package metadata: the guard picks its ruleset by this version.
        site = tmp_path / "site"
        site.mkdir()
        if vllm_version is not None:
            info = site / f"vllm-{vllm_version}.dist-info"
            info.mkdir()
            (info / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: vllm\nVersion: {vllm_version}\n"
            )
        model_dir = data / "models" / "rel"
        model_dir.mkdir(parents=True)
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        fake = bin_dir / "vllm"
        fake.write_text(
            FAKE_VLLM_SRC.read_text().replace("#!/usr/bin/env python3", f"#!{sys.executable}", 1)
        )
        fake.chmod(0o755)
        port = free_port()
        knobs = {"FAKE_VLLM_PRINT_SECRET": "1", "FAKE_VLLM_PORT": str(port)}
        knobs.update({name: value for name, value in extra.items() if name.startswith("FAKE_")})
        (bin_dir / "fake_vllm.json").write_text(json.dumps(knobs))
        weights = tmp_path / "weights"
        weights.symlink_to(data / "models")
        env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "TRISHOOL_DATA_DIR": str(data),
            "TRISHOOL_ENGINE_FILE": str(tmp_path / "run" / "engine.json"),
            "TRISHOOL_WEIGHTS_DIR": str(weights),
            "TRISHOOL_ENGINE_HEALTH_URL": f"http://127.0.0.1:{port}/health",
            "TRISHOOL_SUPERVISOR_POLL_S": "0.05",
            "TRISHOOL_ENGINE_KILL_AFTER_S": "5",
            "PYTHONPATH": str(site),
        }
        env.update({name: value for name, value in extra.items() if not name.startswith("FAKE_")})
        proc = subprocess.Popen(  # noqa: S603
            [sys.executable, str(SUPERVISOR)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        r = Rig(data, data / "engine" / "control", model_dir, port, proc)
        made.append(r)
        end = time.time() + 10
        while cf.read_state(r.control) is None and time.time() < end:
            time.sleep(0.05)
        return r

    yield make
    for r in made:
        if r.proc.poll() is None:
            r.proc.kill()
            r.proc.communicate()


def test_memory_mode_creates_no_engine_log(rig: Callable[..., Rig], tmp_path: Path) -> None:
    private_tmp = tmp_path / "private-tmp"
    private_tmp.mkdir()
    r = rig(TRISHOOL_ENGINE_LOG="memory", TMPDIR=str(private_tmp))
    gen = r.request()
    r.wait_state(gen, "ready")
    out = r.stop()
    assert "SECRET-PROMPT" not in out
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert lines and all(ln.startswith("engine_") for ln in lines)
    assert "engine_state=ready" in out
    assert list(r.data.rglob("engine.log")) == []
    assert list(private_tmp.rglob("engine.log")) == []


def test_memory_handler_is_size_capped_and_opens_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[object] = []
    real_open = open

    def track(*args: object, **kwargs: object) -> object:
        if args:
            opened.append(args[0])
        return real_open(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("builtins.open", track)
    sup = Supervisor(
        tmp_path, tmp_path / "control", tmp_path / "logs", log_memory=True, log_max_bytes=48
    )
    sup._logger.info("x" * 200)
    handler = sup._logger.handlers[0]
    assert isinstance(handler, MemoryLogHandler)
    assert 0 < len(handler.buffer) <= 48
    assert not any("engine.log" in str(path) for path in opened)
    assert list(tmp_path.rglob("engine.log")) == []
    assert not (tmp_path / "logs").exists()


def test_ready_output_hygiene_and_log_file(rig: Callable[[], Rig]) -> None:
    r = rig()
    gen = r.request()
    r.wait_state(gen, "ready")
    out = r.stop()
    assert "SECRET-PROMPT" not in out
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert lines and all(ln.startswith("engine_") for ln in lines)
    assert "engine_state=ready" in out
    log = (r.data / "engine" / "logs" / "engine.log").read_text()
    assert "SECRET-PROMPT" not in log  # no raw engine line is ever written (allow-list only)
    assert log.splitlines() == ["phase=process_started", "phase=api_up"]


MARKER = "TRISHOOL-LEAK-MARKER-5d1c"


def files_holding(root: Path, text: str) -> list[str]:
    return [
        str(path)
        for path in root.rglob("*")
        if path.is_file() and text.encode() in path.read_bytes()
    ]


def files_outside_the_engine_log_holding(root: Path, text: str) -> list[str]:
    """The engine log streams what vLLM prints by design (the fake's bare
    SECRET-PROMPT lines stand for console text): keeping request text out of it is the guard's
    job, tested by the canaries. Every other file must hold no engine text at all."""
    return [path for path in files_holding(root, text) if f"/{SPOOL_DIR}/" not in path]


def engine_log_lines(r: Rig) -> list[str]:
    return [record["line"] for record in SpoolReader(r.control).read(limit=100_000)]


def test_a_prompt_the_engine_logs_reaches_no_file_and_no_console(
    rig: Callable[..., Rig], tmp_path: Path
) -> None:
    """Guard 3 (operator 10 Dec): even an engine that prints every request body (request
    logging on, at any level) leaves the marker nowhere: engine log, state, control files,
    console."""
    r = rig(FAKE_VLLM_LOG_REQUESTS="1")
    gen = r.request()
    r.wait_state(gen, "ready")
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": MARKER}]}).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{r.port}/v1/chat/completions", data=body, method="POST"
    )
    with urllib.request.urlopen(request, timeout=10) as answer:  # noqa: S310 (local fake)
        answer.read()
    time.sleep(0.5)  # the engine's print reaches the supervisor's pump

    out = r.stop()

    assert MARKER not in out
    assert files_holding(tmp_path, MARKER) == []
    # The lines went through the guard (streaming on), not nowhere (streaming off).
    assert f"{MARK} 2 lines withheld by the privacy guard" in engine_log_lines(r)


def chat(r: Rig, content: str) -> None:
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": content}]}).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{r.port}/v1/chat/completions", data=body, method="POST"
    )
    with urllib.request.urlopen(request, timeout=10) as answer:  # noqa: S310 (local fake)
        answer.read()


def wait_for_log_line(r: Rig, line: str, timeout: float = 10.0) -> list[str]:
    end = time.time() + timeout
    while time.time() < end:
        lines = engine_log_lines(r)
        if line in lines:
            return lines
        time.sleep(0.05)
    raise AssertionError(f"{line!r} never reached the engine log; have {engine_log_lines(r)}")


def test_the_whole_engine_log_streams_start_up_and_serving_always(rig: Callable[..., Rig]) -> None:
    """Canary (settled): every engine line reaches the engine log, start-up AND
    serving, long after the first request; with our states, phases and the exit code. Fails if
    streaming is turned off, or cut to a start-up tail or a before-the-first-request window."""
    r = rig()
    gen = r.request()
    r.wait_state(gen, "ready")
    for n in range(3):
        chat(r, f"hello {n}")
    wait_for_log_line(r, fake_vllm_line("SERVING_LINE"))

    r.stop()
    lines = engine_log_lines(r)

    assert fake_vllm_line("STARTUP_LINE") in lines
    assert lines.count(fake_vllm_line("SERVING_LINE")) == 3
    assert f"{MARK} engine_state=starting generation={gen}" in lines
    assert f"{MARK} phase=api_up" in lines
    assert f"{MARK} engine_state=ready generation={gen}" in lines
    assert lines.index(f"{MARK} engine_state=ready generation={gen}") < len(lines) - 3


@pytest.mark.parametrize(
    ("version", "said"),
    [("0.99.0", "vLLM 0.99.0 has no audited log ruleset"), (None, "vLLM version unknown")],
)
def test_an_engine_on_an_unaudited_vllm_logs_nothing_but_says_why(
    rig: Callable[..., Rig], version: str | None, said: str
) -> None:
    """Behind the image build's refusal: with no audited ruleset for the engine's
    vLLM, every engine line is withheld (counted), and the log says why."""
    r = rig(vllm_version=version)
    gen = r.request()
    r.wait_state(gen, "ready")
    chat(r, "hello")

    r.stop()
    lines = engine_log_lines(r)

    assert f"{MARK} {said}: every engine line is withheld" in lines
    assert fake_vllm_line("STARTUP_LINE") not in lines
    assert fake_vllm_line("SERVING_LINE") not in lines
    assert any(line.endswith("lines withheld by the privacy guard") for line in lines)
    assert f"{MARK} engine_state=ready generation={gen}" in lines


def test_a_killed_engine_s_exit_code_and_signal_reach_the_engine_log(
    rig: Callable[..., Rig],
) -> None:
    r = rig()
    gen = r.request("oom_sigkill")

    r.wait_state(gen, "exited")
    r.stop()

    assert f"{MARK} engine_exit code=-9 signal=SIGKILL" in engine_log_lines(r)


def fake_vllm_line(name: str) -> str:
    """A text constant of the fake engine, read from its source (it runs as a script)."""
    tree = ast.parse(FAKE_VLLM_SRC.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name:
            return ast.literal_eval(node.value)
    raise AssertionError(name)


def test_a_crash_after_lines_with_a_prompt_leaves_it_out_of_the_report(
    rig: Callable[..., Rig], tmp_path: Path
) -> None:
    """The crash reason reads raw start-up lines in memory only; what it writes is codes."""
    r = rig(FAKE_VLLM_LOG_REQUESTS="1")
    gen = r.request("oom")

    r.wait_state(gen, "exited")
    out = r.stop()

    assert "SECRET-PROMPT" not in out
    assert files_outside_the_engine_log_holding(tmp_path / "data", "SECRET-PROMPT") == []


# The GPU bases' library path: vLLM v0.34.0 and v0.35.0 (CUDA image layers) and the TEE engine
# built on them, read from their image configs on 12 Dec.
GPU_BASE_LD_LIBRARY_PATH = (
    "/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/cuda/lib64:"
    "/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64"
)

CACHE_ROOT = "/data/engine/cache"
COMPILE_CACHES = {
    "VLLM_CACHE_ROOT": CACHE_ROOT,
    "TORCHINDUCTOR_CACHE_DIR": CACHE_ROOT + "/torchinductor",
    "TRITON_CACHE_DIR": CACHE_ROOT + "/triton",
    "TORCH_EXTENSIONS_DIR": CACHE_ROOT + "/torch_extensions",
    "CUDA_CACHE_PATH": CACHE_ROOT + "/cuda",
    "FLASHINFER_WORKSPACE_BASE": CACHE_ROOT + "/flashinfer",
}


def test_the_engine_gets_only_allow_listed_environment_at_info() -> None:
    """An allow-list, not a deny-list (review of #78): anything that could log, trace, profile,
    dump or send data is left out because it is not named; privacy switches are fixed."""
    inherited = {
        "PATH": "/usr/bin",
        "LD_LIBRARY_PATH": GPU_BASE_LD_LIBRARY_PATH,
        "NVIDIA_VISIBLE_DEVICES": "all",
        "VLLM_CACHE_ROOT": "/data/engine/cache",
        "VLLM_LOGGING_LEVEL": "DEBUG",
        "VLLM_NO_USAGE_STATS": "0",
        "HF_HUB_OFFLINE": "0",
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_DEBUG_LOG_API_SERVER_RESPONSE": "1",
        "VLLM_TORCH_PROFILER_DIR": "/data/prof",
        "VLLM_TRACE_FUNCTION": "1",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://collector:4317",
        "CUDA_ENABLE_COREDUMP_ON_EXCEPTION": "1",
        "NCCL_DEBUG_FILE": "/data/nccl.%h.%p",
        "TRISHOOL_DATA_DIR": "/data",
        # The Rust front end: RUST_LOG would raise its log level, and only the image profile
        # may switch it on (engine_cmd.profile_env).
        "RUST_LOG": "debug",
        "VLLM_USE_RUST_FRONTEND": "1",
        "VLLM_RUST_FRONTEND_PATH": "/opt/other/vllm-rs",
    }

    env = sup.engine_env(inherited)

    assert env == {
        "PATH": "/usr/bin",
        "LD_LIBRARY_PATH": GPU_BASE_LD_LIBRARY_PATH,
        "NVIDIA_VISIBLE_DEVICES": "all",
        **COMPILE_CACHES,
        "VLLM_LOGGING_LEVEL": "INFO",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "HF_HUB_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
        "VLLM_MEDIA_URL_ALLOW_REDIRECTS": "0",
    }


def test_the_cpu_engine_keeps_its_kv_cache_size() -> None:
    """The CPU compose sizes the KV cache (VLLM_CPU_KVCACHE_SPACE, GiB); the engine must see it."""
    env = sup.engine_env({"VLLM_CPU_KVCACHE_SPACE": "2"})

    assert env["VLLM_CPU_KVCACHE_SPACE"] == "2"


def test_the_cpu_engine_keeps_its_step_limit() -> None:
    """The CPU compose raises vLLM's step limit (the first CPU request's warm-up with TOPLOC passed
    300 s, 13 Dec); the engine must see it."""
    env = sup.engine_env({"VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "900"})

    assert env["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] == "900"


def test_the_tee_engine_base_s_environment_is_all_reviewed() -> None:
    """The night13q base (vLLM 0.35.0rc1.dev499, read from its image config on 10 Dec) builds."""
    image_env = dict.fromkeys(
        [
            "PATH",
            "NVARCH",
            "NVIDIA_REQUIRE_CUDA",
            "NV_CUDA_CUDART_VERSION",
            "CUDA_VERSION",
            "LD_LIBRARY_PATH",
            "NVIDIA_VISIBLE_DEVICES",
            "NVIDIA_DRIVER_CAPABILITIES",
            "DEBIAN_FRONTEND",
            "CUDA_HOME",
            "CRIU_CUDA_PLUGIN_DIR",
            "UV_HTTP_TIMEOUT",
            "UV_INDEX_STRATEGY",
            "UV_LINK_MODE",
            "UV_PYTHON_INSTALL_DIR",
            "UV_CACHE_DIR",
            "UV_COMPILE_BYTECODE",
            "UV_OVERRIDE",
            "VLLM_ENABLE_CUDA_COMPATIBILITY",
            "VLLM_CUDA_COMPATIBILITY_PATH",
            "TORCH_CUDA_ARCH_LIST",
            "VLLM_USAGE_SOURCE",
            "VLLM_BUILD_COMMIT",
            "VLLM_BUILD_PIPELINE",
            "VLLM_BUILD_URL",
            "VLLM_IMAGE_TAG",
            "VLLM_LOGGING_LEVEL",
            "PYTHONUNBUFFERED",
            "HF_HUB_OFFLINE",
            "VLLM_NO_USAGE_STATS",
            "DO_NOT_TRACK",
            "VLLM_CACHE_ROOT",
            "HOME",
            "HOSTNAME",
        ],
        "x",
    )
    image_env["LD_LIBRARY_PATH"] = GPU_BASE_LD_LIBRARY_PATH

    assert sup.unreviewed_env(image_env) == []


def test_the_build_tool_s_own_names_in_a_build_step_are_reviewed() -> None:
    """BuildKit adds its tracing names and a locale to every RUN step (seen building combined-9
    on 11 Dec): tracing is dropped like any switch that sends data out; the locale is kept."""
    build_step = dict.fromkeys(
        [
            "TRACEPARENT",
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
            "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
            "OTEL_TRACES_EXPORTER",
            "LC_CTYPE",
        ],
        "x",
    )

    assert sup.unreviewed_env(build_step) == []
    assert sup.engine_env(build_step) == {
        "LC_CTYPE": "x",
        **COMPILE_CACHES,
        **sup.ENGINE_ENV_FIXED,
    }


def test_an_unreviewed_name_in_the_image_environment_is_found() -> None:
    """The image build fails on an environment name that is neither kept, fixed nor known to
    be dropped (review of #78): a new base image cannot add a name nobody looked at."""
    image_env = {
        "PATH": "/usr/bin",
        "VLLM_NO_USAGE_STATS": "1",
        "DEBIAN_FRONTEND": "noninteractive",
        "VLLM_BUILD_COMMIT": "abc",
        "LIBRARY_PATH": "/usr/local/cuda/lib64/stubs",
        "NCCL_SOCKET_IFNAME": "eth0",
    }

    assert sup.unreviewed_env(image_env) == ["LIBRARY_PATH", "NCCL_SOCKET_IFNAME"]


CPU_BASE_LD_PRELOAD = "/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4:/opt/venv/lib/libiomp5.so"


def test_the_cpu_engine_base_s_environment_is_all_reviewed() -> None:
    """The vLLM v0.35.0 x86 CPU base (read from its image config, 12 Dec) builds: compiler and
    build-cache names are dropped, the venv is kept, and the base's own allocator preload is
    kept."""
    image_env = {
        "PATH": "/opt/venv/bin:/usr/bin",
        "MAX_JOBS": "16",
        "SCCACHE_BUCKET": "",
        "SCCACHE_REGION": "",
        "SCCACHE_S3_NO_CREDENTIALS": "",
        "SCCACHE_IDLE_TIMEOUT": "",
        "CC": "/usr/bin/gcc-15",
        "CXX": "/usr/bin/g++-15",
        "CCACHE_DIR": "/root/.cache/ccache",
        "CMAKE_CXX_COMPILER_LAUNCHER": "ccache",
        "COMPILER_PATH": "/opt/binutils/bin",
        "VIRTUAL_ENV": "/opt/venv",
        "UV_PYTHON_INSTALL_DIR": "/opt/uv/python",
        "UV_HTTP_TIMEOUT": "500",
        "UV_INDEX_STRATEGY": "unsafe-best-match",
        "UV_LINK_MODE": "copy",
        "TARGETARCH": "amd64",
        "UV_COMPILE_BYTECODE": "1",
        "LD_PRELOAD": CPU_BASE_LD_PRELOAD,
    }

    assert sup.unreviewed_env(image_env) == []
    assert sup.engine_env(image_env) == {
        "PATH": "/opt/venv/bin:/usr/bin",
        "VIRTUAL_ENV": "/opt/venv",
        "LD_PRELOAD": CPU_BASE_LD_PRELOAD,
        **COMPILE_CACHES,
        **sup.ENGINE_ENV_FIXED,
    }


@pytest.mark.parametrize("value", ["/data/evil.so", CPU_BASE_LD_PRELOAD + ":/data/evil.so", ""])
def test_a_preload_other_than_the_pinned_base_s_is_never_passed_on(value: str) -> None:
    """LD_PRELOAD loads code into the engine: only the pinned base's exact value is kept. Any
    other value is dropped at run time and fails the image build (review of the CPU base)."""
    env = {"PATH": "/usr/bin", "LD_PRELOAD": value}

    assert "LD_PRELOAD" not in sup.engine_env(env)
    assert sup.unreviewed_env(env) == ["LD_PRELOAD"]


def test_the_engine_image_build_runs_the_environment_review() -> None:
    dockerfile = (SUPERVISOR.parents[4] / "image" / "engine.Dockerfile").read_text()
    check = dockerfile.index("supervisor.unreviewed_env(")

    assert dockerfile.index("COPY src/trishool_miner/agent/engine/supervisor.py") < check
    assert check < dockerfile.index("ARG TOPLOC")  # a build arg would show as a name


def test_the_supervisor_and_its_engine_never_write_a_core_dump() -> None:
    """A crashed engine's memory holds prompts (review of #78): the core limit is 0, hard too,
    so the engine it starts cannot raise it."""
    code = (
        "import resource, sys; sys.path.insert(0, sys.argv[1]); import supervisor;"
        " supervisor.no_core_dumps(); print(resource.getrlimit(resource.RLIMIT_CORE))"
    )

    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code, str(SUPERVISOR.parent)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    assert out.strip() == "(0, 0)"


def test_generation_bump_restarts(rig: Callable[[], Rig]) -> None:
    r = rig()
    r.wait_state(r.request(), "ready")
    first = r.runs()
    assert len(first) == 1
    bumped = cf.bump_generation(r.control)
    assert bumped == r.gen + 1
    r.wait_state(bumped, "ready")
    runs = r.runs()
    assert len(runs) == 2 and runs[0] != runs[1]
    # old engine process is gone
    end = time.time() + 5
    alive = True
    while alive and time.time() < end:
        try:
            os.kill(int(first[0]), 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
    assert not alive
    r.stop()


def test_a_stop_request_ends_the_engine_and_goes_idle(rig: Callable[[], Rig]) -> None:
    """The engine's files must be closed before its model folder is deleted."""
    r = rig()
    r.wait_state(r.request(), "ready")
    [pid] = r.runs()

    cf.write_stop(r.control, r.gen + 1)

    r.wait_state(r.gen + 1, "idle")
    end = time.time() + 5
    alive = True
    while alive and time.time() < end:
        try:
            os.kill(int(pid), 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
    assert not alive and len(r.runs()) == 1
    r.stop()


def test_crash_then_one_automatic_restart_then_exited(rig: Callable[[], Rig]) -> None:
    r = rig()
    gen = r.request("crash")
    st = r.wait_state(gen, "exited")
    assert st["exit_code"] == 3
    assert len(r.runs()) == 2  # first run + exactly one automatic restart
    time.sleep(0.4)
    assert len(r.runs()) == 2  # then it stays exited
    out = r.stop()
    assert out.count("engine_exit code=3") == 2
    assert "SECRET-PROMPT" not in out


def test_startup_crash_reports_its_reason_in_state(rig: Callable[[], Rig]) -> None:
    r = rig()
    gen = r.request("oom")

    st = r.wait_state(gen, "exited")

    assert (st["crash"]["reason"], st["crash"]["exit_code"]) == ("gpu_out_of_memory", 1)
    assert st["crash"]["numbers"]["tried_mib"] == 2048
    assert st["crash"]["numbers"]["weights_mib"] == 52470
    out = r.stop()
    assert "CUDA" not in out and "SECRET-PROMPT" not in out


def watch_start(r: Rig, gen: int, until: Callable[[list[dict[str, Any]]], bool]) -> list:
    """The `progress` reports state.json shows while generation `gen` starts."""
    end = time.time() + 10
    seen: list[dict[str, Any]] = []
    while time.time() < end and not until(seen):
        st = cf.read_state(r.control) or {}
        if st.get("generation") == gen and st.get("state") == cf.STARTING and "progress" in st:
            seen.append(st["progress"])
        time.sleep(0.1)
    return seen


def test_a_start_in_progress_reports_its_phase(rig: Callable[..., Rig]) -> None:
    """Out-of-step N2: a progress bar redrawn with carriage returns still counts."""
    r = rig(TRISHOOL_ENGINE_PROGRESS_S="0.05")
    (r.model_dir / "hold").write_text("2")
    gen = r.request("slow_start")

    seen = watch_start(r, gen, lambda seen: any(p.get("done") == 1 for p in seen))
    st = r.wait_state(gen, "ready")

    assert {"phase": "loading_weights", "done": 1, "total": 2}.items() <= seen[-1].items()
    assert "progress" not in st
    assert "shards" not in r.stop()


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs Linux /proc")
def test_a_working_engine_s_cpu_time_moves(rig: Callable[..., Rig]) -> None:
    """Out-of-step N5: a sign of life that needs no engine line."""
    r = rig(TRISHOOL_ENGINE_PROGRESS_S="0.05")
    (r.model_dir / "hold").write_text("3")
    gen = r.request("slow_start")

    seen = watch_start(r, gen, lambda seen: len({p.get("cpu_ticks") for p in seen}) >= 3)

    assert len({p["cpu_ticks"] for p in seen}) >= 3


def test_startup_kill_reports_exit_137_and_the_signal(rig: Callable[[], Rig]) -> None:
    r = rig()
    gen = r.request("oom_sigkill")

    st = r.wait_state(gen, "exited")

    assert st["crash"]["exit_code"] == 137
    assert st["crash"]["signal"] == "sigkill"
    assert st["crash"]["reason"] == "gpu_out_of_memory"
    r.stop()


def test_lines_after_ready_never_reach_the_reason(rig: Callable[[], Rig]) -> None:
    r = rig()
    gen = r.request("oom_after_ready_once")
    r.wait_state(gen, "ready")

    st = r.wait_state(gen, "exited")

    # the second run's own start-up failure: the first run's after-ready line is not carried
    assert st["crash"] == {"reason": "unknown", "exit_code": 3, "phase": "process_started"}
    r.stop()


def test_a_crash_while_serving_is_reported_as_a_code_with_phase_api_up(
    rig: Callable[..., Rig], tmp_path: Path
) -> None:
    """Operator 10 Dec: after the API is up only crash markers are read; the code leaves, the
    line (here with a prompt-like marker in it) never does."""
    r = rig()
    gen = r.request("oom_after_ready")
    r.wait_state(gen, "ready")
    end = time.time() + 20
    st: dict[str, Any] = {}
    while time.time() < end and "last_crash" not in st:
        st = cf.read_state(r.control) or {}
        time.sleep(0.1)

    out = r.stop()

    # The supervisor restarts it once by itself; the crash it restarted from is kept as codes.
    assert st["last_crash"] == {"reason": "cuda_error", "exit_code": 1, "phase": "api_up"}
    assert "SECRET-PROMPT" not in out
    assert files_outside_the_engine_log_holding(tmp_path / "data", "SECRET-PROMPT") == []
    assert "illegal memory access" not in "\n".join(engine_log_lines(r))


def test_the_crash_a_restart_came_from_is_cleared_once_ready_again(rig: Callable[..., Rig]) -> None:
    """Review of #79: last_crash is shown only while the automatic restart runs."""
    r = rig()
    gen = r.request("oom_after_ready")
    r.wait_state(gen, "ready")

    restarting = wait_for_state(r, lambda st: "last_crash" in st)
    ready_again = wait_for_state(r, lambda st: st.get("state") == cf.READY)
    r.stop()

    assert restarting["last_crash"]["phase"] == "api_up"
    assert "last_crash" not in ready_again


def test_a_restart_that_recovered_stays_on_record_once_ready_again(
    rig: Callable[..., Rig], tmp_path: Path
) -> None:
    """Operator 10 Dec (b): the box says "engine restarted after a crash". The supervisor keeps,
    for this start, how many times it restarted by itself and the crash it last came back from
    (codes only), also once the engine is ready again."""
    r = rig()
    gen = r.request("oom_after_ready")
    r.wait_state(gen, "ready")

    ready_again = wait_for_state(
        r, lambda st: st.get("state") == cf.READY and st.get("restarts", {}).get("count", 0) >= 1
    )
    out = r.stop()

    assert isinstance(ready_again["restarts"]["run"], str)  # one id per supervisor process
    assert ready_again["restarts"]["crash"] == {
        "reason": "cuda_error",
        "exit_code": 1,
        "phase": "api_up",
    }
    assert "SECRET-PROMPT" not in out
    assert files_outside_the_engine_log_holding(tmp_path / "data", "SECRET-PROMPT") == []
    assert "illegal memory access" not in "\n".join(engine_log_lines(r))


def test_an_engine_dead_exit_0_while_serving_is_one_crash_restart(rig: Callable[..., Rig]) -> None:
    """GPU-4 (13 Dec, G6): `kill -9` on EngineCore makes vLLM's API server log EngineDeadError and
    exit 0. That is a crash: one automatic restart, kept on record with exit code 0."""
    r = rig()
    gen = r.request("engine_dead_after_ready_once")
    r.wait_state(gen, "ready")

    ready_again = wait_for_state(
        r, lambda st: st.get("state") == cf.READY and st.get("restarts", {}).get("count", 0) >= 1
    )
    runs = r.runs()
    r.stop()

    assert len(runs) == 2
    assert ready_again["restarts"]["count"] == 1
    assert ready_again["restarts"]["crash"] == {
        "reason": "unknown",
        "exit_code": 0,
        "phase": "api_up",
    }


def test_an_engine_whose_child_died_at_start_is_restarted_in_seconds(
    rig: Callable[..., Rig],
) -> None:
    """TEE test 24 Dec: SGLang's detokenizer died at start; the engine lived on with /health
    failing for 12 minutes, then exited 0. The supervisor ends it at the line instead: one
    automatic restart, ready again well inside the agent's 30 s."""
    r = rig()
    t0 = time.monotonic()
    gen = r.request("child_died_at_start_once")

    ready_again = wait_for_state(
        r, lambda st: st.get("state") == cf.READY and st.get("restarts", {}).get("count", 0) >= 1
    )
    took = time.monotonic() - t0
    runs = r.runs()
    out = r.stop()

    assert took < 15
    assert len(runs) == 2
    assert ready_again["generation"] == gen
    assert ready_again["restarts"]["crash"]["reason"] == "unknown"  # our kill, not the host's
    assert ready_again["restarts"]["crash"]["exit_code"] == 137
    assert f"engine_child_died generation={gen}" in out


def test_an_engine_whose_child_died_while_serving_is_restarted_in_seconds(
    rig: Callable[..., Rig],
) -> None:
    """After ready the line counts once /health fails too (CHILD_DIED_CONFIRM_S, 3 s)."""
    r = rig()
    gen = r.request("child_died_after_ready_once")
    r.wait_state(gen, "ready")
    t0 = time.monotonic()

    ready_again = wait_for_state(
        r, lambda st: st.get("state") == cf.READY and st.get("restarts", {}).get("count", 0) >= 1
    )
    took = time.monotonic() - t0
    runs = r.runs()
    r.stop()

    assert took < 15
    assert len(runs) == 2
    assert ready_again["restarts"]["crash"]["phase"] == "api_up"
    assert ready_again["restarts"]["crash"]["reason"] == "unknown"


def test_a_child_died_line_with_health_still_ok_ends_nothing(rig: Callable[..., Rig]) -> None:
    """A customer who makes the engine print the line cannot restart a healthy engine."""
    r = rig()
    gen = r.request("child_line_after_ready")
    r.wait_state(gen, "ready")

    time.sleep(6)  # the line (at 1.5 s) plus twice the confirm time
    st = cf.read_state(r.control) or {}
    runs = r.runs()
    out = r.stop()

    assert len(runs) == 1
    assert st["state"] == cf.READY and "last_crash" not in st
    assert "engine_child_died" not in out


def wait_for_state(r: Rig, done: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    end = time.time() + 20
    while time.time() < end:
        st = cf.read_state(r.control) or {}
        if done(st):
            return st
        time.sleep(0.05)
    raise AssertionError(f"state never matched; have {cf.read_state(r.control)}")


def test_crash_once_recovers(rig: Callable[[], Rig]) -> None:
    r = rig()
    gen = r.request("crash_once")
    r.wait_state(gen, "ready")
    assert len(r.runs()) == 2
    r.stop()


def test_invalid_start_refused(rig: Callable[[], Rig]) -> None:
    r = rig()
    cf.write_start(r.control, 1, str(r.model_dir), "rel", {"trust_remote_code": False})
    st = r.wait_state(1, "exited")
    assert st["error"] == "trust_remote_code"
    cf.write_start(r.control, 2, "/etc", "rel", SETTINGS)
    st = r.wait_state(2, "exited")
    assert st["error"] == "model_dir_outside_data"
    assert r.runs() == []
    r.stop()


def test_stale_start_from_previous_boot_ignored(tmp_path: Path) -> None:
    data = tmp_path / "data"
    control = data / "engine" / "control"
    cf.write_start(control, 7, str(data / "models" / "x"), "rel", SETTINGS)
    env = {**os.environ, "TRISHOOL_DATA_DIR": str(data), "TRISHOOL_SUPERVISOR_POLL_S": "0.05"}
    proc = subprocess.Popen(  # noqa: S603
        [sys.executable, str(SUPERVISOR)], env=env, stdout=subprocess.PIPE, text=True
    )
    try:
        time.sleep(0.6)
        st = cf.read_state(control)
        assert st is not None and st["state"] == "idle"
        assert json.loads((control / "start.json").read_text())["generation"] == 7
    finally:
        proc.kill()
        proc.communicate()


def make_supervisor(tmp_path: Path) -> Supervisor:
    return Supervisor(tmp_path / "control", tmp_path / "control", tmp_path / "logs")


def test_control_dir_chowned_to_agent_when_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sup = make_supervisor(tmp_path)
    sup.control_dir.mkdir()
    (sup.control_dir / "start.json").write_text("{}")
    calls: list[tuple[Path, int, int]] = []
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "chown", lambda p, u, g: calls.append((Path(p), u, g)))
    monkeypatch.setenv("TRISHOOL_AGENT_UID", "4242")
    monkeypatch.setenv("TRISHOOL_AGENT_GID", "4343")
    sup._grant_agent_control()
    assert calls == [
        (sup.control_dir, 4242, 4343),
        (sup.control_dir / "start.json", 4242, 4343),
    ]


def test_control_dir_not_chowned_when_not_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sup = make_supervisor(tmp_path)
    sup.control_dir.mkdir()
    calls: list[object] = []
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(os, "chown", lambda *a: calls.append(a))
    sup._grant_agent_control()
    assert calls == []


def test_an_eager_box_writes_eager_into_the_engine_file_and_the_command(tmp_path: Path) -> None:
    data = tmp_path / "data"
    sup = Supervisor(
        data,
        data / "control",
        tmp_path / "logs",
        engine_file=tmp_path / "run" / "engine.json",
        weights_dir=Path("/weights"),
        eager=True,
    )
    start = cf.write_start(sup.control_dir, 1, str(data / "models" / "rel"), "rel", SETTINGS)

    argv = sup._write_engine_file(start)

    assert "--enforce-eager" in argv
    assert argv == engine_cmd.argv_from_file(sup.engine_file)
    assert json.loads(sup.engine_file.read_text())["eager"] is True


def test_a_loopback_box_writes_loopback_into_the_engine_file_and_the_command(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    sup = Supervisor(
        data,
        data / "control",
        tmp_path / "logs",
        engine_file=tmp_path / "run" / "engine.json",
        weights_dir=Path("/weights"),
        loopback=True,
    )
    start = cf.write_start(sup.control_dir, 1, str(data / "models" / "rel"), "rel", SETTINGS)

    argv = sup._write_engine_file(start)

    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert argv == engine_cmd.argv_from_file(sup.engine_file)
    assert json.loads(sup.engine_file.read_text())["loopback"] is True


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({"TRISHOOL_ENGINE_LOOPBACK": "1"}, True),
        ({}, False),
        ({"TRISHOOL_ENGINE_LOOPBACK": "0"}, False),
    ],
)
def test_the_loopback_switch_is_read_from_the_box_environment(
    environ: dict[str, str], expected: bool
) -> None:
    assert sup.loopback_from_env(environ) is expected


def test_the_eager_switch_is_read_from_the_box_environment() -> None:
    assert sup.eager_from_env({"TRISHOOL_ENGINE_EAGER": "1"}) is True
    assert sup.eager_from_env({}) is False


def test_command_comes_from_engine_json_not_start_json(tmp_path: Path) -> None:
    data = tmp_path / "data"
    sup = Supervisor(
        data,
        data / "control",
        tmp_path / "logs",
        engine_file=tmp_path / "run" / "engine.json",
        weights_dir=Path("/weights"),
    )
    start = cf.write_start(sup.control_dir, 1, str(data / "models" / "rel"), "rel", SETTINGS)
    start["argv"] = ["vllm", "serve", "/etc", "--trust-remote-code", "--api-key", "x"]
    assert cf.validate_start(start, data) is None
    argv = sup._write_engine_file(start)
    assert argv == engine_cmd.argv_from_file(sup.engine_file)
    assert argv[:3] == ["vllm", "serve", "/weights/rel"]
    assert "--trust-remote-code" not in argv and "--api-key" not in argv and "/etc" not in argv
    assert json.loads(sup.engine_file.read_text()) == {
        "model_dir": "/weights/rel",
        "settings": SETTINGS,
    }
    assert sup.engine_file.stat().st_mode & 0o777 == 0o644
    assert not any(a.startswith("--enable-log-requests") for a in argv)


def test_model_dir_outside_models_gets_no_command(tmp_path: Path) -> None:
    data = tmp_path / "data"
    sup = Supervisor(data, data / "control", tmp_path / "logs", engine_file=tmp_path / "e.json")
    start = {"generation": 1, "model_dir": str(data / "other"), "settings": SETTINGS}
    assert sup._write_engine_file(start) is None
    assert not sup.engine_file.exists()


def test_trust_remote_code_never_gets_a_command(tmp_path: Path) -> None:
    data = tmp_path / "data"
    sup = Supervisor(data, data / "control", tmp_path / "logs", engine_file=tmp_path / "e.json")
    start = {
        "generation": 1,
        "model_dir": str(data / "models" / "rel"),
        "settings": {**SETTINGS, "trust_remote_code": True},
    }
    with pytest.raises(ValueError, match="setting_not_allowed"):  # supervisor's flat engine_cmd
        sup._write_engine_file(start)


class ModelsServer(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = b"{}" if self.path == "/health" else b'{"data": [{"id": "served"}]}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


def test_ready_needs_models_id_equal_to_served_name(tmp_path: Path) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), ModelsServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        sup = Supervisor(
            tmp_path,
            tmp_path / "control",
            tmp_path / "logs",
            health_url=f"http://127.0.0.1:{server.server_port}/health",
        )
        sup._served_name = "other"
        assert not sup._ready()
        sup._served_name = "served"
        assert sup._ready()
    finally:
        server.shutdown()
        server.server_close()


def test_every_loaders_model_dir_maps_into_the_engines_weights_mount(tmp_path: Path) -> None:
    """The engine reads weights only through its read-only /weights mount (the data volume's
    `models` subpath). A Hugging Face release's folder must map there like an encrypted one's;
    on 8 Dec a live box downloaded and verified a private repo, then the engine refused the
    folder (weights were under <data>/weights) and the load failed engine_crash."""
    from trishool_miner.agent.weights.hf import HfLoader
    from trishool_miner.agent.weights.loader import WeightsLoader

    sup = Supervisor(
        tmp_path, tmp_path / "control", tmp_path / "logs", weights_dir=Path("/weights")
    )
    root = "ab" * 32
    hf_dir = HfLoader(tmp_path).model_dir(root)
    wenc_dir = WeightsLoader(tmp_path).model_dir("rel-1")

    assert sup._weights_path(str(hf_dir)) == Path("/weights") / f"hf-{root}"
    assert sup._weights_path(str(wenc_dir)) == Path("/weights") / "rel-1"


# ---- GPU XIDs from the kernel log (the engine is root with CAP_SYSLOG; the agent is not) ------

KMSG_LINES = [
    "6,1001,5000000,-;nvidia 0000:3b:00.0: enabling device\n",
    "3,1002,6000000,-;NVRM: Xid (PCI:0000:3b:00): 31, pid=4242, name=python3, Ch 00000008\n",
    "3,1003,7000000,-;NVRM: Xid (PCI:0000:5E:00): 79, GPU has fallen off the bus.\n",
    "3,1004,8000000,-;NVRM: Xid (PCI:0000:3b:00): 13, Graphics Exception\n",
    "",
]


def test_the_follower_writes_codes_and_gpus_only(tmp_path: Path) -> None:
    import io

    follower = sup.XidFollower(tmp_path, open_kmsg=lambda: io.StringIO("".join(KMSG_LINES)))

    follower.run()

    doc = cf.read_xid(tmp_path)
    assert doc is not None and doc["source"] == "kmsg"
    assert doc["gpus"] == {
        "0000:3b:00": {"count": 2, "last": 13, "seq": 3},
        "0000:5e:00": {"count": 1, "last": 79, "seq": 2, "fault": 79, "fault_seq": 2},
    }
    raw = (tmp_path / cf.XID_FILE).read_text()
    assert "python3" not in raw and "4242" not in raw and "fallen" not in raw
    assert (tmp_path / cf.XID_FILE).stat().st_mode & 0o777 == 0o644  # the agent reads it


def test_the_follower_keeps_each_gpu_s_first_hardware_fault(tmp_path: Path) -> None:
    """#75's known gap: a fault then a mild XID inside one agent poll must not vanish; the
    engine, which sees every line, keeps the first fault per GPU (design §12a)."""
    import io

    lines = [
        "3,1,1,-;NVRM: Xid (PCI:0000:3b:00): 63, Row remap\n",
        "3,2,2,-;NVRM: Xid (PCI:0000:3b:00): 79, GPU has fallen off the bus.\n",
        "3,3,3,-;NVRM: Xid (PCI:0000:3b:00): 13, Graphics Exception\n",
    ]
    follower = sup.XidFollower(tmp_path, open_kmsg=lambda: io.StringIO("".join(lines)))

    follower.run()

    doc = cf.read_xid(tmp_path)
    assert doc is not None
    assert doc["gpus"]["0000:3b:00"] == {
        "count": 3,
        "last": 13,
        "seq": 3,
        "fault": 63,
        "fault_seq": 1,
    }


def test_an_unreadable_kernel_log_reports_none(tmp_path: Path) -> None:
    def refused() -> Any:
        raise PermissionError("dmesg_restrict")

    sup.XidFollower(tmp_path, open_kmsg=refused).run()

    assert cf.read_xid(tmp_path) == {"source": "none", "gpus": {}, "ts": ANY}


def test_a_broken_follower_reports_none_and_never_raises(tmp_path: Path) -> None:
    def broken() -> Any:
        raise RuntimeError("bad")

    sup.XidFollower(tmp_path, open_kmsg=broken).guarded()

    assert cf.read_xid(tmp_path)["source"] == "none"  # type: ignore[index]


@pytest.mark.parametrize(
    "doc",
    [
        {"source": "dmesg", "gpus": {}},
        {"source": "kmsg", "gpus": []},
        {"source": "kmsg", "gpus": {"g": {"count": -1, "last": 0, "seq": 0}}},
        {"source": "kmsg", "gpus": {"g": {"count": True, "last": 0, "seq": 0}}},
        {"source": "kmsg", "gpus": {"g": {"count": 1, "last": 0}}},
    ],
)
def test_a_malformed_xid_report_is_ignored(tmp_path: Path, doc: dict) -> None:
    cf.write_json_atomic(tmp_path / cf.XID_FILE, doc)

    assert cf.read_xid(tmp_path) is None


@pytest.mark.parametrize(
    "value",
    [
        "/data/evil",
        "/data/evil:" + GPU_BASE_LD_LIBRARY_PATH,
        GPU_BASE_LD_LIBRARY_PATH + ":/data/evil",
        "/usr/local/cuda/lib64",
        "",
    ],
)
def test_a_library_path_other_than_the_pinned_base_s_is_never_passed_on(value: str) -> None:
    """G10b: LD_LIBRARY_PATH decides which shared libraries the engine loads, so like LD_PRELOAD
    only the pinned GPU bases' exact value is kept. Any other value is dropped at run time and
    fails the image build."""
    env = {"PATH": "/usr/bin", "LD_LIBRARY_PATH": value}

    assert "LD_LIBRARY_PATH" not in sup.engine_env(env)
    assert sup.unreviewed_env(env) == ["LD_LIBRARY_PATH"]


def test_the_gpu_bases_library_path_is_kept_exactly() -> None:
    """G10b: the GPU bases' own value reaches the engine unchanged and passes the build review."""
    env = {"PATH": "/usr/bin", "LD_LIBRARY_PATH": GPU_BASE_LD_LIBRARY_PATH}

    assert sup.engine_env(env)["LD_LIBRARY_PATH"] == GPU_BASE_LD_LIBRARY_PATH
    assert sup.unreviewed_env(env) == []


def test_every_compiled_code_cache_is_on_the_data_disk() -> None:
    """The engine's /tmp is a noexec tmpfs: code compiled there cannot be loaded (G16, the CPU
    engine's crash). GPU boxes worked only because vLLM's own cache was set; every compiler's
    cache is now fixed under <data>/engine/cache, so a vLLM upgrade cannot bring that crash."""
    env = sup.engine_env({"PATH": "/usr/bin"}, cache_root=CACHE_ROOT)

    assert {name: env[name] for name in COMPILE_CACHES} == COMPILE_CACHES


def test_a_compile_cache_given_elsewhere_is_moved_to_the_data_disk() -> None:
    """A base image or compose naming /tmp (or anywhere else) never decides where code is
    compiled."""
    inherited = dict.fromkeys(COMPILE_CACHES, "/tmp/somewhere")  # noqa: S108

    env = sup.engine_env(inherited, cache_root=CACHE_ROOT)

    assert {name: env[name] for name in COMPILE_CACHES} == COMPILE_CACHES


def test_the_cache_root_follows_the_data_dir() -> None:
    env = sup.engine_env({}, cache_root="/mnt/box/engine/cache")

    assert env["TRITON_CACHE_DIR"] == "/mnt/box/engine/cache/triton"


def test_a_base_image_setting_a_compile_cache_still_builds() -> None:
    """The supervisor overrides these, so a base that sets one needs no new review."""
    image_env = dict.fromkeys(COMPILE_CACHES, "/root/.cache/x")

    assert sup.unreviewed_env(image_env) == []


def test_the_log_guard_follows_the_image_profile_s_front_end() -> None:
    """The Rust front end's lines are audited apart: its rules only with its profile switch."""
    version = "0.1.dev26450+g3f71d086c"

    python = sup.log_rules(version, lambda: None)
    rust = sup.log_rules(version, lambda: {"rust_frontend": True})

    assert python is sup.engine_log.ruleset_for(version)
    assert rust is sup.engine_log.ruleset_for(version, rust_frontend=True)
    assert rust is not python
    assert sup.log_rules("0.35.0", lambda: {"rust_frontend": True}) is None


def test_an_unreadable_profile_withholds_every_engine_line() -> None:
    def bad() -> None:
        raise sup.engine_cmd.SettingsError("bad_profile")

    assert sup.log_rules("0.1.dev26450+g3f71d086c", bad) is None
