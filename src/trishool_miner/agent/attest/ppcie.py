"""Multi-GPU proof (box_protocol_v1.md "PPCIe proof"): fresh GPU evidence from dstack's
AttestGpu and NVSwitch evidence from NVIDIA's `nvattest`, both for the GPU nonce. How many GPUs
and switches to expect comes from the release (never a constant here). The box only collects
and counts; the platform checks every signature and fabric rule, so anything odd is refused,
never repaired."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

from trishool_miner.agent.attest import versioned
from trishool_miner.agent.attest.dstack import AttestError
from trishool_miner.agent.attest.gpu import EXIT_TIMED_OUT, Runner, default_runner

GPU_FORMAT = "nvidia-nvattest-collect-evidence-json-v1"
SWITCH_FORMAT = "nvidia-nvattest-collect-evidence-nvswitch-json-v1"
NVATTEST = "nvattest"
# Runs beside AttestGpu (dstack.ATTEST_GPU_TIMEOUT_S), both after Attest, inside the hub's 60 s
# evidence wait.
NVATTEST_TIMEOUT_S = 25.0
# The whole GPU + NVSwitch collection, a little over either tool's own limit: a wedged tool or
# dstack call ends the proof (refused), it never holds the box's quiet moment open.
COLLECT_TIMEOUT_S = 30.0


def gpu_items(body: str) -> list[dict[str, Any]]:
    """The evidence list inside AttestGpu's one bundle (dstack writes it as hex JSON bytes)."""
    try:
        bundles = json.loads(body).get("bundles")
        (bundle,) = bundles
        if (bundle.get("vendor"), bundle.get("format")) != ("nvidia", GPU_FORMAT):
            raise ValueError("not nvattest GPU evidence")
        items = json.loads(versioned.to_bytes(bundle.get("evidence")).decode("utf-8"))
    except (AttributeError, TypeError, ValueError, AttestError) as error:
        raise AttestError("ppcie_gpu_evidence_bad") from error
    if not _is_evidence_list(items):
        raise AttestError("ppcie_gpu_evidence_bad")
    return items


def switch_items(stdout: str) -> list[dict[str, Any]]:
    """The `evidences` of `nvattest collect-evidence --format json`: its last JSON object, as
    NVIDIA's own PPCIe verifier reads it (log lines may come first)."""
    start = stdout.rfind('\n{"')
    text = stdout[start + 1 :] if start >= 0 else stdout
    try:
        output = json.loads(text)
        items = output.get("evidences")
        result_code = output.get("result_code")
    except (AttributeError, ValueError) as error:
        raise AttestError("ppcie_switch_evidence_bad") from error
    if result_code != 0 or not _is_evidence_list(items):
        raise AttestError("ppcie_switch_evidence_bad")
    return items


def _is_evidence_list(items: Any) -> bool:
    return isinstance(items, list) and bool(items) and all(isinstance(i, dict) for i in items)


async def collect_switches(nonce32: bytes, runner: Runner) -> list[dict[str, Any]]:
    code, stdout = await runner(
        [
            NVATTEST,
            "collect-evidence",
            "--device",
            "nvswitch",
            "--nonce",
            nonce32.hex(),
            "--format",
            "json",
        ]
    )
    if code == EXIT_TIMED_OUT:
        raise AttestError("ppcie_collect_timeout")
    if code != 0:
        raise AttestError("nvattest_unavailable")
    return switch_items(stdout)


async def collect(
    attest_gpu: Callable[[bytes], Awaitable[str]],
    nonce32: bytes,
    switch_runner: Runner,
    gpu_count: int,
    nvswitch_count: int,
    want_switch_evidence: bool = True,
) -> list[dict[str, Any]]:
    """The `gpus` list for one GPU nonce: AttestGpu and nvattest side by side, then exactly the
    release's counts. A box with no NVSwitches (nvswitch_count 0), or asked for no switch
    evidence, never runs nvattest and sends the GPU bundle only."""
    if not want_switch_evidence:
        nvswitch_count = 0

    async def switches() -> list[dict[str, Any]]:
        if nvswitch_count == 0:
            return []
        return await collect_switches(nonce32, switch_runner)

    try:
        gpu_body, switch_list = await asyncio.wait_for(
            asyncio.gather(attest_gpu(nonce32), switches()), COLLECT_TIMEOUT_S
        )
    except TimeoutError as error:
        raise AttestError("ppcie_collect_timeout") from error
    gpus = gpu_items(gpu_body)
    if len(gpus) != gpu_count:
        raise AttestError("ppcie_gpu_count_mismatch")
    if len(switch_list) != nvswitch_count:
        raise AttestError("ppcie_switch_count_mismatch")
    return bundles(gpus, switch_list)


def bundles(gpus: list[dict[str, Any]], switches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The evidence object's `gpus` list: the GPU bundle, then the NVSwitch bundle when the box
    has NVSwitches."""
    parts = [(GPU_FORMAT, gpus), *([(SWITCH_FORMAT, switches)] if switches else [])]
    return [
        {
            "index": index,
            "evidence": {"vendor": "nvidia", "format": form, "evidence_json": items},
        }
        for index, (form, items) in enumerate(parts)
    ]


# The dstack OS's /usr, mounted read-only by a ppcie release (bootstrap/release.py). Its nvattest
# runs under the OS's own loader and libraries (xmlsec1, OpenSSL, libnvat, NSCQ, NVML), never
# the image's, so the image ships none of them (operator, 9 Dec 2026: "yes Borrow from OS").
OS_USR = "/run/dstack-os/usr"
OS_NVATTEST = [
    f"{OS_USR}/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
    "--library-path",
    f"{OS_USR}/lib/x86_64-linux-gnu:{OS_USR}/lib",
    f"{OS_USR}/bin/nvattest",
]


def os_command(argv: list[str]) -> list[str]:
    """`nvattest …` as the OS's nvattest under the OS's loader."""
    if not argv or argv[0] != NVATTEST:
        raise ValueError("only nvattest runs from the OS")
    return [*OS_NVATTEST, *argv[1:]]


async def nvattest_runner(argv: list[str]) -> tuple[int, str]:
    """Runs the OS's nvattest, killed after NVATTEST_TIMEOUT_S; missing (not mounted) is 127."""
    return await default_runner(os_command(argv), NVATTEST_TIMEOUT_S)
