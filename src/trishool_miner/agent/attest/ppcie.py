"""PPCIe proof for an 8-GPU box on Protected PCIe (box_protocol_v1.md "PPCIe proof"): fresh
GPU evidence from dstack's AttestGpu and NVSwitch evidence from NVIDIA's `nvattest`, both for
the GPU nonce. The box only collects; the platform checks every signature and fabric rule, so
anything odd here is refused rather than repaired."""

from __future__ import annotations

import json
from typing import Any

from trishool_miner.agent.attest import versioned
from trishool_miner.agent.attest.dstack import AttestError
from trishool_miner.agent.attest.gpu import Runner, default_runner

GPU_FORMAT = "nvidia-nvattest-collect-evidence-json-v1"
SWITCH_FORMAT = "nvidia-nvattest-collect-evidence-nvswitch-json-v1"
NVATTEST = "nvattest"
# Runs beside AttestGpu (dstack.ATTEST_GPU_TIMEOUT_S), both after Attest, inside the hub's 60 s
# evidence wait.
NVATTEST_TIMEOUT_S = 25.0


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
    if code != 0:
        raise AttestError("nvattest_unavailable")
    return switch_items(stdout)


def customer_body(gpu_body: str, switches: list[dict[str, Any]]) -> str:
    """A customer's `gpu` (box_protocol_v1.md "Customer attestation"): dstack's AttestGpu bundle
    unchanged, then the NVSwitch evidence as a bundle of the same shape (hex JSON)."""
    gpu_items(gpu_body)
    (gpu_bundle,) = json.loads(gpu_body)["bundles"]
    switch_bundle = {
        "vendor": "nvidia",
        "format": SWITCH_FORMAT,
        "evidence": json.dumps(switches, separators=(",", ":")).encode().hex(),
    }
    return json.dumps({"bundles": [gpu_bundle, switch_bundle]}, separators=(",", ":"))


def bundles(gpus: list[dict[str, Any]], switches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The evidence object's `gpus` list: GPUs first, then NVSwitches."""
    return [
        {
            "index": index,
            "evidence": {"vendor": "nvidia", "format": form, "evidence_json": items},
        }
        for index, (form, items) in enumerate(((GPU_FORMAT, gpus), (SWITCH_FORMAT, switches)))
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
