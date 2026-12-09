"""Shared setup for the self-attested collector tests: the vector's keys, facts and a fake
nvidia-smi / nvattest runner."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from trishool_miner.agent.attest.box_key import BoxKey
from trishool_miner.agent.attest.self_attest import SelfEvidenceCollector
from trishool_miner.agent.keys import BoxKeys

SELF_VECTORS = json.loads(
    (Path(__file__).parents[3] / "vectors" / "self_attested_v1.json").read_text()
)
NOW_MS = 1_765_238_400_000
IMAGES = {"agent": "sha256:" + "a" * 64, "engine": "sha256:" + "b" * 64}
HOST_FACTS = {
    "cpu": {"model": "AMD EPYC 9554 64-Core Processor", "cores": 64},
    "memory_bytes": 1082331758592,
    "disk": {"total_bytes": 3840000000000, "free_bytes": 3500000000000},
}
FACTS_OUT = "0, NVIDIA H100 80GB HBM3, GPU-00000000-0000-0000-0000-000000000001, 81559, 580.95.05\n"
INVENTORY_OUT = "0, NVIDIA H100 80GB HBM3, GPU-00000000-0000-0000-0000-000000000001, 81559\n"


class FakeGpuTools:
    """nvidia-smi and nvattest as a box with CC off answers them; any answer can be replaced."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.facts: tuple[int, str] = (0, FACTS_OUT)
        self.nvattest: tuple[int, str] = (127, "")

    async def __call__(self, argv: list[str]) -> tuple[int, str]:
        self.calls.append(argv)
        if argv[0] == "nvattest":
            return self.nvattest
        if "conf-compute" in argv:
            return 6, ""
        if "driver_version" in argv[1]:
            return self.facts
        return 0, INVENTORY_OUT


def vector_session_keys() -> BoxKeys:
    seed = bytes.fromhex(SELF_VECTORS["session_private_seed_hex"])
    return BoxKeys(
        Ed25519PrivateKey.from_private_bytes(seed),
        X25519PrivateKey.generate(),
        Ed25519PrivateKey.generate(),
        MLKEM768PrivateKey.generate(),
        NOW_MS,
    )


def vector_box_key() -> BoxKey:
    return BoxKey.from_seed(bytes.fromhex(SELF_VECTORS["box_private_seed_hex"]))


@pytest.fixture
def gpu_tools() -> FakeGpuTools:
    return FakeGpuTools()


@pytest.fixture
def make_collector(gpu_tools: FakeGpuTools) -> Callable[..., SelfEvidenceCollector]:
    def factory(**changes: Any) -> SelfEvidenceCollector:
        values: dict[str, Any] = {
            "keys": vector_session_keys(),
            "box_key": vector_box_key(),
            "images": IMAGES,
            "gpu_runner": gpu_tools,
            "host_facts": lambda: dict(HOST_FACTS),
            "clock_ms": lambda: NOW_MS,
        } | changes
        return SelfEvidenceCollector(**values)

    return factory
