"""Two-line join, box side: in any TDX guest the box proves itself with a configfs-tsm quote
and NVIDIA evidence from each GPU over the GPU nonce; which path it takes follows from what the
host mounted (dstack's socket, else configfs-tsm), and with neither it says so in one sentence."""

import base64
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from trishool_miner.agent.attest import AttestError
from trishool_miner.agent.attest.nvml_evidence import gpu_evidence
from trishool_miner.agent.attest.plain import PLAIN_TDX_FORMAT, PlainTdxCollector
from trishool_miner.agent.attest.tsm import TsmQuoter
from trishool_miner.agent.config import TSM_ROOTS, ConfigError, find_tsm_root, resolve_tee_mode
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import binding, signing


class FakeConfigfs:
    """The kernel's tsm/report directory: a new entry gets inblob/outblob/provider; writing
    inblob makes outblob a quote carrying those 64 bytes as its report data."""

    def __init__(self, provider: str = "tdx_guest\n", quote_size: int = 1000) -> None:
        self.provider = provider
        self.quote_size = quote_size
        self.entries: dict[str, dict[str, bytes]] = {}
        self.removed: list[str] = []

    def mkdir(self, path: str) -> None:
        self.entries[path] = {"provider": self.provider.encode(), "outblob": b""}

    def write(self, path: str, data: bytes) -> None:
        entry, name = os.path.split(path)
        self.entries[entry][name] = data
        if name == "inblob":
            quote = bytearray(self.quote_size)
            quote[568:632] = data
            self.entries[entry]["outblob"] = bytes(quote)

    def read(self, path: str) -> bytes:
        entry, name = os.path.split(path)
        return self.entries[entry][name]

    def rmdir(self, path: str) -> None:
        self.removed.append(path)


REPORT = bytes(range(64))


async def test_tsm_quote_carries_the_report_data_and_cleans_up() -> None:
    fs = FakeConfigfs()

    quote = await TsmQuoter("/tsm/report", fs).quote(REPORT)

    assert quote[568:632] == REPORT
    assert fs.removed == list(fs.entries)


async def test_tsm_refuses_a_provider_that_is_not_tdx() -> None:
    fs = FakeConfigfs(provider="sev_guest\n")

    with pytest.raises(AttestError, match="tsm_not_tdx"):
        await TsmQuoter("/tsm/report", fs).quote(REPORT)
    assert fs.removed == list(fs.entries)


async def test_tsm_refuses_an_answer_too_short_to_be_a_quote() -> None:
    with pytest.raises(AttestError, match="tsm_bad_response"):
        await TsmQuoter("/tsm/report", FakeConfigfs(quote_size=100)).quote(REPORT)


async def test_tsm_unavailable_is_named() -> None:
    class Broken(FakeConfigfs):
        def mkdir(self, path: str) -> None:
            raise OSError("no configfs")

    with pytest.raises(AttestError, match="tsm_unavailable"):
        await TsmQuoter("/tsm/report", Broken()).quote(REPORT)


def test_tsm_needs_exactly_64_bytes() -> None:
    with pytest.raises(ValueError):
        TsmQuoter.check_report_data(b"short")


class FakeNvml:
    NVML_DEVICE_ARCH_HOPPER = 9
    NVML_DEVICE_ARCH_BLACKWELL = 10

    def __init__(self, archs: list[int]) -> None:
        self.archs = archs
        self.nonces: list[bytes] = []
        self.shutdowns = 0

    def nvmlInit(self) -> None:  # noqa: N802 - mirrors pynvml's names
        pass

    def nvmlShutdown(self) -> None:  # noqa: N802 - mirrors pynvml's names
        self.shutdowns += 1

    def nvmlDeviceGetCount(self) -> int:  # noqa: N802 - mirrors pynvml's names
        return len(self.archs)

    def nvmlDeviceGetHandleByIndex(self, index: int) -> int:  # noqa: N802 - mirrors pynvml's names
        return index

    def nvmlDeviceGetArchitecture(self, handle: int) -> int:  # noqa: N802 - mirrors pynvml's names
        return self.archs[handle]

    def nvmlDeviceGetConfComputeGpuAttestationReport(self, handle: int, nonce: bytes) -> Any:  # noqa: N802 - mirrors pynvml's names
        self.nonces.append(bytes(nonce))
        report = bytes([handle]) * 8 + bytes(nonce)
        return SimpleNamespace(
            attestationReport=report + b"\0" * 10, attestationReportSize=len(report)
        )

    def nvmlDeviceGetConfComputeGpuCertificate(self, handle: int) -> Any:  # noqa: N802 - mirrors pynvml's names
        chain = f"-----BEGIN CERTIFICATE-----{handle}".encode()
        return SimpleNamespace(
            attestationCertChain=chain + b"\0" * 5, attestationCertChainSize=len(chain)
        )


def test_gpu_evidence_is_one_signed_report_per_gpu_over_the_gpu_nonce() -> None:
    nonce = bytes(range(32))
    nvml = FakeNvml([9, 9])

    items = gpu_evidence(nonce, nvml)

    assert [item["arch"] for item in items] == ["HOPPER", "HOPPER"]
    assert base64.b64decode(items[1]["evidence"]) == bytes([1]) * 8 + nonce
    assert base64.b64decode(items[0]["certificate"]) == b"-----BEGIN CERTIFICATE-----0"
    assert nvml.nonces == [nonce, nonce] and nvml.shutdowns == 1


def test_gpu_evidence_names_blackwell() -> None:
    assert gpu_evidence(bytes(32), FakeNvml([10]))[0]["arch"] == "BLACKWELL"


@pytest.mark.parametrize("archs", [[], [7], [9, 10]])
def test_gpu_evidence_refuses_no_gpu_an_unknown_one_or_a_mix(archs: list[int]) -> None:
    with pytest.raises(AttestError, match="gpu_evidence_unavailable"):
        gpu_evidence(bytes(32), FakeNvml(archs))


def test_gpu_evidence_needs_a_32_byte_nonce() -> None:
    with pytest.raises(ValueError):
        gpu_evidence(b"short", FakeNvml([9]))


async def test_plain_collector_sends_a_bare_quote_and_nras_evidence_bound_to_it() -> None:
    keys = BoxKeys.generate()
    seen_nonces: list[bytes] = []

    def evidence(nonce: bytes) -> list[dict[str, str]]:
        seen_nonces.append(nonce)
        return [{"arch": "HOPPER", "certificate": "Yw==", "evidence": "ZQ=="}]

    async def runner(argv: list[str]) -> tuple[int, str]:
        return (
            (0, "CC status: ON") if "conf-compute" in argv else (0, "0, NVIDIA H100, G-1, 81559\n")
        )

    collector = PlainTdxCollector(
        keys, TsmQuoter("/tsm/report", FakeConfigfs()), evidence, gpu_runner=runner
    )
    nonce = signing.to_text(os.urandom(32))

    proof = await collector.collect(nonce, time.time_ns() // 1_000_000 + 60_000, None)

    report = binding.report_data(nonce, keys.session_pubkey, None)
    assert proof["report_data"] == report.hex()
    assert proof["cpu"]["raw"] == {"format": PLAIN_TDX_FORMAT, "source": "configfs-tsm"}
    assert bytes.fromhex(proof["cpu"]["quote"])[568:632] == binding.tdx_report_data(report)
    assert seen_nonces == [binding.gpu_nonce(report)]
    assert proof["gpus"][0]["evidence"]["evidence_json"][0]["arch"] == "HOPPER"
    assert proof["gpu_inventory"][0]["name"] == "NVIDIA H100"
    assert "boot_gpu_evidence" not in proof and proof.get("app_compose") is None


async def no_gpus(argv: list[str]) -> tuple[int, str]:
    return 0, ""


async def test_plain_collector_refuses_a_box_that_expects_gpus_and_proves_none() -> None:
    collector = PlainTdxCollector(
        BoxKeys.generate(),
        TsmQuoter("/tsm/report", FakeConfigfs()),
        lambda nonce: [],
        gpu_runner=no_gpus,
    )
    nonce = signing.to_text(os.urandom(32))

    with pytest.raises(AttestError, match="gpu_evidence_unavailable"):
        await collector.collect(nonce, time.time_ns() // 1_000_000 + 60_000, None)


async def test_plain_collector_refuses_a_reused_challenge() -> None:
    collector = PlainTdxCollector(
        BoxKeys.generate(),
        TsmQuoter("/tsm/report", FakeConfigfs()),
        lambda nonce: [],
        gpu_runner=no_gpus,
        expect_gpus=False,
    )
    nonce = signing.to_text(os.urandom(32))
    expires = time.time_ns() // 1_000_000 + 60_000
    await collector.collect(nonce, expires, None)

    with pytest.raises(AttestError, match="challenge_reused"):
        await collector.collect(nonce, expires, None)


async def test_plain_collector_has_no_measurement_register_for_weights() -> None:
    collector = PlainTdxCollector(
        BoxKeys.generate(),
        TsmQuoter("/tsm/report", FakeConfigfs()),
        lambda nonce: [],
        gpu_runner=no_gpus,
        expect_gpus=False,
    )

    with pytest.raises(AttestError, match="emit_event_unavailable"):
        await collector.measure_weights("mr-1", "ab" * 32)


@pytest.mark.parametrize(
    ("has_socket", "has_tsm", "mode"),
    [(True, True, "dstack"), (True, False, "dstack"), (False, True, "tsm")],
)
def test_auto_picks_the_path_from_what_the_host_mounted(
    tmp_path: Path, has_socket: bool, has_tsm: bool, mode: str
) -> None:
    socket, tsm = tmp_path / "dstack.sock", tmp_path / "tsm"
    if has_socket:
        socket.touch()
    if has_tsm:
        tsm.mkdir()

    assert resolve_tee_mode("auto", str(socket), (str(tsm),)) == mode


def test_auto_with_neither_mount_says_the_two_lines(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"/var/run/dstack.sock.*/run/tsm-report"):
        resolve_tee_mode("auto", str(tmp_path / "none.sock"), (str(tmp_path / "none"),))


@pytest.mark.parametrize("mode", ["dstack", "tsm", "fake", "operator"])
def test_an_explicit_mode_is_kept(tmp_path: Path, mode: str) -> None:
    assert resolve_tee_mode(mode, str(tmp_path / "x"), (str(tmp_path / "y"),)) == mode


def test_the_quote_path_outside_sys_comes_first(tmp_path: Path) -> None:
    """Docker's AppArmor profile refuses writes under /sys in a container (seen on a GCP TDX
    guest, 13 Dec), so the mount at /run/tsm-report is the one that works without unconfining."""
    run_path, sys_path = tmp_path / "run-tsm", tmp_path / "sys-tsm"
    run_path.mkdir()
    sys_path.mkdir()

    assert find_tsm_root((str(run_path), str(sys_path))) == str(run_path)


def test_the_sys_quote_path_is_still_found(tmp_path: Path) -> None:
    sys_path = tmp_path / "sys-tsm"
    sys_path.mkdir()

    assert find_tsm_root((str(tmp_path / "none"), str(sys_path))) == str(sys_path)


def test_no_quote_path_is_none(tmp_path: Path) -> None:
    assert find_tsm_root((str(tmp_path / "none"),)) is None


def test_the_run_path_is_the_default_first_choice() -> None:
    assert TSM_ROOTS[0] == "/run/tsm-report"
