import json
from typing import Any

import httpx
import msgpack
import pytest

from trishool_miner.agent.attest.collector import _cpu_evidence, _split_gpus
from trishool_miner.agent.attest.dstack import AttestError, DstackClient

RD = bytes(range(64))
QUOTE = bytes([7]) * 600
CONFIG = {"os_image_hash": "ab", "cpu_count": 4}


def attestation(kind: str = "gcp-tdx", rd: bytes = RD, config: str | None = None) -> bytes:
    data: dict[str, Any] = {
        "quote": list(QUOTE),
        "event_log": [
            {
                "imr": 3,
                "event_type": 134217729,
                "digest": b"\x01" * 48,
                "event": "compose-hash",
                "event_payload": b"\xaa\xbb",
            }
        ],
    }
    if kind == "gcp-tdx":
        data["tpm_quote"] = {
            "message": b"\x01\x02",
            "signature": list(b"\x03\x04"),
            "pcr_values": [],
            "ak_cert": b"\x05",
        }
    obj = {
        "version": 1,
        "platform": {"kind": kind, "data": data},
        "stack": {
            "kind": "dstack",
            "data": {
                "report_data": list(rd),
                "runtime_events": [{"event": "e", "payload": "AAAA"}],
                "config": json.dumps(CONFIG) if config is None else config,
            },
        },
    }
    return msgpack.packb(obj)  # type: ignore[no-any-return]


def cpu(raw: bytes, rd: bytes = RD):  # type: ignore[no-untyped-def]
    return _cpu_evidence({"attestation": raw.hex()}, rd)


def test_v1_gcp_tdx() -> None:
    raw = attestation("gcp-tdx")
    ev = cpu(raw)
    assert ev.quote == QUOTE.hex()
    assert ev.raw == {
        "format": "dstack-attestation-v1",
        "attestation": raw.hex(),
        "platform_kind": "gcp-tdx",
    }
    assert ev.tpm is not None
    assert ev.tpm["message"] == "0102" and ev.tpm["signature"] == "0304"
    assert ev.tpm["ak_cert"] == "05"
    assert ev.vm_config == CONFIG
    assert isinstance(ev.event_log, list)
    assert ev.event_log[0]["digest"] == "01" * 48
    assert ev.event_log[0]["event_payload"] == "aabb"


def test_v1_tdx_plain_and_non_json_config() -> None:
    raw = attestation("tdx", config="not json")
    ev = cpu(raw)
    assert ev.quote == QUOTE.hex()
    assert ev.tpm is None and ev.vm_config is None
    assert ev.raw is not None and ev.raw["attestation"] == raw.hex()


def test_v1_base64_attestation() -> None:
    import base64

    raw = attestation("tdx")
    ev = _cpu_evidence({"attestation": base64.b64encode(raw).decode()}, RD)
    assert ev.quote == QUOTE.hex()


def test_report_data_mismatch() -> None:
    with pytest.raises(AttestError) as e:
        cpu(attestation(), rd=bytes(64))
    assert e.value.code == "report_data_mismatch"


@pytest.mark.parametrize(
    "raw",
    [
        b"\xc1garbage",
        b"\x00" + attestation(),
        attestation() + b"\x00",
        msgpack.packb([1, 2]),
        msgpack.packb({"version": 2, "platform": {}, "stack": {}}),
        attestation("nitro-enclave"),
        attestation("sev-snp"),
    ],
)
def test_bad_attestation(raw: bytes) -> None:
    with pytest.raises(AttestError) as e:
        cpu(raw)
    assert e.value.code == "dstack_bad_response"


def test_legacy_shape_unchanged() -> None:
    resp = {"quote": "aa", "event_log": "[]", "vm_config": {"x": 1}}
    ev = _cpu_evidence(resp, RD)
    assert ev.quote == "aa" and ev.raw == resp and ev.vm_config == {"x": 1}


def test_split_gpus_bundles() -> None:
    nv = json.dumps({"k": 1}).encode()
    gpus = _split_gpus(
        {
            "bundles": [
                {"vendor": "nvidia", "format": "f", "evidence": nv.hex()},
                {"vendor": "nvidia", "format": "f", "evidence": "ff00"},
            ]
        }
    )
    assert [g.index for g in gpus] == [0, 1]
    assert gpus[0].evidence == {
        "vendor": "nvidia",
        "format": "f",
        "evidence_json": {"k": 1},
    }
    assert gpus[1].evidence == {"vendor": "nvidia", "format": "f"}
    assert "evidence_hex" not in gpus[0].evidence and "evidence_hex" not in gpus[1].evidence


async def test_client_v1_attest_and_gpu_paths() -> None:
    paths: list[str] = []

    def h(req: httpx.Request) -> httpx.Response:
        paths.append(req.url.path)
        return httpx.Response(200, json={"attestation": "00"})

    c = DstackClient(transport=httpx.MockTransport(h))
    await c.attest(bytes(64))
    await c.attest_gpu(bytes(32))
    assert paths == ["/v1/Attest", "/v1/AttestGpu"]


async def test_gpu_404_fallback_and_501() -> None:
    paths: list[str] = []

    def h(req: httpx.Request) -> httpx.Response:
        paths.append(req.url.path)
        if req.url.path == "/v1/AttestGpu":
            return httpx.Response(404, text="Service not found")
        return httpx.Response(200, json={"evidence_list": []})

    c = DstackClient(transport=httpx.MockTransport(h))
    assert await c.attest_gpu(bytes(32)) == {"evidence_list": []}
    assert paths == ["/v1/AttestGpu", "/AttestGpu"]

    c501 = DstackClient(transport=httpx.MockTransport(lambda r: httpx.Response(501)))
    with pytest.raises(AttestError) as e:
        await c501.attest_gpu(bytes(32))
    assert e.value.code == "gpu_attestation_unavailable"
