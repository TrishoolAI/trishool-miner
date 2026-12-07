from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import pytest

from devplatform import tdx
from devplatform.tdx import DSTACK_RUNTIME_EVENT_TYPE as RT
from tests.unit.devplatform.test_admission import _evidence, _verify, tdx_quote
from trishool_miner.agent.attest.fake import FakeDstack

COMPOSE = hashlib.sha256(b"app-compose.json").digest()


def runtime_event(name: str, payload: bytes, version: int = 1) -> dict[str, Any]:
    if version == 1:
        pre = RT.to_bytes(4, "little") + b":" + name.encode() + b":" + payload
    else:
        obj = {"name": name, "payload": payload.hex(), "type": RT}
        pre = json.dumps(obj, separators=(",", ":")).encode()
    ev: dict[str, Any] = {
        "imr": 3,
        "event_type": RT,
        "digest": hashlib.sha384(pre).hexdigest(),
        "event": name,
        "event_payload": payload.hex(),
    }
    if version == 2:
        ev.update(version=2, preimage=pre.hex())
    return ev


def gpu_attestation_event() -> dict[str, Any]:
    """dstack's boot-time event: sha256 of the record FakeDstack returns as boot evidence."""
    record = bytes.fromhex(FakeDstack().boot_gpu_bundle()["evidence"])
    payload = {"version": 3, "devices": 2, "evidence_sha256": hashlib.sha256(record).hexdigest()}
    return runtime_event("gpu-attestation", json.dumps(payload).encode())


def events() -> list[dict[str, Any]]:
    return [
        runtime_event("app-id", b"\x11" * 20),
        runtime_event("compose-hash", COMPOSE, version=2),
        runtime_event("instance-id", b"\x22" * 20),
        runtime_event("os-image-hash", b"\x33" * 32),
        gpu_attestation_event(),
        runtime_event("key-provider", json.dumps({"name": "none"}).encode()),
        runtime_event("system-ready", b""),
    ]


def replay(evs: list[dict[str, Any]]) -> bytes:
    rtmr = bytes(48)
    for e in evs:
        rtmr = hashlib.sha384(rtmr + bytes.fromhex(e["digest"])).digest()
    return rtmr


class MeasuredDstack(FakeDstack):
    def __init__(self, evs: list[dict[str, Any]], version: int = 4) -> None:
        super().__init__()
        self.evs, self.version = evs, version

    async def attest(self, report_data64: bytes) -> dict[str, Any]:
        quote = bytearray(tdx_quote(report_data64, self.version))
        body = 48 + (6 if self.version == 5 else 0)
        quote[body + 136 : body + 184] = b"\xaa" * 48
        quote[body + 472 : body + 520] = replay(self.evs)
        return {
            "quote": bytes(quote).hex(),
            "event_log": self.evs,
            "boottime_gpu_evidence": [self.boot_gpu_bundle()],
        }


@pytest.mark.parametrize("version", [4, 5])
def test_quote_registers(version: int) -> None:
    quote = bytearray(tdx_quote(bytes(64), version))
    body = 48 + (6 if version == 5 else 0)
    for i in range(4):
        quote[body + 328 + 48 * i : body + 376 + 48 * i] = bytes([i + 1]) * 48
    quote[body + 136 : body + 184] = b"\x09" * 48
    assert tdx.quote_rtmrs(bytes(quote)) == [bytes([i + 1]) * 48 for i in range(4)]
    assert tdx.quote_mrtd(bytes(quote)) == b"\x09" * 48
    with pytest.raises(ValueError):
        tdx.quote_rtmrs(bytes(quote)[:200])


def test_v2_preimage_matches_dstack_canonical_json() -> None:
    ev = runtime_event("compose-hash", b"\xab\xcd", version=2)
    assert bytes.fromhex(ev["preimage"]) == (
        b'{"name":"compose-hash","payload":"abcd","type":134217729}'
    )
    assert tdx.event_preimage({k: v for k, v in ev.items() if k != "preimage"}) == bytes.fromhex(
        ev["preimage"]
    )


def test_event_digest_and_replay() -> None:
    evs = events()
    assert all(tdx.event_digest_ok(e) for e in evs)
    assert tdx.replay_rtmr(evs) == replay(evs)
    assert tdx.replay_rtmr([{**e, "imr": 1} for e in evs]) == bytes(48)
    assert tdx.runtime_measurements(evs)["compose-hash"] == COMPOSE.hex()
    bad = copy.deepcopy(evs[0])
    bad["event_payload"] = "00"
    assert not tdx.event_digest_ok(bad)
    v2 = copy.deepcopy(evs[1])
    v2["preimage"] = "00"
    assert not tdx.event_digest_ok(v2)


async def test_measured_quote_accepted_and_recorded() -> None:
    ev, ch, keys, _ = await _evidence(MeasuredDstack(events()))
    v = _verify(ev, ch, keys, allow_fake_quotes=False)
    assert v.ok and v.measurements is not None
    assert v.measurements["compose_hash"] == COMPOSE.hex()
    assert v.measurements["rtmr3_verified"] is True
    assert v.measurements["mrtd"] == "aa" * 48
    assert v.measurements["app_id"] == "11" * 20
    assert v.measurements["key_provider"] == '{"name": "none"}'
    assert v.measurements["os_image_hash"] == "33" * 32


async def test_tampered_payload_refused() -> None:
    ev, ch, keys, _ = await _evidence(MeasuredDstack(events()))
    assert isinstance(ev.cpu.event_log, list)
    ev.cpu.event_log[0]["event_payload"] = "ff" * 20
    assert _verify(ev, ch, keys, allow_fake_quotes=False).failed_check == "event_digest_mismatch"


async def test_tampered_digest_chain_refused() -> None:
    ev, ch, keys, _ = await _evidence(MeasuredDstack(events()))
    assert isinstance(ev.cpu.event_log, list)
    ev.cpu.event_log.pop(0)
    assert _verify(ev, ch, keys, allow_fake_quotes=False).failed_check == "rtmr3_mismatch"


async def test_compose_hash_allow_list() -> None:
    ev, ch, keys, _ = await _evidence(MeasuredDstack(events()))
    other = ["00" * 32]
    v = _verify(ev, ch, keys, allow_fake_quotes=False, expected_compose_hashes=other)
    assert v.failed_check == "compose_hash_not_allowed"
    allowed = [COMPOSE.hex().upper(), *other]
    assert _verify(ev, ch, keys, allow_fake_quotes=False, expected_compose_hashes=allowed).ok


async def test_fake_quote_skips_measurement_checks() -> None:
    ev, ch, keys, _ = await _evidence(FakeDstack())
    v = _verify(ev, ch, keys, expected_compose_hashes=["00" * 32])
    assert v.ok and v.measurements is None


async def test_a_boot_gpu_record_that_is_not_the_measured_one_is_refused() -> None:
    evs = events()
    evs[4] = runtime_event("gpu-attestation", json.dumps({"evidence_sha256": "00" * 32}).encode())
    ev, ch, keys, _ = await _evidence(MeasuredDstack(evs))

    v = _verify(ev, ch, keys, allow_fake_quotes=False, expected_compose_hashes=[COMPOSE.hex()])

    assert (v.failed_check, v.reason) == ("gpu_evidence", "not_measured")
