"""The draft H100 release stays closed, and an allowed copy matches the captured quote."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.bootstrap import release_check
from trishool_miner.bootstrap.release_check import check_box_release

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests" / "fixtures" / "bootstrap" / "dev-h100-boot.json"
RELEASE = ROOT / "image" / "releases" / "r1.json"
RT = release_check.DSTACK_RUNTIME_EVENT_TYPE


def _captured() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _evidence() -> dict[str, Any]:
    captured = _captured()
    return {
        "quote": captured["quote_hex"],
        "event_log": captured["event_log"],
        "os_image_hash": captured["os_image_hash"],
        "vm_size": captured["vm_size"],
        "compose_hash": "00" * 32,
    }


def _allow(monkeypatch: pytest.MonkeyPatch) -> None:
    record = json.loads(RELEASE.read_text(encoding="utf-8"))
    record["status"] = "allowed"
    monkeypatch.setattr(release_check, "_load_release", lambda: record)


def _digest(name: str, payload_hex: str) -> str:
    preimage = RT.to_bytes(4, "little") + b":" + name.encode() + b":" + bytes.fromhex(payload_hex)
    return hashlib.sha384(preimage).hexdigest()


def _with_rtmr3(quote_hex: str, events: list[dict[str, Any]]) -> str:
    register = bytes(release_check.RTMR_LEN)
    for event in events:
        if event.get("imr") == 3:
            register = hashlib.sha384(register + bytes.fromhex(event["digest"])).digest()
    raw = bytearray(bytes.fromhex(quote_hex))
    start = release_check.QUOTE_HEADER_LEN + release_check.RTMR_OFFSET + 3 * release_check.RTMR_LEN
    raw[start : start + release_check.RTMR_LEN] = register
    return raw.hex()


def test_shipped_record_is_draft_and_refuses_the_captured_quote() -> None:
    record = json.loads(RELEASE.read_text(encoding="utf-8"))
    assert record["status"] == "draft"
    assert set(record["profiles"]) == {"dev-h100x1"}
    assert "h200" not in json.dumps(record).lower()
    assert check_box_release(_evidence(), "dev-h100x1") == "release_not_allowed"


def test_allowed_fixture_matches_the_captured_quote(monkeypatch: pytest.MonkeyPatch) -> None:
    _allow(monkeypatch)
    assert check_box_release(_evidence(), "dev-h100x1") == "ok"
    assert check_box_release(_evidence(), "dev-h200x8") == "release_not_allowed"


def test_changed_compose_hash_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _allow(monkeypatch)
    evidence = _evidence()
    events = copy.deepcopy(evidence["event_log"])
    for event in events:
        if event.get("event") == "compose-hash":
            event["event_payload"] = "ab" * 32
            event["digest"] = _digest("compose-hash", event["event_payload"])
    evidence["event_log"] = events
    evidence["quote"] = _with_rtmr3(evidence["quote"], events)
    assert check_box_release(evidence, "dev-h100x1") == "compose_hash"


def test_tampered_event_log_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _allow(monkeypatch)
    evidence = _evidence()
    events = copy.deepcopy(evidence["event_log"])
    events.pop()
    evidence["event_log"] = events
    assert check_box_release(evidence, "dev-h100x1") == "compose_hash"


def test_different_os_hash_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _allow(monkeypatch)
    evidence = _evidence()
    evidence["os_image_hash"] = "11" * 32
    assert check_box_release(evidence, "dev-h100x1") == "os_image"


def test_different_recorded_size_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _allow(monkeypatch)
    evidence = _evidence()
    evidence["vm_size"] = {**evidence["vm_size"], "vcpus": 24, "memory_mb": 204800}
    assert check_box_release(evidence, "dev-h100x1") == "measurements"
