from typing import Any

import pytest
from pydantic import ValidationError

from trishool_miner.protocol import messages as m

CHALLENGE: dict[str, Any] = {
    "challenge_id": "c1",
    "challenge": "A" * 43,
    "expires_at": 1_000,
    "purpose": "admission",
    "server_id": None,
    "model_release_id": None,
    "miner_key_id": "ed25519:x",
    "hotkey": "5H",
}

EXAMPLES: dict[str, dict[str, Any]] = {
    "hello": {
        "miner_key": "mk",
        "box_release_id": "b1",
        "patch_id": None,
        "declared_profile": "dev-h100x1",
        "session_pubkey": "AAAA",
        "kex_pubkey": "BBBB",
        "agent_version": "0.1.0",
        "server_id_hint": None,
        "conn_id": "CCCC",
        "host_key": "ssh-ed25519 AAAA",
    },
    "challenge": CHALLENGE,
    "evidence": {
        "challenge_id": "c1",
        "purpose": "admission",
        "report_data": "00" * 32,
        "session_pubkey": "AAAA",
        "kex_pubkey": "BBBB",
        "miner_key_id": "ed25519:x",
        "hotkey": "5H",
        "server_id": None,
        "model_release_id": None,
        "cpu": {"quote": "ab", "event_log": [], "vm_config": None, "tpm": None, "raw": {"x": 1}},
        "gpus": [{"index": 0, "evidence": {"cert": "x"}}],
        "gpu_raw": None,
        "gpu_inventory": [
            {"index": 0, "name": "H100", "uuid": "GPU-1", "memory_mib": 81559, "cc_mode": "on"}
        ],
        "weight_hashes": {"manifest_hash": None, "files": {"a.safetensors": "ff"}},
        "served_model": None,
        "break_glass": False,
    },
    "admitted": {
        "server_id": "s",
        "state": "live",
        "attestation_id": "a",
        "recheck_after_s": 600,
        "hotkey": "5H",
        "miner_key_id": "k",
    },
    "refused": {"failed_check": "cpu_proof", "reason": "bad quote"},
    "load_model": {
        "model_release_id": "r1",
        "manifest": {
            "model_release_id": "r1",
            "files": [{"path": "w.bin", "size": 10, "sha256": "ab", "chunks": 1}],
            "chunk_size": 67108864,
            "ciphertext_base_url": "https://x/y",
            "engine_settings": {"max_model_len": 4096},
        },
        "manifest_sig": "CCCC",
        "challenge": {**CHALLENGE, "purpose": "load_model"},
    },
    "weights_key": {
        "model_release_id": "r1",
        "wrapped_key": {"epk": "A", "nonce": "B", "ct": "C"},
    },
    "drain": {"reason": "upgrade"},
    "restart_engine": {"reason": "stuck"},
    "recheck": {**CHALLENGE, "purpose": "recheck"},
    "heartbeat": {
        "state": "live",
        "load": {"in_flight": 1, "queue": 0},
        "engine": {"ready": True, "model_release_id": "r1"},
        "gpu_health": [
            {
                "index": 0,
                "xid_errors": 0,
                "ecc_errors": 0,
                "throttle_reasons": [],
                "temp_c": 50.5,
                "power_w": 300.0,
                "mem_used_mib": 100,
            }
        ],
        "beat": 7,
    },
    "request": {
        "request_id": "q1",
        "model": "llama",
        "params": {"temperature": 0},
        "messages": [{"role": "user", "content": "hi"}],
        "tier": "blue",
        "client_nonce": None,
        "received_at": None,
    },
    "chunk": {"request_id": "q1", "index": 0, "data": {"choices": []}},
    "done": {"request_id": "q1", "receipt": {"v": "x"}, "usage": {"output": 1}},
    "error": {"request_id": None, "code": "engine_down", "message": "engine unavailable"},
    "ssh_open": {"session_id": "s1", "cert_hint": None},
    "ssh_data": {"session_id": "s1", "data": "AAAA"},
    "ssh_close": {"session_id": "s1", "reason": None},
    "ssh_recording": {"session_id": "s1", "part": 0, "final": False, "data": "AAAA"},
    "status": {"state": "downloading", "step": "weights", "detail": None, "error_code": None},
}

INVALID: dict[str, dict[str, Any]] = {
    "hello": {"miner_key": "mk"},
    "challenge": {**CHALLENGE, "purpose": "bogus"},
    "evidence": {**EXAMPLES["evidence"], "gpus": "nope"},
    "admitted": {"server_id": "s"},
    "refused": {"failed_check": "x"},
    "load_model": {**EXAMPLES["load_model"], "manifest_sig": 5},
    "weights_key": {"model_release_id": "r1", "wrapped_key": {"epk": "A"}},
    "drain": {"reason": "x", "deadline_s": "soon"},
    "restart_engine": {},
    "recheck": {**CHALLENGE, "purpose": "admission"},
    "heartbeat": {**EXAMPLES["heartbeat"], "beat": "x"},
    "request": {**EXAMPLES["request"], "tier": "green"},
    "chunk": {"request_id": "q1", "index": "a", "data": {}},
    "done": {"request_id": "q1"},
    "error": {"code": "x"},
    "ssh_open": {},
    "ssh_data": {"session_id": "s1"},
    "ssh_close": {"reason": "x"},
    "ssh_recording": {"session_id": "s1", "part": 0},
    "status": {"step": "x"},
}


def test_examples_cover_all_types() -> None:
    assert set(EXAMPLES) == set(m.MODELS) == set(INVALID)
    assert set(m.MODELS) == m.BOX_TO_PLATFORM | m.PLATFORM_TO_BOX
    assert {"ssh_data", "ssh_close"} <= m.BOX_TO_PLATFORM & m.PLATFORM_TO_BOX
    assert "ssh_open" not in m.BOX_TO_PLATFORM


@pytest.mark.parametrize("typ", sorted(EXAMPLES))
def test_valid_roundtrip(typ: str) -> None:
    model = m.parse_body(typ, EXAMPLES[typ])
    dumped = m.dump_body(model)
    assert m.dump_body(m.parse_body(typ, dumped)) == dumped


@pytest.mark.parametrize("typ", sorted(INVALID))
def test_invalid_rejected(typ: str) -> None:
    with pytest.raises(ValidationError):
        m.parse_body(typ, INVALID[typ])


@pytest.mark.parametrize("typ", sorted(EXAMPLES))
def test_extra_fields_forbidden(typ: str) -> None:
    with pytest.raises(ValidationError):
        m.parse_body(typ, {**EXAMPLES[typ], "surprise": 1})


def test_defaults_and_unknown_type() -> None:
    assert m.parse_body("drain", {"reason": "x"}).model_dump()["deadline_s"] == 900
    with pytest.raises(KeyError):
        m.parse_body("nope", {})


def test_challenge_binding_fields_optional() -> None:
    base = {k: v for k, v in CHALLENGE.items() if k not in ("miner_key_id", "hotkey")}
    ch = m.Challenge.model_validate(base)
    assert ch.miner_key_id is None and ch.hotkey is None
    assert m.Challenge.model_validate(CHALLENGE).hotkey == "5H"
    assert m.Recheck.model_validate({**CHALLENGE, "purpose": "recheck"}).miner_key_id


def test_hello_requires_conn_id_and_host_key_optional() -> None:
    ex = dict(EXAMPLES["hello"])
    del ex["conn_id"]
    with pytest.raises(ValidationError):
        m.Hello.model_validate(ex)
    ex["conn_id"] = "x"
    del ex["host_key"]
    assert m.Hello.model_validate(ex).host_key is None
