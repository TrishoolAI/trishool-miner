import pytest

from trishool_miner.protocol import messages
from trishool_miner.protocol.errors import ProtocolError


def envelope(**overrides: object) -> dict:
    base = {
        "v": 1,
        "type": "heartbeat",
        "seq": 3,
        "body": {"in_flight": 0},
        "sig": "AA",
    }
    return base | overrides


def test_parses_a_known_message() -> None:
    parsed = messages.parse(messages.encode(envelope()), sender="box")

    assert parsed.type == "heartbeat"
    assert parsed.seq == 3


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (b"not json", "bad_frame"),
        (b"[1, 2]", "bad_frame"),
        (messages.encode(envelope(v=2)), "bad_version"),
        (messages.encode(envelope(type="shell")), "unknown_type"),
        (messages.encode(envelope(type="challenge")), "wrong_direction"),
        (messages.encode(envelope(type="weights_key")), "wrong_direction"),
        (messages.encode(envelope(seq=0)), "bad_field"),
        (messages.encode(envelope(seq="3")), "bad_field"),
        (messages.encode(envelope(body={})), "bad_field"),
        (messages.encode(envelope(body={"in_flight": 0, "extra": 1})), "bad_field"),
        (messages.encode(envelope(body={"in_flight": True})), "bad_field"),
        (messages.encode(envelope(body={"in_flight": 0.5})), "bad_field"),
        (messages.encode(envelope(body={"in_flight": -1})), "bad_field"),
        (messages.encode(envelope(sig=None)), "bad_field"),
        (messages.encode(envelope(extra=1)), "bad_field"),
    ],
)
def test_refuses_malformed_messages(raw: bytes, code: str) -> None:
    with pytest.raises(ProtocolError) as refused:
        messages.parse(raw, sender="box")

    assert refused.value.code == code


def test_refuses_a_float_hidden_inside_an_object() -> None:
    frame = envelope(type="evidence", body={"nonce": "n", "evidence": {"gpus": [{"temp": 0.5}]}})

    with pytest.raises(ProtocolError) as refused:
        messages.parse(messages.encode(frame), sender="box")

    assert refused.value.code == "bad_field"


def test_refuses_a_frame_over_the_size_limit() -> None:
    assert messages.MAX_FRAME_BYTES == 64 * 1024 * 1024
    raw = b" " * (messages.MAX_FRAME_BYTES + 1)

    with pytest.raises(ProtocolError) as refused:
        messages.parse(raw, sender="box")

    assert refused.value.code == "frame_too_large"


def test_size_check_accepts_exactly_64_mib_and_refuses_one_extra_byte(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One buffer. The exact limit passes the size check; one byte over is refused.

    `json.loads` is replaced so the exact-size frame is not decoded into a second copy.
    """
    raw = bytearray(messages.MAX_FRAME_BYTES + 1)
    with pytest.raises(ProtocolError) as refused:
        messages.parse(raw, sender="box")
    assert refused.value.code == "frame_too_large"

    del raw[-1]
    assert len(raw) == 64 * 1024 * 1024

    def stop_before_a_copy(*_args: object, **_kwargs: object) -> None:
        raise ValueError("past the size check")

    monkeypatch.setattr(messages.json, "loads", stop_before_a_copy)
    with pytest.raises(ProtocolError) as refused:
        messages.parse(raw, sender="box")
    assert refused.value.code == "bad_frame"


def test_canonical_bytes_ignore_key_order_and_the_signature() -> None:
    first = {"b": 1, "a": {"y": 2, "x": 1}, "sig": "one"}
    second = {"a": {"x": 1, "y": 2}, "b": 1, "sig": "two"}

    assert messages.canonical(first) == messages.canonical(second) == b'{"a":{"x":1,"y":2},"b":1}'


def test_canonical_json_keeps_text_unescaped_and_refuses_nan() -> None:
    assert messages.canonical_json({"k": "héllo ✓"}) == '{"k":"héllo ✓"}'.encode()
    with pytest.raises(ValueError):
        messages.canonical_json({"k": float("nan")})


def test_every_message_has_a_direction() -> None:
    assert {spec.sender for spec in messages.MESSAGES.values()} == {"box", "platform", "both"}


@pytest.mark.parametrize("sender", ["box", "platform"])
@pytest.mark.parametrize(
    ("message_type", "body"),
    [
        ("ssh_data", {"session_id": "s", "data": "AA"}),
        ("ssh_close", {"session_id": "s", "reason": "done"}),
    ],
)
def test_ssh_data_and_close_travel_both_ways(
    message_type: str, body: dict, sender: messages.Sender
) -> None:
    frame = envelope(type=message_type, body=body)

    assert messages.parse(messages.encode(frame), sender=sender).type == message_type


@pytest.mark.parametrize(
    ("message_type", "sender", "role"),
    [
        ("hello", "box", "session"),
        ("ssh_data", "box", "session"),
        ("challenge", "platform", "control"),
        ("admitted", "platform", "control"),
        ("refused", "platform", "control"),
        ("order", "platform", "control"),
        ("weights_key", "platform", "control"),
        ("request", "platform", "line"),
        ("e2e_request", "platform", "line"),
        ("cancel", "platform", "line"),
        ("attest", "platform", "line"),
        ("keys", "box", "session"),
        ("attest_result", "box", "session"),
        ("ssh_open", "platform", "line"),
        ("ssh_data", "platform", "line"),
        ("ssh_close", "platform", "line"),
    ],
)
def test_each_message_is_signed_by_its_key(
    message_type: str, sender: messages.Sender, role: str
) -> None:
    assert messages.signing_role(message_type, sender) == role


def test_routing_fields_are_optional_and_checked_when_present() -> None:
    assert messages.parse(messages.encode(envelope()), sender="box").body == {"in_flight": 0}
    full = envelope(
        body={
            "in_flight": 1,
            "kv_cache_pct": 100,
            "queued": 2,
            "gpu_errors": 0,
            "gpu_slowdown_ms": 15,
        }
    )
    assert messages.parse(messages.encode(full), sender="box").body["queued"] == 2
    report = envelope(
        type="cache_report",
        body={"held": ["ab" * 16], "dropped": []},
    )
    assert messages.parse(messages.encode(report), sender="box").type == "cache_report"
    engine = {
        "name": "vllm",
        "version": "0.34.0",
        "block_tokens": 16,
        "capacity_tokens": 1600,
        "cache_events": True,
    }
    status = envelope(
        type="status",
        body={
            "state": "active",
            "step": "engine_ready",
            "error_code": "",
            "detail": {"engine": engine},
        },
    )
    assert (
        messages.parse(messages.encode(status), sender="box").body["detail"]["engine"]["name"]
        == "vllm"
    )
    bad = [
        envelope(body={"in_flight": 1, "kv_cache_pct": 101}),
        envelope(body={"in_flight": 1, "kv_cache_pct": "100"}),
        envelope(type="cache_report", body={"held": ["ZZ"], "dropped": []}),
        envelope(type="cache_report", body={"held": ["ab" * 16] * 2001, "dropped": []}),
        envelope(
            type="status",
            body={
                "state": "active",
                "step": "",
                "error_code": "",
                "detail": {"engine": {**engine, "name": "other"}},
            },
        ),
    ]
    for frame in bad:
        with pytest.raises(ProtocolError) as refused:
            messages.parse(messages.encode(frame), sender="box")
        assert refused.value.code == "bad_field"


def test_without_floats_keeps_whole_numbers_and_spells_out_the_rest() -> None:
    value = {"a": [1.0, 2.5, {"b": 3}], "c": True, "d": None}

    assert messages.without_floats(value) == {"a": [1, "2.5", {"b": 3}], "c": True, "d": None}


def test_heartbeat_takes_the_settings_digest_and_feature_counts() -> None:
    """The settings digest and the feature counts."""
    body = {
        "in_flight": 0,
        "settings_digest": "0f" * 32,
        **dict.fromkeys(messages.FEATURE_FIELDS, 3),
    }

    messages.check_body("heartbeat", body)


@pytest.mark.parametrize(
    "extra",
    [
        {"settings_digest": "0F" * 32},
        {"settings_digest": "ab" * 31},
        {"settings_digest": "sha256:" + "ab" * 32},
        {"spec_accepted_tokens": -1},
        {"proofs_made": "1"},
    ],
)
def test_heartbeat_refuses_a_bad_digest_or_count(extra: dict) -> None:
    with pytest.raises(ProtocolError):
        messages.check_body("heartbeat", {"in_flight": 0, **extra})


def test_heartbeat_takes_the_update_step_and_download_bytes() -> None:
    """A box Draining or Updating names its step; downloading adds bytes done / total."""
    body = {"in_flight": 0, "step": "downloading", "bytes_done": 312, "bytes_total": 760}

    messages.check_body("heartbeat", body)


def test_heartbeat_takes_an_engine_start_s_memory_loaded_and_phase() -> None:
    body = {
        "in_flight": 0,
        "step": "engine_starting",
        "gpu_mem_loaded_bytes": 2**34,
        "engine_phase": "capturing_graphs",
    }

    messages.check_body("heartbeat", body)


@pytest.mark.parametrize(
    "extra",
    [{"engine_phase": "Loading model from /weights"}, {"gpu_mem_loaded_bytes": -1}],
)
def test_heartbeat_refuses_a_phase_off_the_list_or_negative_memory(extra: dict) -> None:
    with pytest.raises(ProtocolError):
        messages.check_body("heartbeat", {"in_flight": 0, "step": "engine_starting", **extra})


def test_heartbeat_takes_a_rehash_s_hashed_bytes() -> None:
    """Out-of-step N1: checking files on disk says how far the hash got."""
    body = {"in_flight": 0, "step": "checking_files", "bytes_hashed": 40, "bytes_to_hash": 90}

    messages.check_body("heartbeat", body)


@pytest.mark.parametrize(
    "extra",
    [
        {"step": "resting"},
        {"step": ""},
        {"bytes_done": -1},
        {"bytes_total": "760"},
        {"bytes_hashed": -1},
        {"bytes_to_hash": "760"},
    ],
)
def test_heartbeat_refuses_an_unknown_step_or_bad_bytes(extra: dict) -> None:
    with pytest.raises(ProtocolError):
        messages.check_body("heartbeat", {"in_flight": 0, **extra})


STATUS = {"state": "starting", "step": "downloading", "error_code": "", "detail": {}}


def test_a_status_may_name_the_gen_its_job_works_on() -> None:
    messages.check_body("status", {**STATUS, "job_gen": 5})


@pytest.mark.parametrize("bad", [-1, "5", 5.0, True])
def test_a_status_refuses_a_job_gen_that_is_not_a_whole_number_of_zero_or_more(bad: object) -> None:
    with pytest.raises(ProtocolError):
        messages.check_body("status", {**STATUS, "job_gen": bad})


@pytest.mark.parametrize("level", [0, 1, 2, 7])
def test_hello_takes_any_box_state_level(level: int) -> None:
    """Vectors rev 16: a level; any whole number >= 0 is valid on the wire (0 = no box state,
    a newer box may declare more). This box always sends its own level, 2."""
    messages._check_declared_box_state({"box_state": level})


@pytest.mark.parametrize("bad", [-1, True, "2", 2.0])
def test_hello_refuses_a_box_state_that_is_not_a_whole_number_of_zero_or_more(bad: object) -> None:
    with pytest.raises(ProtocolError):
        messages._check_declared_box_state({"box_state": bad})


# ---- binding 2 and the running engine's digest ---------------------------------------------


@pytest.mark.parametrize("digest", ["", "sha256:" + "a" * 64])
def test_a_status_names_the_running_engine_digest_or_none(digest: str) -> None:
    messages.check_body("status", {**STATUS, "engine_digest": digest})


@pytest.mark.parametrize("bad", ["sha256:" + "A" * 64, "a" * 64, "sha256:" + "a" * 63, 5])
def test_a_status_refuses_an_engine_digest_that_is_not_sha256(bad: object) -> None:
    with pytest.raises(ProtocolError):
        messages.check_body("status", {**STATUS, "engine_digest": bad})


@pytest.mark.parametrize("bad", [True, "2", 2.0])
def test_hello_refuses_a_binding_that_is_not_a_whole_number(bad: object) -> None:
    with pytest.raises(ProtocolError):
        messages._check_declared_box_state({"binding": bad})
