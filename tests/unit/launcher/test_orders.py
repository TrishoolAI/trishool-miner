"""The launcher's check of a signed order: our admin key, this launcher, fresh, a higher seq,
and exactly the fields its kind allows. Every refusal first (security path)."""

import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.launcher.orders import MAX_TTL_MS, OrderError, check_order, make_order
from trishool_miner.protocol import signing

NOW_MS = 1_797_000_000_000
LAUNCHER_ID = "launcher-a"
IMAGE = "registry.example/trishool-engine@sha256:" + "a" * 64
ADMIN = signing.private_key_from_bytes(bytes(range(32)))
OTHER = signing.private_key_from_bytes(bytes(range(1, 33)))
ADMIN_PUBLIC = signing.public_key_text(ADMIN)


def order(**fields: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "kind": "engine_release",
        "seq": 5,
        "to": LAUNCHER_ID,
        "expires_at": NOW_MS + 60_000,
        "release_id": "c14s",
        "image": IMAGE,
    }
    body.update(fields)
    return make_order(ADMIN, {key: value for key, value in body.items() if value is not None})


def check(signed: dict[str, Any], last_seq: int = 4) -> dict[str, Any]:
    return check_order(signed, (ADMIN_PUBLIC,), LAUNCHER_ID, last_seq=last_seq, now_ms=NOW_MS)


def refusal(signed: dict[str, Any], last_seq: int = 4) -> str:
    with pytest.raises(OrderError) as caught:
        check(signed, last_seq)
    return caught.value.code


def test_refuses_an_order_signed_by_another_key() -> None:
    signed = make_order(OTHER, {k: v for k, v in order().items() if k != "sig"})

    assert refusal(signed) == "bad_signature"


def test_refuses_an_order_whose_body_changed_after_signing() -> None:
    signed = order() | {"release_id": "other"}

    assert refusal(signed) == "bad_signature"


def test_refuses_an_order_with_no_signature() -> None:
    signed = order()
    del signed["sig"]

    assert refusal(signed) == "bad_signature"


def test_refuses_an_order_for_another_launcher() -> None:
    assert refusal(order(to="launcher-b")) == "not_this_launcher"


def test_refuses_an_expired_order() -> None:
    assert refusal(order(expires_at=NOW_MS - 1)) == "expired"


def test_refuses_an_order_that_expires_too_far_ahead() -> None:
    assert refusal(order(expires_at=NOW_MS + 16 * 60_000)) == "expired"


@pytest.mark.parametrize("seq", [3, 4])
def test_refuses_a_replayed_or_older_seq(seq: int) -> None:
    assert refusal(order(seq=seq), last_seq=4) == "replay"


def test_refuses_an_image_not_pinned_by_digest() -> None:
    assert refusal(order(image="registry.example/trishool-engine:latest")) == "bad_order"


def test_refuses_an_unknown_kind() -> None:
    assert refusal(order(kind="run_shell", release_id=None, image=None)) == "bad_order"


@pytest.mark.parametrize(
    "fields",
    [
        {"extra": 1},
        {"release_id": None},
        {"seq": "5"},
        {"seq": 0},
        {"ready_timeout_s": 5},
        {"release_id": "x" * 65},
    ],
)
def test_refuses_fields_the_kind_does_not_allow(fields: dict[str, Any]) -> None:
    assert refusal(order(**fields)) == "bad_order"


def test_refuses_engine_fields_on_a_training_order() -> None:
    assert refusal(order(kind="training_open")) == "bad_order"


def test_accepts_a_fresh_engine_release() -> None:
    checked = check(order(ready_timeout_s=900))

    assert checked == {
        "kind": "engine_release",
        "seq": 5,
        "to": LAUNCHER_ID,
        "expires_at": NOW_MS + 60_000,
        "release_id": "c14s",
        "image": IMAGE,
        "ready_timeout_s": 900,
    }


@pytest.mark.parametrize("kind", ["engine_restart", "training_open", "training_close"])
def test_accepts_the_kinds_with_no_arguments(kind: str) -> None:
    checked = check(order(kind=kind, release_id=None, image=None))

    assert checked["kind"] == kind


def test_the_tool_signs_an_order_the_launcher_accepts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from trishool_miner.launcher import tool

    key_file = tmp_path / "order.key"
    tool.main(["keygen", "--out", str(key_file)])
    public = capsys.readouterr().out.strip()
    tool.main(
        [
            "sign",
            "--key",
            str(key_file),
            "--kind",
            "training_open",
            "--seq",
            "9",
            "--to",
            LAUNCHER_ID,
        ]
    )
    signed = json.loads(capsys.readouterr().out)

    checked = check_order(
        signed, (public,), LAUNCHER_ID, last_seq=0, now_ms=signed["expires_at"] - 1
    )

    assert checked["kind"] == "training_open"
    assert oct(key_file.stat().st_mode & 0o777) == "0o600"


@pytest.mark.parametrize("ttl_s", [0, MAX_TTL_MS // 1000 + 1, 1800])
def test_the_tool_refuses_a_ttl_the_launcher_would_refuse(
    ttl_s: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from trishool_miner.launcher import tool

    key_file = tmp_path / "order.key"
    tool.main(["keygen", "--out", str(key_file)])
    capsys.readouterr()
    sign = ["sign", "--key", str(key_file), "--kind", "training_open", "--seq", "1"]

    with pytest.raises(SystemExit) as stopped:
        tool.main([*sign, "--to", LAUNCHER_ID, "--ttl-s", str(ttl_s)])

    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--ttl-s must be 1 to 900 seconds" in captured.err
