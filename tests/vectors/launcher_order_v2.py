"""Writes launcher_order_v2.json: every launcher order case both repos must agree on (training flow
v2). `python tests/vectors/launcher_order_v2.py` rewrites the file; a test checks the file is
what this writes. trishool-miner owns it; the platform keeps a byte-identical copy. The test keys
are derived from the public words below, so anyone can sign with them: trust none of them.
Needs only `cryptography`; imports neither repo's code."""

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

NOW = 1_798_080_000_000
HOUR = 3_600_000
DAY = 24 * HOUR
ME, OTHER = "launcher-1a2b3c4d5e6f7a8b", "launcher-ffffffffffffffff"
JOB, OTHER_JOB = "0190c0de-0000-7000-8000-000000000001", "0190c0de-0000-7000-8000-000000000002"
RP_ID, ORIGIN = "admin.example", "https://admin.example"
IMAGE = "registry.example/trishool/engine@sha256:" + "ab" * 32
UNLISTED = "registry.example/trishool/engine@sha256:" + "cd" * 32
RELEASE = "vllm-0.36.2-ts1"
P256_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551


def text(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def canonical(message: dict[str, Any]) -> bytes:
    unsigned = {key: value for key, value in message.items() if key != "sig"}
    return json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha(message: dict[str, Any]) -> bytes:
    return hashlib.sha256(canonical(message)).digest()


def ed_key(name: str) -> Ed25519PrivateKey:
    seed = hashlib.sha256(f"trishool launcher_order_v2 test key {name}".encode()).digest()
    return Ed25519PrivateKey.from_private_bytes(seed)


def ed_public(name: str) -> str:
    return text(ed_key(name).public_key().public_bytes_raw())


def ed_sign(name: str, message: dict[str, Any]) -> str:
    return text(ed_key(name).sign(canonical(message)))


def passkey(name: str) -> ec.EllipticCurvePrivateKey:
    seed = hashlib.sha256(f"trishool launcher_order_v2 test passkey {name}".encode()).digest()
    return ec.derive_private_key(int.from_bytes(seed, "big") % (P256_ORDER - 1) + 1, ec.SECP256R1())


def admin(name: str) -> dict[str, Any]:
    point = (
        passkey(name)
        .public_key()
        .public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    )
    return {
        "id": f"admin-{name}",
        "name": name,
        "alg": "ES256",
        "public_key": text(point),
        "rp_id": RP_ID,
        "origins": [ORIGIN],
    }


def assertion(name: str, signed: dict[str, Any], **changes: Any) -> dict[str, str]:
    """What a browser returns for `signed`; `changes` break one part of it."""
    client = {
        "type": changes.get("type", "webauthn.get"),
        "challenge": text(changes.get("challenge", sha(signed))),
        "origin": changes.get("origin", ORIGIN),
        **changes.get("frame", {"crossOrigin": False}),
    }
    client_data = json.dumps(client, separators=(",", ":")).encode()
    rp_hash = hashlib.sha256(changes.get("rp_id", RP_ID).encode()).digest()
    auth_data = rp_hash + bytes([changes.get("flags", 0x05)]) + bytes(4)
    signature = passkey(changes.get("signer", name)).sign(
        auth_data + hashlib.sha256(client_data).digest(),
        ec.ECDSA(hashes.SHA256(), deterministic_signing=True),
    )
    return {
        "authenticator_data": text(auth_data),
        "client_data_json": text(client_data),
        "signature": text(signature),
    }


def admin_list(
    version: int, names: list[str], previous: dict[str, Any] | None = None
) -> dict[str, Any]:
    prev_hash = "0" * 64 if previous is None else sha(unsigned_list(previous)).hex()
    return {
        "kind": "admin_list",
        "version": version,
        "prev_hash": prev_hash,
        "admins": [admin(name) for name in names],
    }


def unsigned_list(signed: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in signed.items() if key != "signed_by"}


def by_root(unsigned: dict[str, Any], key: str = "root") -> dict[str, Any]:
    return unsigned | {"signed_by": {"root": ed_sign(key, unsigned)}}


def by_admin(unsigned: dict[str, Any], name: str, **changes: Any) -> dict[str, Any]:
    signed = {"admin_id": f"admin-{name}", "webauthn": assertion(name, unsigned, **changes)}
    return unsigned | {"signed_by": signed}


def engine_list(version: int, images: list[str], key: str = "root") -> dict[str, Any]:
    engines = [{"release_id": RELEASE, "image": image} for image in images]
    unsigned = {"kind": "engine_list", "version": version, "engines": engines}
    return unsigned | {"sig": ed_sign(key, unsigned)}


CURRENT = by_root(admin_list(3, ["ann", "bob"]))
BOX = {
    "launcher_id": ME,
    "now_ms": NOW,
    "last_seq": 40,
    "root_keys": [ed_public("root")],
    "platform_keys": [ed_public("platform"), ed_public("platform-next")],
    "training": "closed",
    "admin_order_keys": [ed_public("admin-order")],
    "admin_list": CURRENT,
    "engine_list": engine_list(7, [IMAGE]),
    "ended_jobs": [],
    "ended_before": 0,
    "used_permits": [],
    "wipe_failed": None,
}


def training(**changes: Any) -> dict[str, Any]:
    return {
        "kind": "training_permit",
        "job_id": JOB,
        "to": ME,
        "owner": "Zoë",
        "not_after": NOW + DAY,
        "issued_at": NOW - 60_000,
        "admin_id": "admin-ann",
        "list_version": 3,
    } | changes


def engine(action: str = "release", **changes: Any) -> dict[str, Any]:
    named = {"release_id": RELEASE, "image": IMAGE} if action == "release" else {}
    return (
        {
            "kind": "engine_permit",
            "action": action,
            "to": ME,
            "not_after": NOW + HOUR - 60_000,
            "issued_at": NOW - 60_000,
            "admin_id": "admin-ann",
            "list_version": 3,
        }
        | named
        | changes
    )


def order(kind: str, **fields: Any) -> dict[str, Any]:
    return {"kind": kind, "seq": 41, "to": ME, "expires_at": NOW + 600_000} | fields


def envelope(
    unsigned: dict[str, Any],
    body: dict[str, Any] | None = None,
    webauthn: dict[str, str] | None = None,
    key: str = "platform",
) -> dict[str, Any]:
    if body is not None:
        unsigned = {"permit_hash": sha(body).hex()} | unsigned
    sent: dict[str, Any] = {"v": 2, "order": unsigned, "sig": ed_sign(key, unsigned)}
    if body is not None:
        sent["permit"] = {"body": body, "webauthn": webauthn or assertion("ann", body)}
    return sent


def open_with(body: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """A training_open whose permit is `body`, its passkey assertion broken by `changes`."""
    return envelope(order("training_open", job_id=JOB), body, assertion("ann", body, **changes))


def release_with(body: dict[str, Any], image: str = IMAGE, **fields: Any) -> dict[str, Any]:
    return envelope(order("engine_release", release_id=RELEASE, image=image, **fields), body)


def v1(kind: str, key: str = "admin-order", **fields: Any) -> dict[str, Any]:
    unsigned = order(kind, **fields)
    return unsigned | {"sig": ed_sign(key, unsigned)}


def new_list(signed: dict[str, Any]) -> dict[str, Any]:
    return envelope(order(signed["kind"], list=signed))


CASES: list[dict[str, Any]] = []


def case(name: str, expect: str, sent: dict[str, Any], **box: Any) -> None:
    CASES.append(
        {
            "name": name,
            "expect": expect,
            "box": box,
            "order": json.dumps(sent, separators=(",", ":"), ensure_ascii=False),
        }
    )


OPEN = open_with(training())
CLOSE = envelope(order("training_close", job_id=JOB, final=False))
ENDS_JOB = {"job_id": JOB, "final": True, "permit_issued_at": training()["issued_at"]}
FINAL_CLOSE = envelope(order("training_close", **ENDS_JOB))
WIPE = envelope(order("training_wipe"))
FAILED_WIPE = {"job_id": JOB, "scratch_files": 3}
NEXT = admin_list(4, ["ann", "bob", "cat"], CURRENT)
NO_KEYS = {"root_keys": [], "platform_keys": [], "admin_list": None, "engine_list": None}

# --- v1 orders: unchanged, except that a box with a root key runs only listed engines ---
case("v1 training_open is still obeyed", "ok", v1("training_open"))
case("v1 training_close is still obeyed", "ok", v1("training_close"), training="open")
case("v1 engine_restart is still obeyed", "ok", v1("engine_restart"))
case("v1 release of a listed engine", "ok", v1("engine_release", release_id=RELEASE, image=IMAGE))
case(
    "v1 release of any engine on a launcher with no root key pinned",
    "ok",
    v1("engine_release", release_id=RELEASE, image=UNLISTED),
    **NO_KEYS,
)
case(
    "v1 release of an unlisted engine",
    "engine_not_listed",
    v1("engine_release", release_id=RELEASE, image=UNLISTED),
)
case(
    "v1 release on a box with no engine list",
    "engine_list_missing",
    v1("engine_release", release_id=RELEASE, image=IMAGE),
    engine_list=None,
)
case("v1 signed by a key that is not pinned", "bad_signature", v1("training_open", key="stranger"))
case("v1 signed by the platform key", "bad_signature", v1("training_open", key="platform"))
case("v1 training_wipe: the platform alone sends it", "bad_order", v1("training_wipe"))
case("v1 with a seq already used", "replay", v1("training_open", seq=40))

# --- v2 orders obeyed ---
case("training_open", "ok", OPEN)
case(
    "training_open again for the same job, a day into its permit",
    "ok",
    open_with(training(issued_at=NOW - DAY, not_after=NOW + 6 * DAY)),
)
case("training_close, more opens to come", "ok", CLOSE, training="open")
case("training_close, final", "ok", FINAL_CLOSE, training="open")
case("training_close, final, when training is not open", "ok", FINAL_CLOSE)
case("training_close when training is not open", "training_not_open", CLOSE)
case("training_open when training is open", "training_open", OPEN, training="open")
case("training_wipe after a failed wipe", "ok", WIPE, wipe_failed=FAILED_WIPE)
case("training_wipe on a box that holds no failure", "ok", WIPE)
case("training_wipe when training is open", "training_open_now", WIPE, training="open")
case(
    "training_wipe signed by a stranger",
    "bad_signature",
    WIPE | {"sig": ed_sign("stranger", WIPE["order"])},
)
case("engine_release of a listed engine", "ok", release_with(engine()))
case("engine_release with a ready time", "ok", release_with(engine(), ready_timeout_s=900))
case("engine_restart", "ok", envelope(order("engine_restart"), engine("restart")))
case(
    "signed by the second pinned platform key (rotation)",
    "ok",
    envelope(order("training_open", job_id=JOB), training(), key="platform-next"),
)
case("a permit made under an older admin list", "ok", open_with(training(list_version=2)))
case("admin list, next version, signed by a listed admin", "ok", new_list(by_admin(NEXT, "ann")))
case("admin list, next version, signed by the root", "ok", new_list(by_root(NEXT)))
case(
    "admin list, the root jumps forward",
    "ok",
    new_list(by_root(admin_list(9, ["cat", "dan"], CURRENT))),
)
case(
    "admin list, the root leaves one admin",
    "ok",
    new_list(by_root(admin_list(4, ["ann"], CURRENT))),
)
case(
    "the first admin list, signed by the root",
    "ok",
    new_list(by_root(admin_list(1, ["ann", "bob"]))),
    admin_list=None,
)
case("a newer engine list", "ok", new_list(engine_list(8, [IMAGE, UNLISTED])))
case("the first engine list", "ok", new_list(engine_list(1, [IMAGE])), engine_list=None)

# --- the order itself ---
case("no v2 keys pinned", "v2_not_configured", OPEN, **NO_KEYS)
case(
    "platform keys pinned but no root key",
    "v2_not_configured",
    OPEN,
    root_keys=[],
    admin_list=None,
    engine_list=None,
)
case(
    "signed by a key that is not the platform's",
    "bad_signature",
    envelope(order("training_open", job_id=JOB), training(), key="stranger"),
)
case(
    "signed by an admin order key instead of the platform's",
    "bad_signature",
    envelope(order("training_close", **ENDS_JOB), key="admin-order"),
)
case(
    "changed after it was signed",
    "bad_signature",
    CLOSE | {"order": CLOSE["order"] | {"job_id": OTHER_JOB}},
)
case(
    "for another launcher",
    "not_this_launcher",
    envelope(order("training_close", job_id=JOB, final=False, to=OTHER)),
)
case(
    "past its end",
    "expired",
    envelope(order("training_close", job_id=JOB, final=False, expires_at=NOW - 1)),
)
case(
    "ends more than 15 minutes from now",
    "expired",
    envelope(order("training_close", job_id=JOB, final=False, expires_at=NOW + 15 * 60_000 + 1)),
)
case(
    "a seq already used, whichever version used it",
    "replay",
    envelope(order("training_close", job_id=JOB, final=False, seq=40)),
)
case("a field its kind does not allow", "bad_order", envelope(CLOSE["order"] | {"note": "x"}))
case("a field missing", "bad_order", envelope(order("training_close", job_id=JOB)))
case("an unknown kind", "bad_order", envelope(order("reboot")))
case(
    "the platform's signature alone never opens training",
    "bad_order",
    {key: value for key, value in OPEN.items() if key != "permit"},
)
case(
    "a permit alone never opens training",
    "bad_order",
    {key: value for key, value in OPEN.items() if key != "sig"},
)
case("a permit on a kind that takes none", "bad_order", CLOSE | {"permit": OPEN["permit"]})
case("training_wipe with a permit", "bad_order", WIPE | {"permit": OPEN["permit"]})
case("training_wipe that names a permit", "bad_order", envelope(order("training_wipe"), training()))
case("training_wipe that names a job", "bad_order", envelope(order("training_wipe", job_id=JOB)))

# --- the permit ---
case(
    "the permit is not the one the order names",
    "permit_mismatch",
    OPEN | {"permit": open_with(training(owner="bob"))["permit"]},
)
case("the permit is for another box", "permit_mismatch", open_with(training(to=OTHER)))
case("the permit is for another job", "permit_mismatch", open_with(training(job_id=OTHER_JOB)))
case(
    "the permit is for another engine image",
    "permit_mismatch",
    release_with(engine(image=UNLISTED)),
)
case(
    "the permit is for another engine release",
    "permit_mismatch",
    release_with(engine(release_id="vllm-other")),
)
case("a restart permit on an engine release", "permit_mismatch", release_with(engine("restart")))
case(
    "a training permit on an engine restart",
    "permit_mismatch",
    envelope(order("engine_restart"), training()),
)
case("the permit has ended", "permit_expired", open_with(training(not_after=NOW - 1)))
case(
    "the box's clock is 2 minutes behind the permit",
    "ok",
    open_with(training(issued_at=NOW + 120_000)),
)
case(
    "the permit starts more than 2 minutes from now",
    "permit_expired",
    open_with(training(issued_at=NOW + 120_001)),
)
case(
    "a training permit longer than 7 days",
    "permit_expired",
    open_with(training(issued_at=NOW - 1, not_after=NOW + 7 * DAY)),
)
case(
    "an engine permit longer than 60 minutes",
    "permit_expired",
    release_with(engine(issued_at=NOW - 1, not_after=NOW + HOUR)),
)
case("the box's admin list is behind", "admin_list_behind", open_with(training(list_version=4)))
case("the box has no admin list", "admin_list_behind", OPEN, admin_list=None)
case(
    "the admin was removed",
    "admin_unknown",
    OPEN,
    admin_list=by_root(admin_list(4, ["bob", "cat"], CURRENT)),
)
case(
    "the passkey signed something else",
    "permit_bad_challenge",
    open_with(training(), challenge=sha(training(owner="bob"))),
)
case(
    "a registration answer, not a signature",
    "permit_bad_challenge",
    open_with(training(), type="webauthn.create"),
)
case(
    "signed on another site",
    "permit_bad_origin",
    open_with(training(), origin="https://admin.example.evil"),
)
case(
    "signed for another passkey domain",
    "permit_bad_rp",
    open_with(training(), rp_id="evil.example"),
)
case(
    "signed inside another site's frame",
    "permit_bad_origin",
    open_with(training(), frame={"crossOrigin": True}),
)
case(
    "a browser that does not say whether it was in a frame",
    "ok",
    open_with(training(), frame={}),
)
case("no Touch ID or PIN", "permit_no_user_check", open_with(training(), flags=0x01))
case("nobody touched the key", "permit_no_user_check", open_with(training(), flags=0x04))
case(
    "signed by another admin's passkey",
    "permit_bad_signature",
    open_with(training(), signer="bob"),
)
case("the job has ended", "job_ended", OPEN, ended_jobs=[JOB])
case(
    "a permit as old as the last ended job's",
    "job_ended",
    OPEN,
    ended_before=training()["issued_at"],
)
case(
    "a permit newer than the last ended job's",
    "ok",
    OPEN,
    ended_before=training()["issued_at"] - 1,
)
case(
    "an engine permit used twice",
    "permit_used",
    release_with(engine()),
    used_permits=[sha(engine()).hex()],
)

# --- the engine list ---
case(
    "an engine that is not listed",
    "engine_not_listed",
    release_with(engine(image=UNLISTED), image=UNLISTED),
)
case("no engine list yet", "engine_list_missing", release_with(engine()), engine_list=None)
case(
    "an engine list not signed by the root",
    "engine_list_bad_signature",
    new_list(engine_list(8, [IMAGE], key="platform")),
)
case(
    "an engine list the box already has",
    "engine_list_bad_version",
    new_list(engine_list(7, [IMAGE])),
)

# --- the admin list ---
case(
    "an admin list not signed by the root",
    "admin_list_bad_signature",
    new_list(by_root(NEXT, key="platform")),
)
case(
    "an admin skips a version",
    "admin_list_bad_version",
    new_list(by_admin(admin_list(5, ["ann", "bob"], CURRENT), "ann")),
)
case(
    "the root goes back",
    "admin_list_bad_version",
    new_list(by_root(admin_list(2, ["ann", "bob"]))),
)
case(
    "an admin's list that follows another list",
    "admin_list_bad_prev_hash",
    new_list(by_admin(admin_list(4, ["ann", "bob"], by_root(admin_list(3, ["ann"]))), "ann")),
)
case(
    "an admin leaves only one admin",
    "admin_list_too_small",
    new_list(by_admin(admin_list(4, ["ann"], CURRENT), "ann")),
)
case(
    "an admin adds themselves",
    "admin_unknown",
    new_list(by_admin(admin_list(4, ["ann", "bob", "cat"], CURRENT), "cat")),
)
case(
    "a listed admin's signature is over another list",
    "permit_bad_challenge",
    new_list(by_admin(NEXT, "ann", challenge=sha(admin_list(4, ["ann", "bob"], CURRENT)))),
)
case(
    "a list naming a listed admin, signed by someone else's passkey",
    "permit_bad_signature",
    new_list(by_admin(NEXT, "ann", signer="cat")),
)

# --- misshapen ---
SIXTY_FIVE = engine_list(8, [f"{IMAGE[:-2]}{number:02x}" for number in range(65)])
case("65 engines", "bad_order", new_list(SIXTY_FIVE))
case(
    "17 admins",
    "bad_order",
    new_list(by_root(admin_list(4, [f"admin{number}" for number in range(17)], CURRENT))),
)
case(
    "the same admin twice",
    "bad_order",
    new_list(by_root(admin_list(4, ["ann", "ann"], CURRENT))),
)
case(
    "an admin list with no signature",
    "bad_order",
    envelope(order("admin_list", list=NEXT)),
)
case(
    "a list of the other kind",
    "bad_order",
    envelope(order("admin_list", list=engine_list(8, [IMAGE]))),
)
case(
    "an engine named by a tag",
    "bad_order",
    new_list(engine_list(8, ["registry.example/trishool/engine:latest"])),
)
case("final is not true or false", "bad_order", envelope(CLOSE["order"] | {"final": 1}))
case(
    "a final close that does not say when the job's permit was issued",
    "bad_order",
    envelope(order("training_close", job_id=JOB, final=True)),
)
case(
    "a final close whose permit time is not a whole number",
    "bad_order",
    envelope(order("training_close", **ENDS_JOB | {"permit_issued_at": "1798079940000"})),
)
case(
    "a close that is not final but names a permit time",
    "bad_order",
    envelope(order("training_close", **ENDS_JOB | {"final": False})),
)
case(
    "a job id in capitals",
    "bad_order",
    envelope(order("training_close", **ENDS_JOB | {"job_id": JOB.replace("c0de", "C0DE")})),
)
case("a permit with an extra field", "bad_order", open_with(training(note="x")))
case(
    "a permit with no owner",
    "bad_order",
    open_with({key: value for key, value in training().items() if key != "owner"}),
)
case(
    "a permit with no passkey signature",
    "bad_order",
    OPEN | {"permit": {"body": training(), "webauthn": None}},
)

ABOUT = (
    "Launcher order v2 (training flow v2). Each case stands alone: take `box`, "
    "replace whole keys with the case's own `box`, give the launcher the text `order` exactly as "
    "it is, and compare its answer with `expect`: ok, or the refusal code. Every refused case "
    "breaks one thing, so the order of checks does not matter. Owned by trishool-miner, written "
    "by launcher_order_v2.py; the platform keeps a byte-identical copy. Every key is a public "
    "test key: trust none of them."
)


def document() -> str:
    codes = sorted({found["expect"] for found in CASES} - {"ok"})
    whole = {"about": ABOUT, "refusal_codes": codes, "box": BOX, "cases": CASES}
    return json.dumps(whole, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    Path(__file__).with_suffix(".json").write_text(document())
