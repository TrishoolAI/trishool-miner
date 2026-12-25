"""Hugging Face weights end to end over the real line: a public load, a settings-only release
that reuses the files, a tampered file, a private load whose token is replaced mid-download
through `hf_ticket_request`, and a non-TEE box refusing a private model."""

from __future__ import annotations

from typing import Any

import pytest

from trishool_miner.agent.attest.fake import FakeDstack

from ..weights.conftest import RID
from ..weights.hf_fake import FakeHf
from .conftest import MakeBox, Release
from .hub import StrictHub

RID2 = "rel-2"


def statuses(conn: Any) -> list[dict[str, Any]]:
    return conn.of("status")


def steps(conn: Any) -> list[str]:
    return [s["step"] for s in statuses(conn)]


@pytest.mark.frames("order", "evidence", "status", "order_result", "heartbeat")
@pytest.mark.orders("load_model")
async def test_a_public_release_downloads_checks_and_reports_its_root(
    hub: StrictHub, make_real_box: MakeBox, release: Release, tmp_path: Any
) -> None:
    box = make_real_box(hub)
    conn = await hub.wait_admitted()
    root = release.hf.spec().merkle_root

    result = await hub.order_wait(conn, "load_model", release.hf_load_args(conn, RID))
    await hub.wait_for(lambda: any(h.get("weights_root") for h in conn.of("heartbeat")))

    assert (result["ok"], result["code"]) == (True, "ok")
    verified = next(s for s in statuses(conn) if s["step"] == "weights_verified")
    assert verified["detail"]["files_done"] == verified["detail"]["files_total"] == 2
    active = statuses(conn)[-1]
    assert (active["state"], active["detail"]["weights_root"]) == ("active", root)
    assert all("weights_root" not in s["detail"] for s in statuses(conn) if s["state"] != "active")
    assert box.engine.started[-1][0] == box.runtime.config.data_dir / "models" / f"hf-{root}"
    assert box.runtime.receipt_context().weights_root == root  # type: ignore[union-attr]
    assert release.cdn.requests == []  # no wenc download
    assert {r[0] for r in release.hf.requests} == {"config.json", "model.bin"}


@pytest.mark.frames("order", "evidence", "status", "order_result")
@pytest.mark.orders("load_model")
async def test_a_settings_only_release_reuses_the_files(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box = make_real_box(hub)
    conn = await hub.wait_admitted()
    await hub.order_wait(conn, "load_model", release.hf_load_args(conn, RID))
    downloads = len(release.hf.requests)

    result = await hub.order_wait(
        conn,
        "load_model",
        release.hf_load_args(conn, RID2, settings={"toploc_layer": 64, "max_num_seqs": 8}),
    )

    assert (result["ok"], result["code"]) == (True, "ok")
    assert len(release.hf.requests) == downloads
    assert "weights_reused" in steps(conn)
    assert box.engine.started[-1][1:] == (RID2, {"toploc_layer": 64, "max_num_seqs": 8})
    assert statuses(conn)[-1]["detail"]["weights_root"] == release.hf.spec().merkle_root


@pytest.mark.frames("order", "evidence", "status", "order_result")
@pytest.mark.orders("load_model")
async def test_a_tampered_file_fails_the_load_and_the_box_never_serves(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box = make_real_box(hub)
    conn = await hub.wait_admitted()
    release.hf.tamper["model.bin"] = b"x" * 5000

    result = await hub.order_wait(conn, "load_model", release.hf_load_args(conn, RID))

    assert (result["ok"], result["code"]) == (False, "weights_hash_mismatch")
    last = statuses(conn)[-1]
    assert (last["state"], last["error_code"]) == ("failed", "weights_mismatch")
    assert box.engine.started == [] and box.runtime.receipt_context() is None
    assert len(release.hf.downloads("model.bin")) == 2


@pytest.mark.frames("order", "evidence", "hf_ticket", "hf_ticket_request", "order_result")
@pytest.mark.orders("load_model")
async def test_a_private_release_swaps_tickets_and_asks_again_when_the_token_ends(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    hf = release.hf
    hf.private = True
    tickets = ["eyJ.first.sig", "eyJ.second.sig"]
    hf.tickets.update(tickets)
    hub.hf_tickets[RID] = list(tickets)

    def fail(path: str, start: int, n: int) -> Any:
        if n == 1:  # the first token stops working after the first download
            hf.revoked.add(hf.tokens[0])
        return None

    hf.fail = fail
    box = make_real_box(hub, tee_mode="dstack", dstack=FakeDstack())
    conn = await hub.wait_admitted()

    result = await hub.order_wait(
        conn, "load_model", release.hf_load_args(conn, RID, source="hf_private")
    )

    assert (result["ok"], result["code"]) == (True, "ok")
    assert conn.of("hf_ticket_request") == [{"model_release_id": RID}]
    assert [f["subject_token"] for f in hf.exchanges] == tickets
    assert box.engine.started[-1][0].name == f"hf-{hf.spec().merkle_root}"


@pytest.mark.frames("order", "status", "order_result")
@pytest.mark.orders("load_model")
async def test_a_box_without_a_tee_refuses_a_private_model(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box = make_real_box(hub)  # tee_mode "fake"
    conn = await hub.wait_admitted()

    result = await hub.order_wait(
        conn, "load_model", release.hf_load_args(conn, RID, source="hf_private")
    )

    assert (result["ok"], result["code"]) == (False, "refused")
    assert statuses(conn)[-1]["error_code"] == "private_needs_tee"
    assert len(conn.of("evidence")) == 1 and release.hf.requests == []
    assert box.engine.started == []


def private_release(hub: StrictHub, release: Release) -> FakeHf:
    hf = release.hf
    hf.private = True
    tickets = ["eyJ.first.sig", "eyJ.second.sig"]
    hf.tickets.update(tickets)
    hub.hf_tickets[RID] = list(tickets)

    def fail(path: str, start: int, n: int) -> Any:
        if n == 1:  # the first token ends after the first download
            hf.revoked.add(hf.tokens[0])
        return None

    hf.fail = fail
    return hf


@pytest.mark.frames("hf_ticket_request", "grant_challenge", "evidence", "hf_ticket", "order_result")
@pytest.mark.orders("load_model")
async def test_a_new_grant_needs_a_fresh_proof_bound_to_the_release(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    private_release(hub, release)
    hub.grant_proof = True
    make_real_box(hub, tee_mode="dstack", dstack=FakeDstack())
    conn = await hub.wait_admitted()

    result = await hub.order_wait(
        conn, "load_model", release.hf_load_args(conn, RID, source="hf_private")
    )

    assert (result["ok"], result["code"]) == (True, "ok")
    [proof_nonce] = hub.grant_proofs
    proof = next(e for e in conn.of("evidence") if e["nonce"] == proof_nonce)
    assert proof["evidence"]["model_release_id"] == RID


@pytest.mark.frames("hf_ticket_request", "grant_refused", "status", "order_result")
@pytest.mark.orders("load_model")
async def test_a_refused_grant_stops_the_load_with_its_reason(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    private_release(hub, release)
    hub.grant_refusal = "window_over"
    box = make_real_box(hub, tee_mode="dstack", dstack=FakeDstack())
    conn = await hub.wait_admitted()

    result = await hub.order_wait(
        conn, "load_model", release.hf_load_args(conn, RID, source="hf_private")
    )

    assert (result["ok"], result["code"]) == (False, "refused")
    last = conn.of("status")[-1]
    assert (last["state"], last["error_code"]) == ("failed", "weights_grant_refused")
    assert last["detail"] == {"reason": "window_over"}
    assert box.engine.started == []


@pytest.mark.frames("order", "evidence", "hf_ticket", "order_result")
@pytest.mark.orders("load_model")
async def test_a_gated_repo_swaps_its_ticket_for_the_account_not_the_repo(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    hf = release.hf
    hf.private = True  # downloads need a token
    hf.tickets.add("eyJ.gated.sig")
    hub.hf_tickets[RID] = ["eyJ.gated.sig"]
    box = make_real_box(hub, tee_mode="dstack", dstack=FakeDstack())
    conn = await hub.wait_admitted()

    result = await hub.order_wait(
        conn, "load_model", release.hf_load_args(conn, RID, source="hf_gated")
    )

    assert (result["ok"], result["code"]) == (True, "ok")
    assert [f["resource"] for f in hf.exchanges] == ["trishool-hf"]
    assert box.engine.started[-1][0].name == f"hf-{hf.spec().merkle_root}"


@pytest.mark.frames("order", "status", "order_result")
@pytest.mark.orders("load_model")
async def test_a_box_without_a_tee_refuses_a_gated_model(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    make_real_box(hub)  # tee_mode "fake"
    conn = await hub.wait_admitted()

    result = await hub.order_wait(
        conn, "load_model", release.hf_load_args(conn, RID, source="hf_gated")
    )

    assert (result["ok"], result["code"]) == (False, "refused")
    assert conn.of("status")[-1]["error_code"] == "private_needs_tee"


@pytest.mark.frames("order", "status", "order_result")
@pytest.mark.orders("load_model")
async def test_a_private_release_already_on_disk_loads_with_no_ticket_exchange(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    """S1-6 (N62's second half): disk before network. The files on disk verify, so the box never
    swaps a ticket and never reaches Hugging Face: a network cut cannot fail the load."""
    hf = private_release(hub, release)
    hf.exchange_status = 503
    hf.fail = lambda *_: "503"
    box = make_real_box(hub, tee_mode="dstack", dstack=FakeDstack())
    conn = await hub.wait_admitted()
    folder = box.runtime.hf_loader.model_dir(hf.spec().merkle_root)
    for path, data in hf.files.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(data)

    result = await hub.order_wait(
        conn, "load_model", release.hf_load_args(conn, RID, source="hf_private")
    )

    assert (result["ok"], result["code"]) == (True, "ok")
    assert hf.exchanges == [] and hf.requests == []
    assert box.engine.started[-1][0] == folder


@pytest.mark.frames("order", "evidence", "status", "order_result")
@pytest.mark.orders("load_model")
async def test_a_replace_to_a_commit_that_changed_only_the_readme_keeps_and_links_the_old_files(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    """A box serving a release gets one whose commit changed only a README, on a disk too small
    for two copies, with `replace`. The serving folder gives its files (hard links, no space),
    so it is not deleted first; only the README downloads."""
    hf = release.hf
    hf.files["README.md"] = b"# tiny\n"
    box = make_real_box(hub)
    conn = await hub.wait_admitted()
    await hub.order_wait(conn, "load_model", release.hf_load_args(conn, RID))
    old_root = hf.spec().merkle_root
    models = box.runtime.config.data_dir / "models"
    capacity = sum(len(v) for v in hf.files.values()) * 3 // 2

    def usage(_path: Any) -> tuple[int, int]:
        inodes = {p.stat().st_ino: p.stat().st_size for p in models.rglob("*") if p.is_file()}
        return capacity, capacity - sum(inodes.values())

    box.runtime.cache._usage = usage
    hf.files["README.md"] = b"# tiny, documented\n"
    hf.commit = "fedcba9876543210fedcba9876543210fedcba98"
    hf.requests.clear()

    result = await hub.order_wait(
        conn, "load_model", {**release.hf_load_args(conn, RID2), "disk": "replace"}
    )

    assert (result["ok"], result["code"]) == (True, "ok")
    assert {r[0] for r in hf.requests} == {"README.md"}
    assert (models / f"hf-{old_root}" / "model.bin").is_file()
    assert box.engine.started[-1][0].name == f"hf-{hf.spec().merkle_root}"
