"""wenc weights end to end over the real line, with private storage: the ciphertext comes through
signed links wrapped in `weights_key`, renewed through `weights_urls_request` / `weights_urls`;
and a settings-only release (`weights_release_id`) reuses its parent's files."""

from __future__ import annotations

from typing import Any

import pytest

from trishool_miner.agent.weights import sign_manifest

from ..weights.conftest import RID
from .conftest import MakeBox, Release
from .hub import StrictHub

RID2 = "rel-2"


def private_storage(hub: StrictHub, release: Release) -> None:
    release.manifest["ciphertext_base_url"] = "https://public.invalid/gone"
    release.cdn.signatures = set()  # nothing is public any more
    hub.signed_links[RID] = lambda: release.cdn.sign(release.manifest)


@pytest.mark.frames("order", "evidence", "weights_key", "status", "order_result")
@pytest.mark.orders("load_model")
async def test_a_wenc_release_downloads_through_signed_links(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    private_storage(hub, release)
    box = make_real_box(hub)
    conn = await hub.wait_admitted()

    result = await hub.order_wait(conn, "load_model", release.load_args(conn))

    assert (result["ok"], result["code"]) == (True, "ok")
    assert release.cdn.issued == 1 and conn.of("weights_urls_request") == []
    assert box.engine.started[-1][1] == RID


@pytest.mark.frames("order", "weights_key", "weights_urls_request", "weights_urls", "order_result")
@pytest.mark.orders("load_model")
async def test_links_that_expire_mid_download_are_asked_for_again(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    private_storage(hub, release)

    def fail(path: str, start: int, n: int) -> Any:
        if n == 2:
            release.cdn.expire()
        return None

    release.cdn.fail = fail
    make_real_box(hub)
    conn = await hub.wait_admitted()

    result = await hub.order_wait(conn, "load_model", release.load_args(conn))

    assert (result["ok"], result["code"]) == (True, "ok")
    assert conn.of("weights_urls_request") == [{"model_release_id": RID}]
    assert release.cdn.issued == 2


@pytest.mark.frames("order", "evidence", "weights_key", "status", "order_result")
@pytest.mark.orders("load_model")
async def test_a_wenc_settings_only_release_reuses_the_parents_files(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box = make_real_box(hub)
    conn = await hub.wait_admitted()
    await hub.order_wait(conn, "load_model", release.load_args(conn))
    downloads = len(release.cdn.requests)
    child = {**release.manifest, "model_release_id": RID2, "engine_settings": {"max_num_seqs": 8}}
    hub.weights_keys[RID2] = release.key
    ch = hub.issue(conn, "load_model", model_release_id=RID2)
    args = {
        "model_release_id": RID2,
        "manifest": child,
        "manifest_sig": sign_manifest(child, hub.control_key),
        "nonce": ch.nonce,
        "weights_release_id": RID,
    }

    result = await hub.order_wait(conn, "load_model", args)

    assert (result["ok"], result["code"]) == (True, "ok")
    assert len(release.cdn.requests) == downloads
    model_dir, started_release, settings = box.engine.started[-1]
    assert (model_dir.name, started_release, settings) == (RID, RID2, {"max_num_seqs": 8})


@pytest.mark.frames("order", "status", "order_result")
@pytest.mark.orders("load_model")
async def test_a_weights_release_id_that_is_not_a_folder_name_is_refused(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box = make_real_box(hub)
    conn = await hub.wait_admitted()

    result = await hub.order_wait(
        conn, "load_model", {**release.load_args(conn), "weights_release_id": "../../etc"}
    )

    assert (result["ok"], result["code"]) == (False, "refused")
    assert conn.of("status")[-1]["error_code"] == "bad_load_model"
    assert box.engine.started == []


@pytest.mark.frames("weights_urls_request", "grant_challenge", "evidence", "weights_urls")
@pytest.mark.orders("load_model")
async def test_new_links_need_a_fresh_proof(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    private_storage(hub, release)
    hub.grant_proof = True

    def fail(path: str, start: int, n: int) -> Any:
        if n == 2:
            release.cdn.expire()
        return None

    release.cdn.fail = fail
    make_real_box(hub)
    conn = await hub.wait_admitted()

    result = await hub.order_wait(conn, "load_model", release.load_args(conn))

    assert (result["ok"], result["code"]) == (True, "ok")
    assert len(hub.grant_proofs) == 1


@pytest.mark.frames("weights_urls_request", "grant_refused", "status", "order_result")
@pytest.mark.orders("load_model")
async def test_links_refused_after_the_window_stop_the_load(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    private_storage(hub, release)
    hub.grant_refusal = "release_retired"
    release.cdn.fail = lambda path, start, n: release.cdn.expire() if n == 2 else None
    make_real_box(hub)
    conn = await hub.wait_admitted()

    result = await hub.order_wait(conn, "load_model", release.load_args(conn))

    assert (result["ok"], result["code"]) == (False, "refused")
    last = conn.of("status")[-1]
    assert (last["error_code"], last["detail"]) == (
        "weights_grant_refused",
        {"reason": "release_retired"},
    )


@pytest.mark.frames("weights_urls_request", "weights_urls", "order_result")
@pytest.mark.orders("load_model")
async def test_a_silent_platform_is_asked_again_with_asks_spaced_apart(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    private_storage(hub, release)
    hub.ignore_reasks = 1  # the platform's outage swallows the first ask
    release.cdn.fail = lambda path, start, n: release.cdn.expire() if n == 2 else None
    box = make_real_box(hub)
    box.runtime._ask_retry_s = 0.3
    box.runtime._reask_min_s = 0.2
    conn = await hub.wait_admitted()

    result = await hub.order_wait(conn, "load_model", release.load_args(conn))

    assert (result["ok"], result["code"]) == (True, "ok")
    assert len(hub.reask_times) == 2
    assert hub.reask_times[1] - hub.reask_times[0] >= 0.2


@pytest.mark.frames("order", "weights_key", "status", "order_result")
@pytest.mark.orders("load_model")
async def test_links_without_their_expiry_are_refused(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    private_storage(hub, release)
    hub.links_without_expiry = True
    box = make_real_box(hub)
    conn = await hub.wait_admitted()

    result = await hub.order_wait(conn, "load_model", release.load_args(conn))

    assert (result["ok"], result["code"]) == (False, "refused")
    assert conn.of("status")[-1]["error_code"] == "urls_unwrap_failed"
    assert box.engine.started == []
