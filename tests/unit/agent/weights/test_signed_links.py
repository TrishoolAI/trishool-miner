"""wenc ciphertext through short-lived signed links: download with them, renew on refusal or
near expiry, give up after repeated refusals, never log a link, and the old public base URL
still works. Plus settings-only reuse: files kept under the parent's release id."""

from __future__ import annotations

import io
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.logs import configure_logging
from trishool_miner.agent.weights import (
    WeightsError,
    WeightsLoader,
    unwrap_urls,
    wrap_key,
    wrap_urls,
)
from trishool_miner.agent.weights.links import BaseUrlLinks, SignedLinks

from .conftest import RID, Published

NOW_MS = 1_800_000_000_000


class Platform:
    """Hands out a fresh link set (60 minutes) each time the box asks."""

    def __init__(self, published: Published) -> None:
        self.published = published
        self.asked = 0

    async def __call__(self) -> tuple[dict[str, str], int]:
        self.asked += 1
        return self.published.server.sign(self.published.manifest), NOW_MS + 3_600_000


class DeadPlatform(Platform):
    """Access was taken away: every new link set is refused too."""

    async def __call__(self) -> tuple[dict[str, str], int]:
        self.asked += 1
        links = {
            f["path"]: "https://storage.test/x?X-Goog-Signature=dead"
            for f in self.published.manifest["files"]
        }
        return links, NOW_MS + 3_600_000


def make_loader(tmp_path: Path, p: Published) -> WeightsLoader:
    return WeightsLoader(tmp_path / "data", http=p.server.client(), retry_backoff_s=0.0)


def signed(p: Published, platform: Platform, clock: list[int] | None = None) -> SignedLinks:
    clock = clock or [NOW_MS]
    return SignedLinks(
        p.server.sign(p.manifest), NOW_MS + 3_600_000, platform, clock_ms=lambda: clock[0]
    )


def assert_plain(tmp_path: Path, p: Published, release: str = RID) -> None:
    for f in p.manifest["files"]:
        got = (tmp_path / "data" / "models" / release / f["path"]).read_bytes()
        assert got == (p.src / f["path"]).read_bytes()


async def test_downloads_with_signed_links(tmp_path: Path, published: Published) -> None:
    platform = Platform(published)
    published.manifest["ciphertext_base_url"] = "https://public.invalid/never"

    await make_loader(tmp_path, published).load(
        published.manifest, published.data_key, links=signed(published, platform)
    )

    assert_plain(tmp_path, published)
    assert platform.asked == 0


async def test_without_links_the_public_base_url_still_works(
    tmp_path: Path, published: Published
) -> None:
    await make_loader(tmp_path, published).load(published.manifest, published.data_key)

    assert_plain(tmp_path, published)


async def test_expired_links_are_renewed_and_the_download_resumes(
    tmp_path: Path, published: Published
) -> None:
    platform = Platform(published)
    server = published.server

    def fail(path: str, start: int, n: int) -> Any:
        if n == 4:
            server.expire()  # every link stops working mid-file
        return None

    server.fail = fail

    await make_loader(tmp_path, published).load(
        published.manifest, published.data_key, links=signed(published, platform)
    )

    assert_plain(tmp_path, published)
    assert platform.asked == 1
    starts = [start for path, start in server.requests if path == "a.bin.wenc"]
    assert starts == sorted(starts)  # resumed: no chunk fetched twice from the start


async def test_links_near_their_end_are_renewed_before_use(
    tmp_path: Path, published: Published
) -> None:
    platform = Platform(published)
    clock = [NOW_MS + 3_600_000 - 60_000]  # one minute left

    await make_loader(tmp_path, published).load(
        published.manifest, published.data_key, links=signed(published, platform, clock)
    )

    assert platform.asked >= 1
    assert_plain(tmp_path, published)


async def test_links_refused_again_and_again_fail_the_load(
    tmp_path: Path, published: Published
) -> None:
    platform = DeadPlatform(published)
    links = signed(published, platform)
    published.server.expire()

    with pytest.raises(WeightsError) as err:
        await make_loader(tmp_path, published).load(
            published.manifest, published.data_key, links=links
        )

    assert err.value.code == "weights_links_refused"
    assert platform.asked == 3


async def test_a_public_link_refused_is_a_failed_download() -> None:
    with pytest.raises(WeightsError) as err:
        await BaseUrlLinks("https://cdn.test/rel").refused("a.bin", "https://cdn.test/rel/a.bin")

    assert (err.value.code, err.value.path) == ("weights_download_failed", "a.bin")


async def test_a_file_without_a_link_fails() -> None:
    links = SignedLinks({}, NOW_MS + 3_600_000, Platform(None), clock_ms=lambda: NOW_MS)  # type: ignore[arg-type]

    with pytest.raises(WeightsError) as err:
        await links.url("a.bin")

    assert err.value.code == "weights_download_failed"


@pytest.fixture
def box_log() -> Iterator[io.StringIO]:
    """The box's own log output (configure_logging), at DEBUG, as the operator would see it."""
    root = logging.getLogger()
    saved = (root.handlers[:], root.level)
    stream = io.StringIO()
    configure_logging(logging.DEBUG, stream)
    try:
        yield stream
    finally:
        root.handlers[:], level = saved
        root.setLevel(level)


async def test_no_link_reaches_the_logs_or_an_error(
    tmp_path: Path, published: Published, box_log: io.StringIO
) -> None:
    platform = Platform(published)

    def fail(path: str, start: int, n: int) -> Any:
        if n == 3:
            published.server.expire()
        return "503" if n == 5 else None

    published.server.fail = fail
    await make_loader(tmp_path, published).load(
        published.manifest, published.data_key, links=signed(published, platform)
    )
    published.server.fail = lambda path, start, n: "404"
    (tmp_path / "data" / "models" / RID / "tiny.json").unlink()
    with pytest.raises(WeightsError) as err:
        await make_loader(tmp_path, published).load(
            published.manifest, published.data_key, links=signed(published, platform)
        )

    text = box_log.getvalue() + str(err.value) + repr(err.value)
    assert "network error on a.bin" in box_log.getvalue()  # the retry was logged
    assert "X-Goog-Signature" not in text and "deadbeef" not in text


def test_links_unwrap_with_the_box_key_and_only_as_links() -> None:
    keys = BoxKeys.generate()
    urls = {"a.bin": "https://storage.test/rel/a.bin.wenc?X-Goog-Signature=s"}

    wrapped = wrap_urls(urls, keys.kex_pubkey, RID)

    assert unwrap_urls(wrapped, keys.exchange, keys.kex_pubkey, RID) == urls
    with pytest.raises(WeightsError):
        unwrap_urls(wrapped, keys.exchange, keys.kex_pubkey, "rel-2")
    with pytest.raises(WeightsError):
        unwrap_urls(wrap_key(b"k" * 32, keys.kex_pubkey, RID), keys.exchange, keys.kex_pubkey, RID)


def test_a_link_that_is_not_https_is_refused() -> None:
    keys = BoxKeys.generate()
    wrapped = wrap_urls({"a.bin": "http://storage.test/a"}, keys.kex_pubkey, RID)

    with pytest.raises(WeightsError) as err:
        unwrap_urls(wrapped, keys.exchange, keys.kex_pubkey, RID)

    assert err.value.code == "urls_unwrap_failed"


async def test_a_settings_only_release_reuses_the_parents_files(
    tmp_path: Path, published: Published
) -> None:
    await make_loader(tmp_path, published).load(published.manifest, published.data_key)
    before = len(published.server.requests)
    child = {**published.manifest, "model_release_id": "rel-1-settings"}

    report = await make_loader(tmp_path, published).load(child, published.data_key, files_id=RID)

    assert len(published.server.requests) == before
    assert report.files == {f["path"]: f["sha256"] for f in published.manifest["files"]}
    assert not (tmp_path / "data" / "models" / "rel-1-settings").exists()


async def test_a_settings_only_release_decrypts_with_the_parents_id(
    tmp_path: Path, published: Published
) -> None:
    child = {**published.manifest, "model_release_id": "rel-1-settings"}

    await make_loader(tmp_path, published).load(child, published.data_key, files_id=RID)

    assert_plain(tmp_path, published, RID)


async def test_a_stalled_wenc_download_gets_new_links_once(
    tmp_path: Path, published: Published
) -> None:
    platform = Platform(published)
    clock = [0.0]
    drops = {"left": 3}

    def fail(path: str, start: int, n: int) -> Any:
        if path == "a.bin.wenc" and drops["left"]:
            drops["left"] -= 1
            clock[0] += 100  # five minutes without a byte over three drops: one stall
            return "drop"
        return None

    published.server.fail = fail
    loader = WeightsLoader(
        tmp_path / "data",
        http=published.server.client(),
        retry_backoff_s=0.0,
        clock=lambda: clock[0],
    )

    await loader.load(published.manifest, published.data_key, links=signed(published, platform))

    assert platform.asked == 1
    assert_plain(tmp_path, published)
