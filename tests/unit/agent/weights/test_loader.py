from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import httpx
import pytest

from trishool_miner.agent.weights import ProgressEvent, WeightsError, WeightsLoader
from trishool_miner.protocol.objects import WeightHashes

from .conftest import CHUNK, RID, Published


def loader(tmp_path: Path, p: Published, **kw: object) -> WeightsLoader:
    kw.setdefault("retry_backoff_s", 0.0)
    return WeightsLoader(tmp_path / "data", http=p.server.client(), **kw)  # type: ignore[arg-type]


def assert_plain(tmp_path: Path, p: Published) -> None:
    for f in p.manifest["files"]:
        got = (tmp_path / "data" / "models" / RID / f["path"]).read_bytes()
        assert got == (p.src / f["path"]).read_bytes()


async def test_roundtrip(tmp_path: Path, published: Published) -> None:
    events: list[ProgressEvent] = []

    async def prog(e: ProgressEvent) -> None:
        events.append(e)

    ld = loader(tmp_path, published, progress=prog)
    report = await ld.load(published.manifest, published.data_key)
    assert_plain(tmp_path, published)
    assert report.files == {f["path"]: f["sha256"] for f in published.manifest["files"]}
    assert isinstance(report.to_message(), WeightHashes)
    assert events[-1].step == "ready"
    assert events[-1].bytes_done == events[-1].bytes_total
    assert not list((tmp_path / "data").rglob("*.partial*"))


async def test_resume_within_loader(tmp_path: Path, published: Published) -> None:
    # connection drops on the 4th chunk of a.bin (offset of chunk 3) exactly once
    seen = {"dropped": False}
    off = 64 + 3 * (CHUNK + 16)

    def fail(path: str, start: int, n: int) -> str | None:
        if path == "a.bin.wenc" and start == off and not seen["dropped"]:
            seen["dropped"] = True
            return "drop"
        return None

    published.server.fail = fail
    events: list[ProgressEvent] = []

    async def prog(e: ProgressEvent) -> None:
        events.append(e)

    await loader(tmp_path, published, progress=prog).load(published.manifest, published.data_key)
    assert_plain(tmp_path, published)
    a = [s for p, s in published.server.requests if p == "a.bin.wenc"]
    assert a.count(64) == 1  # header-range hit once (start 0 is header, chunk0 is at 64)
    assert any(e.step == "download_resuming" for e in events)
    assert a.count(64 + 1 * (CHUNK + 16)) == 1  # earlier chunks not re-requested


async def test_503_retried_then_gives_up(tmp_path: Path, published: Published) -> None:
    left = {"n": 2}

    def fail(path: str, start: int, n: int) -> str | None:
        if left["n"] > 0:
            left["n"] -= 1
            return "503"
        return None

    published.server.fail = fail
    await loader(tmp_path, published).load(published.manifest, published.data_key)
    assert_plain(tmp_path, published)

    published.server.fail = lambda *_: "503"
    with pytest.raises(WeightsError) as ei:
        await loader(tmp_path / "x", published, max_network_retries=2).load(
            published.manifest, published.data_key
        )
    assert ei.value.code == "weights_download_failed"


async def test_4xx_is_download_failed(tmp_path: Path, published: Published) -> None:
    published.server.fail = lambda *_: "404"
    with pytest.raises(WeightsError) as ei:
        await loader(tmp_path, published).load(published.manifest, published.data_key)
    assert ei.value.code == "weights_download_failed"


async def test_resume_across_instances(tmp_path: Path, published: Published) -> None:
    off = 64 + 3 * (CHUNK + 16)

    def fail(path: str, start: int, n: int) -> str | None:
        return "drop" if path == "a.bin.wenc" and start >= off else None

    published.server.fail = fail
    with pytest.raises(WeightsError):  # first agent run dies mid-file
        await loader(tmp_path, published, max_network_retries=1).load(
            published.manifest, published.data_key
        )
    final = tmp_path / "data" / "models" / RID / "a.bin"
    assert (final.parent / "a.bin.partial.json").exists()
    assert not final.exists()

    published.server.fail = None
    published.server.requests.clear()
    await loader(tmp_path, published).load(published.manifest, published.data_key)
    assert_plain(tmp_path, published)
    starts = [s for p, s in published.server.requests if p == "a.bin.wenc"]
    assert 64 not in starts and off - (CHUNK + 16) not in starts  # chunks 0..2 skipped
    assert off in starts


async def test_resume_discards_sidecar_with_other_salt(
    tmp_path: Path, published: Published
) -> None:
    off = 64 + 3 * (CHUNK + 16)
    published.server.fail = lambda p, s, n: "drop" if p == "a.bin.wenc" and s >= off else None
    with pytest.raises(WeightsError):
        await loader(tmp_path, published, max_network_retries=0).load(
            published.manifest, published.data_key
        )
    side = tmp_path / "data" / "models" / RID / "a.bin.partial.json"
    side.write_text(side.read_text().replace('"file_salt": "', '"file_salt": "00'))
    published.server.fail = None
    published.server.requests.clear()
    await loader(tmp_path, published).load(published.manifest, published.data_key)
    assert_plain(tmp_path, published)
    assert 64 in [s for p, s in published.server.requests if p == "a.bin.wenc"]


def flip(published: Published, name: str) -> None:
    data = bytearray((published.out / name).read_bytes())
    data[64 + 10] ^= 1
    published.server.tamper[name] = bytes(data)


async def test_tamper_persistent(tmp_path: Path, published: Published) -> None:
    flip(published, "a.bin.wenc")
    events: list[ProgressEvent] = []

    async def prog(e: ProgressEvent) -> None:
        events.append(e)

    with pytest.raises(WeightsError) as ei:
        await loader(tmp_path, published, progress=prog).load(
            published.manifest, published.data_key
        )
    assert ei.value.code == "weights_hash_mismatch"
    assert ei.value.path == "a.bin"
    assert any(e.step == "retrying_file" for e in events)
    root = tmp_path / "data" / "models" / RID
    assert not (root / "a.bin").exists()
    assert not (root / "a.bin.partial").exists()
    assert not (root / "a.bin.partial.json").exists()


async def test_tamper_once_then_clean(tmp_path: Path, published: Published) -> None:
    flip(published, "a.bin.wenc")
    bad = published.server.tamper["a.bin.wenc"]
    orig = published.server.handler
    state = {"hdr": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("a.bin.wenc") and request.headers["Range"] == "bytes=0-63":
            state["hdr"] += 1
            if state["hdr"] == 2:  # second download attempt starts: serve clean data
                published.server.tamper.pop("a.bin.wenc", None)
        return orig(request)

    assert bad
    published.server.handler = handler  # type: ignore[method-assign]
    ld = WeightsLoader(
        tmp_path / "data",
        http=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        retry_backoff_s=0.0,
    )
    await ld.load(published.manifest, published.data_key)
    assert_plain(tmp_path, published)


async def test_wrong_manifest_hash(tmp_path: Path, published: Published) -> None:
    m = {**published.manifest, "files": [dict(f) for f in published.manifest["files"]]}
    m["files"][0]["sha256"] = hashlib.sha256(b"nope").hexdigest()
    with pytest.raises(WeightsError) as ei:
        await loader(tmp_path, published).load(m, published.data_key)
    assert ei.value.code == "weights_hash_mismatch"
    assert ei.value.path == m["files"][0]["path"]


async def test_wrong_data_key_is_mismatch(tmp_path: Path, published: Published) -> None:
    with pytest.raises(WeightsError) as ei:
        await loader(tmp_path, published).load(published.manifest, b"\x01" * 32)
    assert ei.value.code == "weights_hash_mismatch"


async def test_cache_and_verify(tmp_path: Path, published: Published) -> None:
    ld = loader(tmp_path, published)
    r1 = await ld.load(published.manifest, published.data_key)
    published.server.requests.clear()
    r2 = await loader(tmp_path, published).load(published.manifest, published.data_key)
    assert published.server.requests == []
    assert r1 == r2
    assert (await ld.verify_cached(published.manifest)) == r1

    victim = tmp_path / "data" / "models" / RID / "a.bin"
    victim.write_bytes(victim.read_bytes()[:-1] + b"X")
    rep = await ld.verify_cached(published.manifest)
    assert rep.files["a.bin"] != r1.files["a.bin"]
    # a modified file is re-downloaded on the next load
    r3 = await loader(tmp_path, published).load(published.manifest, published.data_key)
    assert r3 == r1
    assert_plain(tmp_path, published)
    assert {p for p, _ in published.server.requests} == {"a.bin.wenc"}


async def test_disk_full(
    tmp_path: Path, published: Published, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    from collections import namedtuple

    du = namedtuple("du", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: du(10, 10, 0))
    with pytest.raises(WeightsError) as ei:
        await loader(tmp_path, published).load(published.manifest, published.data_key)
    assert ei.value.code == "disk_full"


async def test_no_key_in_logs(
    tmp_path: Path, published: Published, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    flip(published, "a.bin.wenc")
    published.server.fail = lambda p, s, n: "503" if n == 3 else None
    with pytest.raises(WeightsError) as ei:
        await loader(tmp_path, published).load(published.manifest, published.data_key)
    assert published.data_key.hex() not in str(ei.value)
    assert caplog.records
    for r in caplog.records:
        text = r.getMessage()
        assert published.data_key.hex() not in text
        assert published.data_key.hex().encode() not in text.encode()
        assert repr(published.data_key) not in text


async def test_a_disk_that_fills_during_the_download_is_disk_full(
    tmp_path: Path, published: Published, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ENOSPC mid-download reports disk_full, not internal_error."""
    import errno
    import os

    def no_space(_fd: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "fsync", no_space)

    with pytest.raises(WeightsError) as ei:
        await loader(tmp_path, published).load(published.manifest, published.data_key)

    assert ei.value.code == "disk_full"


# ---- hash progress (out-of-step N1) -------------------------------------------------------------


async def test_a_rehash_reports_each_file_and_inside_a_file(
    tmp_path: Path, published: Published
) -> None:
    await loader(tmp_path, published).load(published.manifest, published.data_key)
    events: list[ProgressEvent] = []

    async def prog(e: ProgressEvent) -> None:
        events.append(e)

    await loader(tmp_path, published, progress=prog, hash_progress_bytes=CHUNK * 2).load(
        published.manifest, published.data_key
    )

    sizes = [f["size"] for f in published.manifest["files"]]
    total = sum(sizes)
    seen = [
        (e.bytes_hashed, e.bytes_to_hash, e.files_hashed, e.files_to_hash)
        for e in events
        if e.step == "checking_disk"
    ]
    assert seen[0] == (0, total, 0, len(sizes))
    assert seen[-1] == (total, total, len(sizes), len(sizes))
    assert (CHUNK * 2, total, 0, len(sizes)) in seen  # inside the first file
