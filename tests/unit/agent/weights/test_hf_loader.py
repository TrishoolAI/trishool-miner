"""Hugging Face weights on the box: download at the pinned commit, per-file hash and root,
tamper, resume, reuse by root, private tokens from tickets (expiry, refusal) and that no
ticket or token is ever logged. Hugging Face is faked (hf_fake); no live calls."""

from __future__ import annotations

import hashlib
import logging
import os
from collections import namedtuple
from pathlib import Path
from typing import Any

import httpx
import pytest

from trishool_miner.agent.weights import (
    HfLoader,
    ProgressEvent,
    TicketTokens,
    WeightsError,
    exchange_ticket,
)

from .hf_fake import REPO, FakeHf

BIG = os.urandom(300_000)


@pytest.fixture
def hf() -> FakeHf:
    return FakeHf(
        {
            "config.json": b'{"model_type": "tiny"}',
            "model-00001.safetensors": BIG,
            "sub/tokenizer.json": b'{"v": 1}',
            "empty.txt": b"",
        }
    )


class Recorder:
    def __init__(self) -> None:
        self.events: list[ProgressEvent] = []

    async def __call__(self, event: ProgressEvent) -> None:
        self.events.append(event)

    def steps(self) -> list[str]:
        return [e.step for e in self.events]


def make_loader(tmp_path: Path, hf: FakeHf, **kw: Any) -> HfLoader:
    kw.setdefault("retry_backoff_s", 0.0)
    return HfLoader(tmp_path / "data", http=hf.client(), **kw)


def on_disk(tmp_path: Path, root: str) -> dict[str, bytes]:
    base = tmp_path / "data" / "models" / f"hf-{root}"
    return {str(p.relative_to(base)): p.read_bytes() for p in base.rglob("*") if p.is_file()}


def partial_size(tmp_path: Path, root: str, path: str) -> int:
    base = tmp_path / "data" / "models" / f"hf-{root}"
    return (base / f"{path}.partial").stat().st_size


# ---- public -----------------------------------------------------------------------------------


async def test_downloads_every_file_at_the_commit_and_checks_the_root(
    tmp_path: Path, hf: FakeHf
) -> None:
    rec = Recorder()
    spec = hf.spec()

    report = await make_loader(tmp_path, hf, progress=rec).load(spec)

    assert on_disk(tmp_path, spec.merkle_root) == hf.files
    assert report.merkle_root == spec.merkle_root and report.reused is False
    assert report.files == {f.path: f.sha256 for f in spec.manifest}
    assert {r[2] for r in hf.requests} == {None}  # public: no Authorization header
    last = rec.events[-1]
    assert last.step == "weights_verified"
    assert (last.files_done, last.files_total) == (4, 4)
    assert last.bytes_done == last.bytes_total == sum(len(v) for v in hf.files.values())


async def test_the_total_comes_from_the_file_list_before_the_first_byte(
    tmp_path: Path, hf: FakeHf
) -> None:
    """#216: the first download report already says how many bytes the release has in all
    (the pinned revision's file sizes), so progress shows from the start."""
    rec = Recorder()
    spec = hf.spec()

    await make_loader(tmp_path, hf, progress=rec).load(spec)

    first = next(e for e in rec.events if e.step == "downloading")
    assert first.bytes_total == sum(f.size for f in spec.manifest)
    assert first.files_total == len(spec.manifest)


async def test_a_tampered_file_is_downloaded_once_more(tmp_path: Path, hf: FakeHf) -> None:
    hf.tamper["config.json"] = b'{"model_type": "evil"}'
    hf.tamper_times = 1
    rec = Recorder()
    spec = hf.spec()

    await make_loader(tmp_path, hf, progress=rec).load(spec)

    assert len(hf.downloads("config.json")) == 2
    assert on_disk(tmp_path, spec.merkle_root)["config.json"] == hf.files["config.json"]
    assert "retrying_file" in rec.steps()


async def test_a_second_mismatch_fails_and_leaves_no_file(tmp_path: Path, hf: FakeHf) -> None:
    hf.tamper["config.json"] = b'{"model_type": "evil"}'
    spec = hf.spec()

    with pytest.raises(WeightsError) as err:
        await make_loader(tmp_path, hf).load(spec)

    assert (err.value.code, err.value.path) == ("weights_mismatch", "config.json")
    assert "config.json" not in on_disk(tmp_path, spec.merkle_root)
    assert "config.json.partial" not in on_disk(tmp_path, spec.merkle_root)


async def test_a_file_longer_than_the_manifest_is_a_mismatch(tmp_path: Path, hf: FakeHf) -> None:
    hf.tamper["sub/tokenizer.json"] = b'{"v": 1}' + b" " * 50

    with pytest.raises(WeightsError) as err:
        await make_loader(tmp_path, hf).load(hf.spec())

    assert err.value.code == "weights_mismatch"


async def test_a_dropped_body_resumes_from_where_it_stopped(tmp_path: Path, hf: FakeHf) -> None:
    def fail(path: str, start: int, n: int) -> Any:
        return ("short", 100_000) if path == "model-00001.safetensors" and start == 0 else None

    hf.fail = fail
    rec = Recorder()
    spec = hf.spec()

    await make_loader(tmp_path, hf, progress=rec).load(spec)

    starts = [start for _, start, _ in hf.downloads("model-00001.safetensors")]
    assert starts == [0, 100_000]
    assert on_disk(tmp_path, spec.merkle_root)["model-00001.safetensors"] == BIG
    assert "download_resuming" in rec.steps()


async def test_a_partial_file_from_an_earlier_run_is_resumed(tmp_path: Path, hf: FakeHf) -> None:
    spec = hf.spec()
    folder = tmp_path / "data" / "models" / f"hf-{spec.merkle_root}"
    folder.mkdir(parents=True)
    (folder / "model-00001.safetensors.partial").write_bytes(BIG[:123_456])

    await make_loader(tmp_path, hf).load(spec)

    assert [s for _, s, _ in hf.downloads("model-00001.safetensors")] == [123_456]
    assert on_disk(tmp_path, spec.merkle_root)["model-00001.safetensors"] == BIG


async def test_a_server_that_ignores_the_range_restarts_the_file(
    tmp_path: Path, hf: FakeHf
) -> None:
    spec = hf.spec()
    folder = tmp_path / "data" / "models" / f"hf-{spec.merkle_root}"
    folder.mkdir(parents=True)
    (folder / "model-00001.safetensors.partial").write_bytes(BIG[:1000])
    hf.ignore_range = True

    await make_loader(tmp_path, hf).load(spec)

    assert on_disk(tmp_path, spec.merkle_root)["model-00001.safetensors"] == BIG


async def test_server_errors_are_retried_with_back_off(tmp_path: Path, hf: FakeHf) -> None:
    waits: list[float] = []

    async def sleep(s: float) -> None:
        waits.append(s)

    def fail(path: str, start: int, n: int) -> Any:
        return "503" if path == "config.json" and n <= 3 else None

    hf.fail = fail
    spec = hf.spec()

    await make_loader(tmp_path, hf, retry_backoff_s=1.0, concurrency=1, sleep=sleep).load(spec)

    assert waits == [1.0, 2.0, 4.0]
    assert on_disk(tmp_path, spec.merkle_root)["config.json"] == hf.files["config.json"]


async def test_too_many_network_errors_fail_the_load(tmp_path: Path, hf: FakeHf) -> None:
    hf.fail = lambda path, start, n: "drop" if path == "config.json" else None

    with pytest.raises(WeightsError) as err:
        await make_loader(tmp_path, hf, max_network_retries=2).load(hf.spec())

    assert (err.value.code, err.value.path) == ("weights_download_failed", "config.json")


async def test_a_missing_file_fails_the_load(tmp_path: Path, hf: FakeHf) -> None:
    spec = hf.spec()
    del hf.files["config.json"]

    with pytest.raises(WeightsError) as err:
        await make_loader(tmp_path, hf).load(spec)

    assert err.value.code == "weights_download_failed"


async def test_downloads_at_most_the_concurrency_limit_at_once(tmp_path: Path) -> None:
    hf = FakeHf({f"f{i}.bin": os.urandom(1000) for i in range(8)})
    active = {"now": 0, "max": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        for _ in range(5):
            await __import__("asyncio").sleep(0)
        active["now"] -= 1
        return hf.handler(request)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    await HfLoader(tmp_path / "data", http=http, concurrency=3).load(hf.spec())

    assert active["max"] == 3


async def test_not_enough_disk_fails_before_downloading(
    tmp_path: Path, hf: FakeHf, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr("shutil.disk_usage", lambda _: usage(10, 10, 0))

    with pytest.raises(WeightsError) as err:
        await make_loader(tmp_path, hf).load(hf.spec())

    assert err.value.code == "disk_full" and hf.requests == []


# ---- reuse ------------------------------------------------------------------------------------


async def test_the_same_root_again_downloads_nothing(tmp_path: Path, hf: FakeHf) -> None:
    rec = Recorder()
    loader = make_loader(tmp_path, hf, progress=rec)
    await loader.load(hf.spec())
    before = len(hf.requests)

    report = await loader.load(hf.spec())

    assert report.reused is True and len(hf.requests) == before
    assert rec.events[-1].step == "weights_reused"
    assert (rec.events[-1].files_done, rec.events[-1].files_total) == (4, 4)


async def test_after_a_restart_the_files_are_rehashed_not_downloaded(
    tmp_path: Path, hf: FakeHf
) -> None:
    await make_loader(tmp_path, hf).load(hf.spec())
    before = len(hf.requests)
    rec = Recorder()

    report = await make_loader(tmp_path, hf, progress=rec).load(hf.spec())

    assert report.reused is True and len(hf.requests) == before
    assert rec.steps()[0] == "checking_disk" and rec.steps()[-1] == "weights_reused"


async def test_a_corrupted_cached_file_is_replaced(tmp_path: Path, hf: FakeHf) -> None:
    spec = hf.spec()
    await make_loader(tmp_path, hf).load(spec)
    target = tmp_path / "data" / "models" / f"hf-{spec.merkle_root}" / "config.json"
    target.write_bytes(b'{"model_type": "xxxx"}')  # same size, other bytes
    before = len(hf.downloads("config.json"))

    report = await make_loader(tmp_path, hf).load(spec)

    assert len(hf.downloads("config.json")) == before + 1
    assert target.read_bytes() == hf.files["config.json"] and report.reused is False


async def test_another_root_gets_its_own_folder(tmp_path: Path, hf: FakeHf) -> None:
    first = hf.spec()
    await make_loader(tmp_path, hf).load(first)
    hf.files["config.json"] = b'{"model_type": "tiny2"}'
    second = hf.spec()

    await make_loader(tmp_path, hf).load(second)

    assert first.merkle_root != second.merkle_root
    assert on_disk(tmp_path, first.merkle_root)["config.json"] == b'{"model_type": "tiny"}'
    assert on_disk(tmp_path, second.merkle_root)["config.json"] == b'{"model_type": "tiny2"}'


# ---- private: tickets and tokens ---------------------------------------------------------------


class Tickets:
    """The platform side: a fresh ticket each time the box asks."""

    def __init__(self, hf: FakeHf) -> None:
        self.hf = hf
        self.issued: list[str] = []

    async def __call__(self) -> str:
        ticket = f"eyJ.ticket-{len(self.issued)}.sig"
        self.issued.append(ticket)
        self.hf.tickets.add(ticket)
        return ticket


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def private_tokens(hf: FakeHf, tickets: Tickets, clock: Clock | None = None) -> TicketTokens:
    clock = clock or Clock()
    http = hf.client()

    async def exchange(ticket: str, repo: str) -> Any:
        return await exchange_ticket(http, ticket, repo, clock=clock)

    return TicketTokens(REPO, tickets, exchange, clock=clock)


@pytest.fixture
def private_hf(hf: FakeHf) -> FakeHf:
    hf.private = True
    return hf


async def test_a_private_repo_downloads_with_the_swapped_token(
    tmp_path: Path, private_hf: FakeHf
) -> None:
    tickets = Tickets(private_hf)
    spec = private_hf.spec()

    await make_loader(tmp_path, private_hf).load(spec, private_tokens(private_hf, tickets))

    assert on_disk(tmp_path, spec.merkle_root) == private_hf.files
    assert {r[2] for r in private_hf.requests} == {"Bearer hf_tok_0_secretvalue"}
    [form] = private_hf.exchanges
    assert form == {
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
        "subject_token_type": "urn:ietf:params:oauth:token-type:id_token",
        "subject_token": "eyJ.ticket-0.sig",
        "resource": REPO,
    }
    assert len(tickets.issued) == 1


async def test_a_private_repo_without_a_token_is_refused(
    tmp_path: Path, private_hf: FakeHf
) -> None:
    with pytest.raises(WeightsError) as err:
        await make_loader(tmp_path, private_hf).load(private_hf.spec())

    assert err.value.code == "hf_access_denied"


async def test_a_token_that_expires_mid_download_is_replaced_from_a_new_ticket(
    tmp_path: Path, private_hf: FakeHf
) -> None:
    tickets = Tickets(private_hf)

    def fail(path: str, start: int, n: int) -> Any:
        # The first token stops working after the first file.
        if n == 2:
            private_hf.revoked.add("hf_tok_0_secretvalue")
        return None

    private_hf.fail = fail
    spec = private_hf.spec()

    await make_loader(tmp_path, private_hf, concurrency=1).load(
        spec, private_tokens(private_hf, tickets)
    )

    assert on_disk(tmp_path, spec.merkle_root) == private_hf.files
    assert len(tickets.issued) == 2 and len(private_hf.tokens) == 2


async def test_a_token_near_its_end_is_renewed_before_the_next_file(
    tmp_path: Path, private_hf: FakeHf
) -> None:
    tickets = Tickets(private_hf)
    clock = Clock()

    def fail(path: str, start: int, n: int) -> Any:
        clock.now += 3000  # each file takes 50 minutes
        return None

    private_hf.fail = fail

    await make_loader(tmp_path, private_hf, concurrency=1).load(
        private_hf.spec(), private_tokens(private_hf, tickets, clock)
    )

    assert len(tickets.issued) >= 2
    assert all(
        r[2] is not None and r[2] not in {f"Bearer {t}" for t in private_hf.revoked}
        for r in private_hf.requests
    )


async def test_tokens_refused_again_and_again_fail_the_load(
    tmp_path: Path, private_hf: FakeHf
) -> None:
    tickets = Tickets(private_hf)
    private_hf.refuse_all = True

    with pytest.raises(WeightsError) as err:
        await make_loader(tmp_path, private_hf, concurrency=1).load(
            private_hf.spec(), private_tokens(private_hf, tickets)
        )

    assert err.value.code == "hf_access_denied"
    assert len(tickets.issued) == 4  # the first, then three fresh ones


@pytest.mark.parametrize("status", [400, 401, 500])
async def test_a_failed_exchange_is_named_without_the_ticket(status: int, hf: FakeHf) -> None:
    hf.exchange_status = status

    with pytest.raises(WeightsError) as err:
        await exchange_ticket(hf.client(), "eyJ.secret-ticket.sig", REPO)

    assert err.value.code == "hf_exchange_failed"
    assert "secret-ticket" not in str(err.value) and "secret-ticket" not in repr(err.value)


async def test_the_token_never_shows_in_its_repr(hf: FakeHf) -> None:
    hf.tickets.add("t")

    token = await exchange_ticket(hf.client(), "t", REPO)

    assert "secretvalue" not in repr(token)


async def test_no_ticket_or_token_reaches_the_logs(
    tmp_path: Path, private_hf: FakeHf, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    tickets = Tickets(private_hf)

    def fail(path: str, start: int, n: int) -> Any:
        if n == 2:
            private_hf.revoked.add("hf_tok_0_secretvalue")
        return "503" if n == 3 else None

    private_hf.fail = fail
    private_hf.tamper["config.json"] = b'{"model_type": "evil"}'
    private_hf.tamper_times = 1

    await make_loader(tmp_path, private_hf, concurrency=1).load(
        private_hf.spec(), private_tokens(private_hf, tickets)
    )

    text = caplog.text + "".join(repr(r.args) for r in caplog.records)
    assert caplog.records  # the retry and the re-download were logged
    assert "secretvalue" not in text and "ticket-" not in text and "eyJ" not in text


def test_the_root_of_the_fake_is_the_box_root(hf: FakeHf) -> None:
    spec = hf.spec()

    assert all(f.sha256 == hashlib.sha256(hf.files[f.path]).hexdigest() for f in spec.manifest)


# ---- long downloads: refresh mid-file, stalls (CONTRACT §9) ------------------------------------


async def test_a_token_refused_mid_file_continues_from_the_offset(
    tmp_path: Path, private_hf: FakeHf
) -> None:
    tickets = Tickets(private_hf)

    def fail(path: str, start: int, n: int) -> Any:
        if path == "model-00001.safetensors" and start == 0:
            private_hf.revoked.add("hf_tok_0_secretvalue")  # the token ends mid-file
            return ("short", 100_000)
        return None

    private_hf.fail = fail
    spec = private_hf.spec()

    await make_loader(tmp_path, private_hf, concurrency=1).load(
        spec, private_tokens(private_hf, tickets)
    )

    big = private_hf.downloads("model-00001.safetensors")
    assert [start for _, start, _ in big] == [0, 100_000, 100_000]
    assert big[-1][2] == "Bearer hf_tok_1_secretvalue"
    assert on_disk(tmp_path, spec.merkle_root)["model-00001.safetensors"] == BIG


class StallClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


async def test_a_stall_retries_once_with_a_new_grant(tmp_path: Path, private_hf: FakeHf) -> None:
    tickets = Tickets(private_hf)
    clock = StallClock()
    drops = {"left": 3}

    def fail(path: str, start: int, n: int) -> Any:
        if path == "model-00001.safetensors" and drops["left"]:
            drops["left"] -= 1
            clock.now += 100  # five minutes without a byte over three drops: one stall
            return "drop"
        return None

    private_hf.fail = fail
    rec = Recorder()
    spec = private_hf.spec()

    await make_loader(tmp_path, private_hf, concurrency=1, clock=clock, progress=rec).load(
        spec, private_tokens(private_hf, tickets)
    )

    assert "download_stalled" in rec.steps()
    assert len(tickets.issued) == 2  # the first grant, then a new one for the stall
    assert on_disk(tmp_path, spec.merkle_root)["model-00001.safetensors"] == BIG


async def test_a_second_stall_fails_the_load(tmp_path: Path, hf: FakeHf) -> None:
    clock = StallClock()

    def fail(path: str, start: int, n: int) -> Any:
        if path == "model-00001.safetensors":
            clock.now += 600
            return "drop"
        return None

    hf.fail = fail

    with pytest.raises(WeightsError) as err:
        await make_loader(tmp_path, hf, concurrency=1, clock=clock).load(hf.spec())

    assert (err.value.code, err.value.path) == (
        "weights_download_stalled",
        "model-00001.safetensors",
    )


async def test_ten_minutes_without_a_byte_fails_stalled_and_keeps_the_partial_file(
    tmp_path: Path, hf: FakeHf
) -> None:
    """N44: Hugging Face cut mid-download. The box retries, says `download_stalled` at
    5 minutes (new grant), and fails `weights_download_stalled` at 10 minutes without a byte
    instead of retrying forever. The bytes it has stay on disk."""
    clock = StallClock()

    def fail(path: str, start: int, n: int) -> Any:
        if path != "model-00001.safetensors":
            return None
        if start == 0:
            return ("short", 50_000)
        clock.now += 30  # a connect timeout and a backoff per attempt, as on the box
        return "drop"

    hf.fail = fail
    rec = Recorder()
    spec = hf.spec()

    with pytest.raises(WeightsError) as err:
        await make_loader(tmp_path, hf, concurrency=1, clock=clock, progress=rec).load(spec)

    assert err.value.code == "weights_download_stalled"
    assert clock.now == 600
    assert rec.steps().count("download_stalled") == 1
    assert partial_size(tmp_path, spec.merkle_root, "model-00001.safetensors") == 50_000


async def test_a_download_stopped_by_a_stall_resumes_where_it_stopped(
    tmp_path: Path, hf: FakeHf
) -> None:
    """N44: after a stall failure, the next load order resumes from the kept bytes."""
    clock = StallClock()

    def cut(path: str, start: int, n: int) -> Any:
        if path != "model-00001.safetensors":
            return None
        if start == 0:
            return ("short", 50_000)
        clock.now += 30
        return "drop"

    hf.fail = cut
    spec = hf.spec()
    with pytest.raises(WeightsError):
        await make_loader(tmp_path, hf, concurrency=1, clock=clock).load(spec)
    hf.fail = None

    await make_loader(tmp_path, hf, concurrency=1, clock=clock).load(spec)

    starts = [start for _, start, _ in hf.downloads("model-00001.safetensors")]
    assert starts[-1] == 50_000
    assert on_disk(tmp_path, spec.merkle_root)["model-00001.safetensors"] == BIG


async def test_network_errors_with_bytes_flowing_are_not_a_stall(
    tmp_path: Path, hf: FakeHf
) -> None:
    clock = StallClock()

    def fail(path: str, start: int, n: int) -> Any:
        clock.now += 600  # ten minutes per request, but each one brings bytes
        if path == "model-00001.safetensors" and start < 250_000:
            return ("short", 50_000)
        return None

    hf.fail = fail
    spec = hf.spec()

    await make_loader(tmp_path, hf, concurrency=1, clock=clock).load(spec)

    assert on_disk(tmp_path, spec.merkle_root)["model-00001.safetensors"] == BIG


async def test_a_disk_that_fills_during_the_download_is_disk_full(
    tmp_path: Path, hf: FakeHf, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ENOSPC mid-download reports disk_full, not internal_error."""
    import errno
    import os

    def no_space(_fd: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "fsync", no_space)

    with pytest.raises(WeightsError) as err:
        await make_loader(tmp_path, hf).load(hf.spec())

    assert err.value.code == "disk_full"


# ---- progress inside one big file (a 47 GB shard froze the byte count for minutes) ------------

MIB = 1024 * 1024
HUGE = os.urandom(10 * MIB)  # arrives in 4 MiB reads: 4, 8, then 10 MiB


class SteppingClock:
    def __init__(self, step_s: float) -> None:
        self.now, self.step_s = 0.0, step_s

    def __call__(self) -> float:
        self.now += self.step_s
        return self.now


def mid_file_bytes(rec: Recorder, size: int) -> list[int]:
    return [
        e.bytes_done
        for e in rec.events
        if e.step == "downloading" and e.path == "huge.safetensors" and 0 < e.bytes_done < size
    ]


async def test_a_big_file_reports_its_bytes_while_it_downloads(tmp_path: Path) -> None:
    hf = FakeHf({"huge.safetensors": HUGE})
    rec = Recorder()

    await make_loader(tmp_path, hf, progress=rec, progress_every_bytes=4 * MIB).load(hf.spec())

    assert mid_file_bytes(rec, len(HUGE)) == [4 * MIB, 8 * MIB]


async def test_a_slow_big_file_reports_every_few_seconds_whatever_the_bytes(
    tmp_path: Path,
) -> None:
    hf = FakeHf({"huge.safetensors": HUGE})
    rec = Recorder()
    clock = SteppingClock(6.0)  # every read lands more than 5 s after the one before

    await make_loader(tmp_path, hf, progress=rec, clock=clock).load(hf.spec())

    assert mid_file_bytes(rec, len(HUGE)) == [4 * MIB, 8 * MIB]


async def test_a_resumed_big_file_goes_back_to_downloading_once_bytes_flow(
    tmp_path: Path,
) -> None:
    hf = FakeHf({"huge.safetensors": HUGE})
    spec = hf.spec()
    folder = tmp_path / "data" / "models" / f"hf-{spec.merkle_root}"
    folder.mkdir(parents=True)
    (folder / "huge.safetensors.partial").write_bytes(HUGE[: 2 * MIB])
    rec = Recorder()

    await make_loader(tmp_path, hf, progress=rec, progress_every_bytes=4 * MIB).load(spec)

    steps = [e.step for e in rec.events if e.path == "huge.safetensors"]
    assert steps[0] == "download_resuming"
    assert steps[-1] == "downloading"  # repeats of the last event never say "resuming" again
    assert mid_file_bytes(rec, len(HUGE)) == [6 * MIB]


# ---- hash progress (out-of-step N1): a long re-hash moves, so it is never judged stuck ---------


def hashing(rec: Recorder) -> list[tuple[int | None, int | None, int | None, int | None]]:
    return [
        (e.bytes_hashed, e.bytes_to_hash, e.files_hashed, e.files_to_hash)
        for e in rec.events
        if e.step == "checking_disk"
    ]


async def test_a_rehash_reports_each_file_it_finishes(tmp_path: Path, hf: FakeHf) -> None:
    await make_loader(tmp_path, hf).load(hf.spec())
    rec = Recorder()
    total = sum(len(body) for body in hf.files.values())

    await make_loader(tmp_path, hf, progress=rec).load(hf.spec())

    seen = hashing(rec)
    assert seen[0] == (0, total, 0, 4)
    assert seen[-1] == (total, total, 4, 4)
    assert [files for _, _, files, _ in seen] == sorted(files for _, _, files, _ in seen)


async def test_a_rehash_reports_inside_a_big_file(tmp_path: Path) -> None:
    hf = FakeHf({"huge.safetensors": HUGE})
    await make_loader(tmp_path, hf).load(hf.spec())
    rec = Recorder()

    await make_loader(tmp_path, hf, progress=rec, hash_progress_bytes=4 * MIB).load(hf.spec())

    inside = [done for done, _, files, _ in hashing(rec) if files == 0 and done]
    assert inside == [4 * MIB, 8 * MIB]


async def test_verifying_after_a_download_says_every_byte_is_hashed(
    tmp_path: Path, hf: FakeHf
) -> None:
    """The per-file hashes were made while downloading; the root check is a few seconds."""
    rec = Recorder()
    total = sum(len(body) for body in hf.files.values())

    await make_loader(tmp_path, hf, progress=rec).load(hf.spec())

    [verifying] = [e for e in rec.events if e.step == "verifying"]
    assert (verifying.bytes_hashed, verifying.bytes_to_hash) == (total, total)
    assert (verifying.files_hashed, verifying.files_to_hash) == (4, 4)


# ---- reuse by content: files of another release already on disk (renamed repo, new commit) -----

NEW_COMMIT = "fedcba9876543210fedcba9876543210fedcba98"


def release_files(**changes: bytes) -> dict[str, bytes]:
    files = {
        "README.md": b"# tiny model\n",
        "config.json": b'{"model_type": "tiny"}',
        "model-00001.safetensors": BIG,
        "sub/tokenizer.json": b'{"v": 1}',
    }
    return {**files, **changes}


def folder(tmp_path: Path, root: str) -> Path:
    return tmp_path / "data" / "models" / f"hf-{root}"


async def load_old_release(tmp_path: Path) -> FakeHf:
    old = FakeHf(release_files())
    await make_loader(tmp_path, old).load(old.spec())
    return old


async def test_a_renamed_repo_at_the_same_commit_downloads_nothing(tmp_path: Path) -> None:
    """A new box process (image update) and the repo renamed: same files, same root, so the
    folder on disk is checked by hash and nothing downloads."""
    old = await load_old_release(tmp_path)
    renamed = FakeHf(release_files(), repo="acme/tiny-model-renamed")

    report = await make_loader(tmp_path, renamed).load(renamed.spec())

    assert renamed.spec().merkle_root == old.spec().merkle_root
    assert renamed.requests == [] and report.reused is True
    assert report.files == {f.path: f.sha256 for f in renamed.spec().manifest}


async def test_a_new_commit_that_changed_only_the_readme_downloads_only_the_readme(
    tmp_path: Path,
) -> None:
    old = await load_old_release(tmp_path)
    new = FakeHf(release_files(**{"README.md": b"# tiny model, now documented\n"}))
    new.commit = NEW_COMMIT
    spec = new.spec()

    report = await make_loader(tmp_path, new).load(spec)

    assert spec.merkle_root != old.spec().merkle_root
    assert {r[0] for r in new.requests} == {"README.md"}
    assert report.merkle_root == spec.merkle_root and report.linked_files == 3
    assert on_disk(tmp_path, spec.merkle_root) == new.files
    shard = "model-00001.safetensors"
    new_shard = folder(tmp_path, spec.merkle_root) / shard
    old_shard = folder(tmp_path, old.spec().merkle_root) / shard
    assert new_shard.stat().st_ino == old_shard.stat().st_ino  # a hard link: no copy
    assert on_disk(tmp_path, old.spec().merkle_root) == old.files  # the old folder is intact


async def test_a_changed_weight_file_is_downloaded_not_reused(tmp_path: Path) -> None:
    await load_old_release(tmp_path)
    changed = os.urandom(len(BIG) + 1)
    new = FakeHf(release_files(**{"model-00001.safetensors": changed}))
    new.commit = NEW_COMMIT
    spec = new.spec()

    await make_loader(tmp_path, new).load(spec)

    assert {r[0] for r in new.requests} == {"model-00001.safetensors"}
    assert on_disk(tmp_path, spec.merkle_root)["model-00001.safetensors"] == changed


async def test_a_file_of_the_right_size_but_another_hash_is_never_reused(tmp_path: Path) -> None:
    old = await load_old_release(tmp_path)
    same_size = bytes(len(BIG))
    new = FakeHf(release_files(**{"model-00001.safetensors": same_size}))
    new.commit = NEW_COMMIT
    spec = new.spec()

    report = await make_loader(tmp_path, new).load(spec)

    assert {r[0] for r in new.requests} == {"model-00001.safetensors"}
    assert on_disk(tmp_path, spec.merkle_root)["model-00001.safetensors"] == same_size
    assert report.linked_files == 3
    assert on_disk(tmp_path, old.spec().merkle_root) == old.files  # the donor is untouched


async def test_a_file_reused_under_another_path_is_matched_by_content(tmp_path: Path) -> None:
    old = await load_old_release(tmp_path)
    files = release_files()
    files["weights/model-00001.safetensors"] = files.pop("model-00001.safetensors")
    new = FakeHf(files)
    new.commit = NEW_COMMIT

    await make_loader(tmp_path, new).load(new.spec())

    assert new.requests == []
    assert on_disk(tmp_path, old.spec().merkle_root) == old.files


async def test_a_reused_load_still_refuses_when_the_root_does_not_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The root is recomputed from the hashes read, after reuse, exactly as after a download."""
    await load_old_release(tmp_path)
    new = FakeHf(release_files(**{"README.md": b"# changed\n"}))
    new.commit = NEW_COMMIT
    monkeypatch.setattr("trishool_miner.agent.weights.hf.merkle_root", lambda _files: "0" * 64)

    with pytest.raises(WeightsError) as err:
        await make_loader(tmp_path, new).load(new.spec())

    assert (err.value.code, err.value.path) == ("weights_mismatch", "merkle_root")


async def test_the_room_a_load_needs_counts_files_another_folder_can_give(
    tmp_path: Path,
) -> None:
    """Before the load, by size only (no hashing): the folders that hold matching files and the
    bytes they can give, so making room neither deletes them nor asks for their space."""
    old = await load_old_release(tmp_path)
    new = FakeHf(release_files(**{"README.md": b"# changed\n"}))
    new.commit = NEW_COMMIT

    donors = make_loader(tmp_path, new).donors(new.spec())

    reusable = sum(len(v) for k, v in old.files.items() if k != "README.md")
    assert donors == {f"hf-{old.spec().merkle_root}": reusable}
