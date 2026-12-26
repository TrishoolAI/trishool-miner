"""Hugging Face weights at a pinned commit onto the encrypted data disk, checked file by file.

Files live in `data_dir/models/hf-{merkle_root}/{path}` (under `models`, the folder the engine
reads through its read-only /weights mount), so a settings-only release (same root) reuses
them. Per file: a cached file of the right size whose SHA-256 matches is kept; a file missing
here but held, same size and same SHA-256, by another `hf-*` folder (a renamed repo, a commit
that changed only a README) is hard-linked in (reuse.py); anything else downloads into
`{path}.partial` and resumes from its length after a network error. A file whose hash is
wrong is deleted and fetched once more, then the load fails `weights_mismatch`. The root is
recomputed from the hashes actually read. Never logs a ticket or a token.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from trishool_miner.agent.logs import log_event
from trishool_miner.protocol.objects import WeightsFile, WeightsSpec

from .errors import WeightsError, disk_full_on_enospc
from .loader import (
    HASH_PROGRESS_BYTES,
    Hashing,
    ProgressEvent,
    Step,
    _has_size,
    _hash_file,
    hash_reporting,
)
from .merkle import merkle_root, validate_weights
from .reuse import donor_bytes, find_candidates, link_into
from .stall import StallWatch

log = logging.getLogger(__name__)

HF_BASE_URL = "https://huggingface.co"
TOKEN_EXCHANGE_PATH = "/oauth/token"  # noqa: S105 (a URL path, not a secret)
_READ_BUF = 4 * 1024 * 1024
# Progress inside one file, so a big shard never looks stalled (a 47 GB file froze the byte
# count for minutes): every this many bytes or seconds, whichever comes first.
_PROGRESS_EVERY_BYTES = 256 * 1024 * 1024
_PROGRESS_EVERY_S = 5.0
_MAX_BACKOFF_S = 60.0
# Tokens last 60 minutes; one this close to its end (45 minutes old) is replaced before the next
# request.
TOKEN_MARGIN_S = 15 * 60
# Fresh tokens in a row that Hugging Face refused before the load gives up.
MAX_TOKEN_REFRESHES = 3


@dataclass
class HfToken:
    value: str = field(repr=False)
    expires_at: float  # monotonic seconds


async def exchange_ticket(
    client: httpx.AsyncClient,
    ticket: str,
    repo: str,
    *,
    base_url: str = HF_BASE_URL,
    clock: Callable[[], float] = time.monotonic,
) -> HfToken:
    """Swap the OIDC ticket for a read-only token for `repo` (RFC 8693 token exchange, sent as
    JSON as Hugging Face's trusted-publisher endpoint takes it). The token lasts 60 minutes and
    has no refresh: a longer download swaps a new ticket."""
    body = {
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
        "subject_token_type": "urn:ietf:params:oauth:token-type:id_token",
        "subject_token": ticket,
        "resource": repo,
    }
    try:
        resp = await client.post(base_url + TOKEN_EXCHANGE_PATH, json=body)
    except httpx.TransportError as exc:
        raise WeightsError("hf_exchange_failed") from exc
    if resp.status_code != 200:
        raise WeightsError("hf_exchange_failed", str(resp.status_code))
    try:
        answer = resp.json()
        value = answer["access_token"]
        expires_in = int(answer.get("expires_in", 3600))
    except (ValueError, KeyError, TypeError) as exc:
        raise WeightsError("hf_exchange_failed") from exc
    if not isinstance(value, str) or not value:
        raise WeightsError("hf_exchange_failed")
    return HfToken(value, clock() + expires_in)


class TicketTokens:
    """Hugging Face tokens for one private load. `get_ticket()` returns a fresh OIDC ticket
    (the first from the load's proof, later ones by asking the platform again)."""

    def __init__(
        self,
        repo: str,
        get_ticket: Callable[[], Awaitable[str]],
        exchange: Callable[[str, str], Awaitable[HfToken]],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._repo = repo
        self._get_ticket = get_ticket
        self._exchange = exchange
        self._clock = clock
        self._token: HfToken | None = None
        self._lock = asyncio.Lock()
        self.refreshes = 0

    async def header(self) -> dict[str, str]:
        async with self._lock:
            token = self._token
            if token is None or token.expires_at - self._clock() < TOKEN_MARGIN_S:
                token = await self._renew()
            return {"Authorization": f"Bearer {token.value}"}

    async def refused(self, used: dict[str, str]) -> None:
        """Hugging Face refused `used`: get a new token, unless another file already did."""
        async with self._lock:
            current = self._token and f"Bearer {self._token.value}"
            if current != used.get("Authorization"):
                return
            self.refreshes += 1
            if self.refreshes > MAX_TOKEN_REFRESHES:
                raise WeightsError("hf_access_denied")
            await self._renew()

    async def renew_now(self) -> None:
        """A stalled download: start again from a new grant."""
        async with self._lock:
            await self._renew()

    def succeeded(self) -> None:
        self.refreshes = 0

    async def _renew(self) -> HfToken:
        self._token = await self._exchange(await self._get_ticket(), self._repo)
        return self._token


@dataclass
class HfReport:
    merkle_root: str
    files: dict[str, str] = field(default_factory=dict)
    reused: bool = False
    # Files hard-linked from another release's folder, and their bytes.
    linked_files: int = 0
    linked_bytes: int = 0


class _CorruptError(Exception):
    """The downloaded bytes are not the file the manifest names."""


class _RetryError(Exception):
    """Transient failure (5xx, 429, truncated body)."""


class _RefusedError(Exception):
    """Hugging Face answered 401/403 to this token."""


class HfLoader:
    def __init__(
        self,
        data_dir: Path,
        http: httpx.AsyncClient | None = None,
        progress: Callable[[ProgressEvent], Awaitable[None]] | None = None,
        *,
        base_url: str = HF_BASE_URL,
        concurrency: int = 4,
        max_network_retries: int = 30,
        retry_backoff_s: float = 1.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        progress_every_bytes: int = _PROGRESS_EVERY_BYTES,
        hash_progress_bytes: int = HASH_PROGRESS_BYTES,
    ) -> None:
        self.data_dir = Path(data_dir)
        self._http = http
        self._progress = progress
        self._base_url = base_url.rstrip("/")
        self._concurrency = concurrency
        self.max_network_retries = max_network_retries
        self.retry_backoff_s = retry_backoff_s
        self._sleep = sleep
        self._clock = clock
        self._progress_every_bytes = progress_every_bytes
        self._watch = StallWatch(clock)
        # Roots this process downloaded or re-hashed in full: reused without reading again.
        self._verified: set[str] = set()
        self._done = 0
        self._total = 0
        self._files_done = 0
        self._files_total = 0
        self._hash_progress_bytes = hash_progress_bytes
        self._hashing: Hashing | None = None

    def model_dir(self, root: str) -> Path:
        # Under `models`: the engine only reads weights through its read-only /weights mount
        # (the data volume's `models` subpath). `hf-` keeps it apart from release-id folders.
        return self.data_dir / "models" / f"hf-{root}"

    async def _emit_hashing(self) -> None:
        await self._emit("checking_disk")

    async def _emit(self, step: Step, path: str | None = None) -> None:
        if self._progress is not None:
            await self._progress(
                ProgressEvent(
                    step,
                    self._done,
                    self._total,
                    path,
                    self._files_done,
                    self._files_total,
                    **(self._hashing.fields() if self._hashing else {}),
                )
            )

    # ---- public API -------------------------------------------------------------------------

    async def load(self, spec: WeightsSpec, tokens: TicketTokens | None = None) -> HfReport:
        validate_weights(spec)
        root_dir = self.model_dir(spec.merkle_root)
        root_dir.mkdir(parents=True, exist_ok=True)
        self._total = sum(f.size for f in spec.manifest)
        self._files_total = len(spec.manifest)
        self._done = 0
        self._files_done = 0
        self._watch = StallWatch(self._clock)
        self._hashing = None
        report = HfReport(spec.merkle_root)

        if spec.merkle_root in self._verified and self._sizes_match(root_dir, spec.manifest):
            report.files = {f.path: f.sha256 for f in spec.manifest}
            report.reused = True
            self._done, self._files_done = self._total, self._files_total
            await self._emit("weights_reused")
            return report

        todo = await self._check_cached(root_dir, spec.manifest, report)
        if todo:
            todo = await self._reuse_other_folders(root_dir, todo, report)
        need = sum(f.size for f in todo)
        if need and shutil.disk_usage(root_dir).free < need:
            raise WeightsError("disk_full")

        if todo:
            own = self._http is None
            client = self._http or httpx.AsyncClient(
                timeout=httpx.Timeout(60.0, connect=15.0), follow_redirects=True
            )
            try:
                with disk_full_on_enospc():
                    await self._download_all(client, spec, root_dir, todo, tokens, report)
            finally:
                if own:
                    await client.aclose()

        if todo:
            # The per-file hashes were made while downloading: the root check reads nothing.
            self._hashing = Hashing(self._total, self._files_total)
            self._hashing.bytes, self._hashing.files = self._total, self._files_total
            await self._emit("verifying")
        actual = merkle_root([(f.path, report.files[f.path]) for f in spec.manifest])
        if actual != spec.merkle_root:
            raise WeightsError("weights_mismatch", "merkle_root")
        self._verified.add(spec.merkle_root)
        report.reused = not todo
        await self._emit("weights_reused" if report.reused else "weights_verified")
        return report

    def donors(self, spec: WeightsSpec) -> dict[str, int]:
        """{other folder: bytes} it could give this release, by size only (nothing is read):
        making room keeps these folders and does not ask for their space."""
        root_dir = self.model_dir(spec.merkle_root)
        missing = [f for f in spec.manifest if not _has_size(root_dir / f.path, f.size)]
        candidates = find_candidates(self.data_dir / "models", root_dir.name, missing)
        return donor_bytes(candidates, missing)

    def on_disk(self, spec: WeightsSpec) -> bool:
        """Every file of the release is on disk at its size (hashes are checked by `load`)."""
        return self._sizes_match(self.model_dir(spec.merkle_root), spec.manifest)

    # ---- cache ------------------------------------------------------------------------------

    @staticmethod
    def _sizes_match(root_dir: Path, files: list[WeightsFile]) -> bool:
        for f in files:
            p = root_dir / f.path
            if not p.is_file() or p.stat().st_size != f.size:
                return False
        return True

    async def _check_cached(
        self, root_dir: Path, files: list[WeightsFile], report: HfReport
    ) -> list[WeightsFile]:
        """Size first (cheap), then the full hash in a few threads, reporting each file and each
        `hash_progress_bytes` inside one. Wrong files are deleted."""
        limit = asyncio.Semaphore(self._concurrency)
        todo: list[WeightsFile] = []
        same_size = [f for f in files if _has_size(root_dir / f.path, f.size)]
        same_size_paths = {f.path for f in same_size}
        hashing = self._hashing = Hashing(sum(f.size for f in same_size), len(same_size))

        async def check(f: WeightsFile) -> None:
            final = root_dir / f.path
            if not final.is_file():
                todo.append(f)
                return
            if f.path in same_size_paths:
                async with limit:
                    digest = await hash_reporting(
                        final, f.size, hashing, self._hash_progress_bytes, self._emit_hashing
                    )
                if digest == f.sha256:
                    report.files[f.path] = digest
                    self._done += f.size
                    self._files_done += 1
                    return
            log.debug("cached file failed check, removing: %s", f.path)
            final.unlink()
            todo.append(f)

        if any((root_dir / f.path).is_file() for f in files):
            await self._emit("checking_disk")
        await asyncio.gather(*(check(f) for f in files))
        return sorted(todo, key=lambda f: f.path.encode())

    async def _reuse_other_folders(
        self, root_dir: Path, todo: list[WeightsFile], report: HfReport
    ) -> list[WeightsFile]:
        """Hard-link files another release already has, each only after its SHA-256 matches
        (a donor file is read at most once per load). What is left still downloads."""
        candidates = await asyncio.to_thread(
            find_candidates, self.data_dir / "models", root_dir.name, todo
        )
        if not candidates:
            return todo
        firsts = [f for f in todo if f.path in candidates]
        hashing = self._hashing = Hashing(sum(f.size for f in firsts), len(firsts))
        limit = asyncio.Semaphore(self._concurrency)
        digests: dict[tuple[int, int], str] = {}
        left: list[WeightsFile] = []

        async def digest_of(path: Path, size: int) -> str:
            stat = path.stat()  # noqa: ASYNC240
            key = (stat.st_dev, stat.st_ino)
            if key not in digests:
                digests[key] = await hash_reporting(
                    path, size, hashing, self._hash_progress_bytes, self._emit_hashing
                )
            return digests[key]

        async def reuse(f: WeightsFile) -> None:
            for tried, (_folder, path) in enumerate(candidates.get(f.path, [])):
                if tried:
                    hashing.to_hash += f.size
                async with limit:
                    digest = await digest_of(path, f.size)
                if digest == f.sha256 and await asyncio.to_thread(
                    link_into, path, root_dir / f.path
                ):
                    report.files[f.path] = digest
                    report.linked_files += 1
                    report.linked_bytes += f.size
                    self._done += f.size
                    self._files_done += 1
                    return
            left.append(f)

        await self._emit("checking_disk")
        await asyncio.gather(*(reuse(f) for f in todo))
        if report.linked_files:
            log_event(
                log, "weights_files_linked", count=report.linked_files, bytes=report.linked_bytes
            )
        return sorted(left, key=lambda f: f.path.encode())

    # ---- download ---------------------------------------------------------------------------

    async def _download_all(
        self,
        client: httpx.AsyncClient,
        spec: WeightsSpec,
        root_dir: Path,
        todo: list[WeightsFile],
        tokens: TicketTokens | None,
        report: HfReport,
    ) -> None:
        limit = asyncio.Semaphore(self._concurrency)

        async def one(f: WeightsFile) -> None:
            async with limit:
                report.files[f.path] = await self._fetch_file(client, spec, root_dir, f, tokens)
                self._files_done += 1
                await self._emit("downloading", f.path)

        tasks = [asyncio.create_task(one(f)) for f in todo]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def _url(self, spec: WeightsSpec, path: str) -> str:
        return f"{self._base_url}/{spec.repo}/resolve/{spec.commit}/{path}"

    async def _fetch_file(
        self,
        client: httpx.AsyncClient,
        spec: WeightsSpec,
        root_dir: Path,
        f: WeightsFile,
        tokens: TicketTokens | None,
    ) -> str:
        final = root_dir / f.path
        final.parent.mkdir(parents=True, exist_ok=True)
        partial = final.with_name(final.name + ".partial")
        before = self._done
        for attempt in (1, 2):
            try:
                await self._download(client, self._url(spec, f.path), f, partial, tokens)
            except _CorruptError:
                partial.unlink(missing_ok=True)
                self._done = before
                if attempt == 2:
                    raise WeightsError("weights_mismatch", f.path) from None
                log.warning("file hash mismatch, downloading again: %s", f.path)
                await self._emit("retrying_file", f.path)
                continue
            os.replace(partial, final)
            return f.sha256
        raise AssertionError("unreachable")

    async def _download(
        self,
        client: httpx.AsyncClient,
        url: str,
        f: WeightsFile,
        partial: Path,
        tokens: TicketTokens | None,
    ) -> None:
        failures = 0
        partial.touch()  # noqa: ASYNC240
        self._done += partial.stat().st_size  # noqa: ASYNC240
        while True:
            have = partial.stat().st_size  # noqa: ASYNC240
            if have > f.size:
                raise _CorruptError
            if have == f.size:
                break
            headers = await tokens.header() if tokens is not None else {}
            try:
                await self._stream(client, url, partial, have, headers, f)
                failures = 0
                if tokens is not None:
                    tokens.succeeded()
            except _RefusedError:
                if tokens is None:
                    raise WeightsError("hf_access_denied", f.path) from None
                await tokens.refused(headers)
            except (httpx.TransportError, _RetryError) as exc:
                if self._watch.stalled():
                    await self._watch.on_stall(tokens.renew_now if tokens else None, f.path)
                    failures = 0
                    await self._emit("download_stalled", f.path)
                    continue
                failures += 1
                if failures > self.max_network_retries:
                    raise WeightsError("weights_download_failed", f.path) from exc
                log.debug("network error on %s (%d): %s", f.path, failures, type(exc).__name__)
                await self._emit("download_resuming", f.path)
                await self._sleep(min(self.retry_backoff_s * 2 ** (failures - 1), _MAX_BACKOFF_S))
        if await asyncio.to_thread(_hash_file, partial) != f.sha256:
            raise _CorruptError

    async def _stream(
        self,
        client: httpx.AsyncClient,
        url: str,
        partial: Path,
        start: int,
        auth: dict[str, Any],
        f: WeightsFile,
    ) -> None:
        """Append bytes from `start` to the partial file. A server that ignores the range
        (200 to a ranged request) restarts the file from zero. A short body is a retry; the
        bytes it brought stay for the next attempt."""
        path = f.path
        headers = dict(auth)
        if start:
            headers["Range"] = f"bytes={start}-"
        async with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code in (401, 403):
                raise _RefusedError
            if resp.status_code >= 500 or resp.status_code == 429:
                raise _RetryError(str(resp.status_code))
            if resp.status_code == 200:
                self._done -= start
                start = 0
            elif resp.status_code != 206 or not start:
                raise WeightsError("weights_download_failed", path)
            await self._emit("download_resuming" if start else "downloading", path)
            with partial.open("r+b" if start else "wb") as fh:
                fh.seek(start)
                fh.truncate()
                written = 0
                reported_bytes, reported_at = self._done, self._clock()
                async for part in resp.aiter_bytes(_READ_BUF):
                    written += len(part)
                    if start + written > f.size:
                        raise _CorruptError
                    self._watch.progressed()
                    fh.write(part)
                    self._done += len(part)
                    now = self._clock()
                    if (
                        self._done - reported_bytes >= self._progress_every_bytes
                        or now - reported_at >= _PROGRESS_EVERY_S
                    ):
                        reported_bytes, reported_at = self._done, now
                        await self._emit("downloading", path)
                fh.flush()
                os.fsync(fh.fileno())
        if start + written < f.size:
            raise _RetryError("truncated body")
