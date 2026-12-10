"""Resumable, streaming download + decrypt of wenc v1 weights onto the encrypted data disk.

Plaintext goes to `data_dir/models/{files_id}/{path}`, where `files_id` is the release whose
ciphertext this is (a settings-only release names its parent, so the files are reused).
Ciphertext comes from the public base URL or from signed links (links.py), never logged.
Per file: cache hit (sha256 matches) -> skip; else chunk-by-chunk HTTP Range download into
`{path}.partial` with a `{path}.partial.json` sidecar (chunks done, salt, size), so an
interrupted download resumes at the next chunk. A corrupt file (GCM failure / hash mismatch) is
deleted and fetched once more; a second failure raises WeightsError('weights_hash_mismatch').
Never logs key material.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial as partial_fn
from pathlib import Path
from typing import Any, Literal, TypeVar

import httpx

from trishool_miner.protocol.objects import ManifestFile, WeightHashes

from .errors import WeightsError, disk_full_on_enospc
from .format import (
    HEADER_SIZE,
    Header,
    chunk_offset,
    chunk_wire_len,
    decrypt_chunk,
    derive_file_key,
    unpack_header,
)
from .links import BaseUrlLinks, Links
from .manifest import manifest_hash, validate_manifest
from .stall import StallWatch

log = logging.getLogger(__name__)

Step = Literal[
    "downloading",
    "download_resuming",
    "checking_disk",
    "verifying",
    "ready",
    "retrying_file",
    "weights_verified",
    "weights_reused",
    "download_stalled",
]
_READ_BUF = 4 * 1024 * 1024
_MAX_BACKOFF_S = 60.0
T = TypeVar("T")


@dataclass(frozen=True)
class ProgressEvent:
    step: Step
    bytes_done: int
    bytes_total: int
    path: str | None = None
    # Hugging Face loads: files whose hash matched so far, of how many.
    files_done: int | None = None
    files_total: int | None = None
    # A re-hash of files already on disk (checking_disk, verifying): what has been read so far.
    bytes_hashed: int | None = None
    bytes_to_hash: int | None = None
    files_hashed: int | None = None
    files_to_hash: int | None = None


@dataclass
class WeightReport:
    manifest_hash: str
    files: dict[str, str] = field(default_factory=dict)

    def to_message(self) -> WeightHashes:
        return WeightHashes(manifest_hash=self.manifest_hash, files=dict(self.files))


class _CorruptError(Exception):
    """Downloaded file is corrupt (bad tag, header, size or hash)."""


class _RetryError(Exception):
    """Transient failure (5xx, truncated body)."""


class _RefusedError(Exception):
    """Storage refused the link (400/401/403): expired or revoked."""


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while buf := fh.read(_READ_BUF):
            h.update(buf)
    return h.hexdigest()


def _hash_piece(digest: Any, fh: Any, limit: int) -> int:
    read = 0
    while read < limit and (buf := fh.read(min(_READ_BUF, limit - read))):
        digest.update(buf)
        read += len(buf)
    return read


async def hash_file_in_pieces(
    path: Path, size: int, piece_bytes: int, on_piece: Callable[[int], Awaitable[None]]
) -> str:
    """SHA-256 of a `size`-byte file, read in a worker thread `piece_bytes` at a time. After
    each piece that leaves more to read, `on_piece(bytes read)`: a long re-hash shows it moves."""
    digest = hashlib.sha256()
    seen = 0
    fh = await asyncio.to_thread(path.open, "rb")
    try:
        while read := await asyncio.to_thread(_hash_piece, digest, fh, piece_bytes):
            seen += read
            if seen < size:
                await on_piece(read)
    finally:
        await asyncio.to_thread(fh.close)
    return digest.hexdigest()


# A re-hash of files on disk reports at least this often inside one file (out-of-step N1).
HASH_PROGRESS_BYTES = 1024**3


@dataclass
class Hashing:
    """A re-hash in progress: bytes and files read so far, of how many."""

    to_hash: int
    files_to_hash: int
    bytes: int = 0
    files: int = 0

    def fields(self) -> dict[str, int]:
        return {
            "bytes_hashed": self.bytes,
            "bytes_to_hash": self.to_hash,
            "files_hashed": self.files,
            "files_to_hash": self.files_to_hash,
        }


async def hash_reporting(
    path: Path,
    size: int,
    hashing: Hashing,
    piece_bytes: int,
    report: Callable[[], Awaitable[None]],
) -> str:
    """Hash one cached file, moving `hashing` inside it (every `piece_bytes`) and at its end,
    and calling `report` after each move."""
    reported = 0

    async def moved(read: int) -> None:
        nonlocal reported
        reported += read
        hashing.bytes += read
        await report()

    digest = await hash_file_in_pieces(path, size, piece_bytes, moved)
    hashing.bytes += size - reported
    hashing.files += 1
    await report()
    return digest


def _has_size(path: Path, size: int) -> bool:
    return path.is_file() and path.stat().st_size == size


def _hash_prefix(path: Path, nbytes: int) -> Any:
    h = hashlib.sha256()
    left = nbytes
    with path.open("rb") as fh:
        while left > 0 and (buf := fh.read(min(_READ_BUF, left))):
            h.update(buf)
            left -= len(buf)
    return h


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class WeightsLoader:
    def __init__(
        self,
        data_dir: Path,
        http: httpx.AsyncClient | None = None,
        progress: Callable[[ProgressEvent], Awaitable[None]] | None = None,
        max_network_retries: int = 30,
        retry_backoff_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        hash_progress_bytes: int = HASH_PROGRESS_BYTES,
    ) -> None:
        self.data_dir = Path(data_dir)
        self._http = http
        self._progress = progress
        # Enough retries that the stall rule (10 minutes without bytes) decides first.
        self.max_network_retries = max_network_retries
        self.retry_backoff_s = retry_backoff_s
        self._clock = clock
        self._watch = StallWatch(clock)
        self._done = 0
        self._total = 0
        self._files_done = 0
        self._files_total = 0
        self._hash_progress_bytes = hash_progress_bytes
        self._hashing: Hashing | None = None
        self._path: str | None = None

    # ---- helpers ----------------------------------------------------------------------------

    def model_dir(self, release_id: str) -> Path:
        return self.data_dir / "models" / release_id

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

    async def _emit_hashing(self) -> None:
        await self._emit("checking_disk", self._path)

    async def _retrying(self, op: Callable[[str], Awaitable[T]], path: str, links: Links) -> T:
        """`op(url)` with the file's current link: a refused link is renewed, network errors
        back off and retry."""
        failures = 0
        while True:
            url = await links.url(path)
            try:
                result = await op(url)
                links.succeeded()
                return result
            except _RefusedError:
                await links.refused(path, url)
            except (httpx.TransportError, _RetryError) as exc:
                if self._watch.stalled():
                    await self._watch.on_stall(links.renew_now, path)
                    failures = 0
                    await self._emit("download_stalled", path)
                    continue
                failures += 1
                if failures > self.max_network_retries:
                    raise WeightsError("weights_download_failed", path) from exc
                log.debug("network error on %s (%d): %s", path, failures, type(exc).__name__)
                await self._emit("download_resuming", path)
                delay = min(self.retry_backoff_s * 2 ** (failures - 1), _MAX_BACKOFF_S)
                await asyncio.sleep(delay)

    async def _get_range(
        self, client: httpx.AsyncClient, path: str, start: int, n: int, url: str
    ) -> bytes:
        headers = {"Range": f"bytes={start}-{start + n - 1}"}
        async with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code >= 500:
                raise _RetryError(str(resp.status_code))
            if resp.status_code in (400, 401, 403):
                raise _RefusedError
            if resp.status_code != 206:
                raise WeightsError("weights_download_failed", path)
            buf = bytearray()
            async for part in resp.aiter_bytes():
                self._watch.progressed()
                buf += part
                if len(buf) > n:
                    raise _RetryError("oversized body")
        if len(buf) != n:
            raise _RetryError("truncated body")
        return bytes(buf)

    # ---- public API -------------------------------------------------------------------------

    async def verify_cached(self, manifest: dict[str, Any]) -> WeightReport:
        """Re-hash files present on disk (report actual hashes; missing files are omitted)."""
        m = validate_manifest(manifest)
        root = self.model_dir(m.model_release_id)
        report = WeightReport(manifest_hash(manifest))
        for f in m.files:
            p = root / f.path
            if p.is_file():
                report.files[f.path] = await asyncio.to_thread(_hash_file, p)
        return report

    async def load(
        self,
        manifest: dict[str, Any],
        data_key: bytes,
        *,
        links: Links | None = None,
        files_id: str | None = None,
    ) -> WeightReport:
        """`links` default to the manifest's public base URL; `files_id` to its release id."""
        m = validate_manifest(manifest)
        if len(data_key) != 32:
            raise WeightsError("key_unwrap_failed")
        rid = files_id or m.model_release_id
        root = self.model_dir(rid)
        root.mkdir(parents=True, exist_ok=True)
        self._total = sum(f.size for f in m.files)
        self._done = 0
        self._files_total = len(m.files)
        self._files_done = 0
        self._watch = StallWatch(self._clock)
        report = WeightReport(manifest_hash(manifest))

        # Pass 1: re-check files already on disk, reporting as the hash moves (out-of-step N1).
        todo: list[ManifestFile] = []
        same_size = [f for f in m.files if _has_size(root / f.path, f.size)]
        same_size_paths = {f.path for f in same_size}
        self._hashing = Hashing(sum(f.size for f in same_size), len(same_size))
        for f in m.files:
            final = root / f.path
            if final.is_file():
                self._path = f.path
                await self._emit("checking_disk", f.path)
                if f.path in same_size_paths and (
                    await hash_reporting(
                        final, f.size, self._hashing, self._hash_progress_bytes, self._emit_hashing
                    )
                    == f.sha256
                ):
                    report.files[f.path] = f.sha256
                    self._done += f.size
                    self._files_done += 1
                    continue
                log.debug("cached file failed check, removing: %s", f.path)
                final.unlink()
            todo.append(f)

        self._hashing, self._path = None, None

        # Disk space for what is left.
        need = sum(f.size for f in todo)
        if need and shutil.disk_usage(root).free < need:
            raise WeightsError("disk_full")

        own = self._http is None
        client = self._http or httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=15.0))
        try:
            links = links or BaseUrlLinks(m.ciphertext_base_url)
            with disk_full_on_enospc():
                for f in todo:
                    report.files[f.path] = await self._fetch_file(
                        client, links, rid, f, m.chunk_size, data_key, root
                    )
                    self._files_done += 1
        finally:
            if own:
                await client.aclose()
        await self._emit("ready")
        return report

    # ---- per-file ---------------------------------------------------------------------------

    async def _fetch_file(
        self,
        client: httpx.AsyncClient,
        links: Links,
        rid: str,
        f: ManifestFile,
        chunk_size: int,
        data_key: bytes,
        root: Path,
    ) -> str:
        final = root / f.path
        final.parent.mkdir(parents=True, exist_ok=True)
        before = self._done
        for attempt in (1, 2):
            try:
                await self._download(client, links, rid, f, chunk_size, data_key, final)
                return f.sha256
            except _CorruptError:
                self._cleanup(final)
                self._done = before
                if attempt == 2:
                    raise WeightsError("weights_hash_mismatch", f.path) from None
                log.warning("corrupt file, downloading again: %s", f.path)
                await self._emit("retrying_file", f.path)
        raise AssertionError("unreachable")

    @staticmethod
    def _paths(final: Path) -> tuple[Path, Path]:
        return final.with_name(final.name + ".partial"), final.with_name(
            final.name + ".partial.json"
        )

    def _cleanup(self, final: Path) -> None:
        for p in self._paths(final):
            p.unlink(missing_ok=True)

    async def _download(
        self,
        client: httpx.AsyncClient,
        links: Links,
        rid: str,
        f: ManifestFile,
        chunk_size: int,
        data_key: bytes,
        final: Path,
    ) -> None:
        partial, sidecar = self._paths(final)
        raw = await self._retrying(
            partial_fn(self._get_range, client, f.path, 0, HEADER_SIZE), f.path, links
        )
        try:
            header = unpack_header(raw)
        except WeightsError:
            raise _CorruptError from None
        if header.chunk_size != chunk_size or header.plaintext_size != f.size:
            raise _CorruptError
        if header.num_chunks != f.chunks:
            raise _CorruptError
        key = derive_file_key(data_key, header.file_salt, rid, f.path)

        done, sha = await self._resume_state(header, partial, sidecar)
        if done == 0:
            partial.write_bytes(b"")
        self._done += min(done * chunk_size, f.size)
        await self._emit("downloading" if done == 0 else "download_resuming", f.path)

        with partial.open("r+b") as fh:
            fh.seek(min(done * chunk_size, f.size))
            for i in range(done, header.num_chunks):
                n = chunk_wire_len(header, i)
                off = chunk_offset(i, chunk_size)
                blob = await self._retrying(
                    partial_fn(self._get_range, client, f.path, off, n), f.path, links
                )
                is_last = i == header.num_chunks - 1
                try:
                    plain = await asyncio.to_thread(
                        self._process_chunk, fh, sha, key, rid, f.path, i, is_last, blob
                    )
                except WeightsError:
                    raise _CorruptError from None
                self._done += len(plain)
                await asyncio.to_thread(
                    _write_atomic,
                    sidecar,
                    json.dumps(
                        {
                            "chunks_done": i + 1,
                            "file_salt": header.file_salt.hex(),
                            "plaintext_size": header.plaintext_size,
                            "chunk_size": chunk_size,
                        }
                    ).encode(),
                )
                await self._emit("downloading", f.path)
            fh.flush()
            os.fsync(fh.fileno())
        if sha.hexdigest() != f.sha256:
            raise _CorruptError
        os.replace(partial, final)
        sidecar.unlink(missing_ok=True)

    @staticmethod
    def _process_chunk(
        fh: Any,
        sha: Any,
        key: bytes,
        rid: str,
        path: str,
        i: int,
        is_last: bool,
        blob: bytes,
    ) -> bytes:
        plain = decrypt_chunk(key, rid, path, i, is_last, blob)
        fh.write(plain)
        fh.flush()
        os.fsync(fh.fileno())
        sha.update(plain)
        return plain

    async def _resume_state(self, header: Header, partial: Path, sidecar: Path) -> tuple[int, Any]:
        """Return (chunks already done, running sha256 of that prefix); truncates the partial."""
        try:
            meta = json.loads(sidecar.read_text())  # noqa: ASYNC240
            done = int(meta["chunks_done"])
            ok = (
                meta["file_salt"] == header.file_salt.hex()
                and meta["plaintext_size"] == header.plaintext_size
                and meta["chunk_size"] == header.chunk_size
                and 0 < done <= header.num_chunks
                and partial.is_file()  # noqa: ASYNC240
            )
        except (OSError, ValueError, KeyError, TypeError):
            ok = False
            done = 0
        if ok:
            prefix = min(done * header.chunk_size, header.plaintext_size)
            if partial.stat().st_size >= prefix:  # noqa: ASYNC240
                with partial.open("r+b") as fh:
                    fh.truncate(prefix)
                sha = await asyncio.to_thread(_hash_prefix, partial, prefix)
                return done, sha
        self._cleanup(partial.with_name(partial.name.removesuffix(".partial")))
        return 0, hashlib.sha256()
