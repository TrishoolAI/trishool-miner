from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest

from trishool_miner.agent.weights.cli import encrypt_dir

CHUNK = 1024
BASE = "https://cdn.test/rel"
RID = "rel-1"


@dataclass
class Server:
    root: Path
    requests: list[tuple[str, int]] = field(default_factory=list)  # (path, range start)
    fail: Callable[[str, int, int], Any] | None = None  # (path, start, nth_request) -> action
    tamper: dict[str, bytes] = field(default_factory=dict)
    n: int = 0
    # Signed links: when set, a request needs one of these X-Goog-Signature values (else 403).
    signatures: set[str] | None = None
    issued: int = 0

    def sign(self, manifest: dict[str, Any]) -> dict[str, str]:
        """A fresh set of signed links, one per file, valid until `expire` is called."""
        self.issued += 1
        sig = f"sig{self.issued}deadbeef"
        if self.signatures is None:
            self.signatures = set()
        self.signatures.add(sig)
        return {
            f["path"]: f"https://storage.test/rel/{f['path']}.wenc?X-Goog-Signature={sig}"
            for f in manifest["files"]
        }

    def expire(self) -> None:
        self.signatures = set()

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.n += 1
        signature = request.url.params.get("X-Goog-Signature")
        if self.signatures is not None and signature not in self.signatures:
            return httpx.Response(403)
        path = request.url.path.removeprefix("/rel/")
        rng = request.headers["Range"].removeprefix("bytes=")
        start, end = (int(x) for x in rng.split("-"))
        self.requests.append((path, start))
        if self.fail is not None:
            action = self.fail(path, start, self.n)
            if action == "503":
                return httpx.Response(503)
            if action == "404":
                return httpx.Response(404)
            if action == "drop":
                raise httpx.ConnectError("boom", request=request)
        data = self.tamper.get(path) or (self.root / path).read_bytes()
        return httpx.Response(206, content=data[start : end + 1])

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))


@dataclass
class Published:
    manifest: dict[str, Any]
    data_key: bytes
    src: Path
    out: Path
    server: Server


@pytest.fixture
def published(tmp_path: Path) -> Published:
    src, out = tmp_path / "src", tmp_path / "out"
    (src / "sub").mkdir(parents=True)
    (src / "a.bin").write_bytes(os.urandom(CHUNK * 5 + 100))
    (src / "sub" / "exact.bin").write_bytes(os.urandom(CHUNK * 3))
    (src / "empty.txt").write_bytes(b"")
    (src / "tiny.json").write_bytes(b"{}")
    key = os.urandom(32)
    out.mkdir()
    manifest = encrypt_dir(src, out, RID, BASE, CHUNK, key, None)
    return Published(manifest, key, src, out, Server(out))
