"""A fake Hugging Face for the box's tests: `resolve` downloads (with ranges) at one commit, and
the OIDC token exchange. No network: it is an httpx MockTransport handler."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from trishool_miner.agent.weights import merkle_root
from trishool_miner.protocol.objects import WeightsSpec

REPO = "acme/tiny-model"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


@dataclass
class FakeHf:
    files: dict[str, bytes]
    repo: str = REPO
    commit: str = COMMIT
    private: bool = False
    refuse_all: bool = False  # private: every token is refused (access was taken away)
    # Gated: the exchange expects this account as `resource` (a token for gated repos it can read).
    account: str = "trishool-hf"
    # Tickets the exchange accepts, and the tokens it has handed out (each valid until revoked).
    tickets: set[str] = field(default_factory=set)
    tokens: list[str] = field(default_factory=list)
    revoked: set[str] = field(default_factory=set)
    expires_in: int = 3600
    exchange_status: int = 200
    tamper: dict[str, bytes] = field(default_factory=dict)  # served instead of the real bytes
    tamper_times: int = 1_000_000  # how many downloads of a tampered file stay tampered
    # (path, start, nth request) -> "503" | "drop" | ("short", n) | None
    fail: Callable[[str, int, int], Any] | None = None
    ignore_range: bool = False
    requests: list[tuple[str, int, str | None]] = field(default_factory=list)  # path, start, auth
    exchanges: list[dict[str, Any]] = field(default_factory=list)
    n: int = 0

    def spec(self, source: str | None = None) -> WeightsSpec:
        paths = sorted(self.files, key=str.encode)
        manifest = [
            {
                "path": p,
                "size": len(self.files[p]),
                "sha256": hashlib.sha256(self.files[p]).hexdigest(),
            }
            for p in paths
        ]
        root = merkle_root([(m["path"], m["sha256"]) for m in manifest])
        body: dict[str, Any] = {
            "source": source or ("hf_private" if self.private else "hf_public"),
            "repo": self.repo,
            "commit": self.commit,
            "merkle_root": root,
            "manifest": manifest,
        }
        if body["source"] == "hf_gated":
            body["resource"] = self.account
        return WeightsSpec.model_validate(body)

    def downloads(self, path: str) -> list[tuple[str, int, str | None]]:
        return [r for r in self.requests if r[0] == path]

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "huggingface.co", request.url
        if request.url.path == "/oauth/token":
            return self._exchange(request)
        prefix = f"/{self.repo}/resolve/{self.commit}/"
        assert request.url.path.startswith(prefix), request.url.path
        path = request.url.path.removeprefix(prefix)
        self.n += 1
        auth = request.headers.get("Authorization")
        rng = request.headers.get("Range")
        start = int(rng.removeprefix("bytes=").rstrip("-")) if rng else 0
        self.requests.append((path, start, auth))
        if self.private:
            token = (auth or "").removeprefix("Bearer ")
            if self.refuse_all or token not in self.tokens or token in self.revoked:
                return httpx.Response(401)
        data = self.files.get(path)
        if data is None:
            return httpx.Response(404)
        if path in self.tamper and self.tamper_times > 0:
            self.tamper_times -= 1
            data = self.tamper[path]
        action = self.fail(path, start, self.n) if self.fail is not None else None
        if action == "503":
            return httpx.Response(503)
        if action == "drop":
            raise httpx.ReadError("connection reset", request=request)
        if self.ignore_range or not rng:
            body, status = data, 200
        else:
            body, status = data[start:], 206
        if isinstance(action, tuple) and action[0] == "short":
            body = body[: action[1]]
        return httpx.Response(status, content=body)

    def _exchange(self, request: httpx.Request) -> httpx.Response:
        if request.headers.get("content-type") != "application/json":
            return httpx.Response(400, json={"error": "invalid_request"})
        form = json.loads(request.content)
        self.exchanges.append(form)
        if self.exchange_status != 200:
            return httpx.Response(self.exchange_status, json={"error": "invalid_grant"})
        ok = (
            form.get("grant_type") == "urn:ietf:params:oauth:grant-type:token-exchange"
            and form.get("subject_token_type") == "urn:ietf:params:oauth:token-type:id_token"
            and form.get("resource") in (self.repo, self.account)
            and form.get("subject_token") in self.tickets
        )
        if not ok:
            return httpx.Response(400, json={"error": "invalid_grant"})
        self.tickets.discard(form["subject_token"])  # a ticket swaps once
        token = f"hf_tok_{len(self.tokens)}_secretvalue"
        self.tokens.append(token)
        return httpx.Response(
            200,
            json={
                "access_token": token,
                "token_type": "bearer",
                "expires_in": self.expires_in,
            },
        )

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
