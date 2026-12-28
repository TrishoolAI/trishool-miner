"""The box as it runs on a server, minus the GPU: the real AgentRuntime, LineClient (signing,
encoding, its own outgoing check, the AES-GCM line), RequestServer, receipts, sealed requests,
weights loader and customer attestor, talking over a real WebSocket to a strict hub.

Faked, as in the other agent tests: the engine process (StubEngine), the engine's HTTP API
(an httpx MockTransport), dstack (FakeDstack, `tee_mode=fake`) and the weights CDN.

Each test names the spec message types and order actions it covers with
`@pytest.mark.frames(...)` / `@pytest.mark.orders(...)`. After the test the hub checks that
those really crossed the line, and that every frame the box sent obeys the spec."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest

from trishool_miner.agent.engine import engine_cmd
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.line.watchdog import Watchdog
from trishool_miner.agent.runtime import AgentRuntime
from trishool_miner.agent.serve import RequestServer
from trishool_miner.agent.weights import sign_manifest
from trishool_miner.agent.weights.cli import encrypt_dir

from ..conftest import make_config
from ..line.fakeplat import PlatConn
from ..serve.conftest import ROLE, delta, finish, sse, usage
from ..stubs import StubEngine, StubGateway
from ..weights.conftest import BASE, CHUNK, RID, Server
from ..weights.hf_fake import FakeHf
from .hub import StrictHub

SERVED = "served-m"
GOOD = [*sse(ROLE, delta("Hel"), delta("lo"), finish("stop"), usage())]
PROOF = {
    "proofs": ["AAAA"],
    "topk": 128,
    "decode_batching_size": 32,
    "skip_prefill": False,
    "n_tokens": 9,
    "prompt_ids": [1] * 7,
    "output_token_ids": [2, 3],
}


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "frames(*types): spec message types the test covers")
    config.addinivalue_line("markers", "orders(*actions): order actions the test covers")


# ---- the engine's HTTP API --------------------------------------------------------------------


class _Stream(httpx.AsyncByteStream):
    def __init__(self, llm: LLM, parts: list[bytes]) -> None:
        self.llm, self.parts = llm, parts

    async def __aiter__(self) -> Any:
        for n, part in enumerate(self.parts):
            if self.llm.gate is not None and n == self.llm.gate_after:
                self.llm.paused.set()
                await self.llm.gate.wait()
            yield part

    async def aclose(self) -> None:
        self.llm.closed += 1


@dataclass
class LLM:
    """vLLM's OpenAI API and the TOPLOC proof server, as the box's HTTP client sees them.
    With `gate` set, a stream stops after `gate_after` parts (and sets `paused`) until the
    test opens the gate: a deterministic "the engine is still generating"."""

    parts: list[bytes] = field(default_factory=lambda: list(GOOD))
    status: int = 200
    error_body: str = "{}"
    gate: asyncio.Event | None = None
    gate_after: int = 2
    paused: asyncio.Event = field(default_factory=asyncio.Event)
    proof_status: int = 200
    seen: list[dict[str, Any]] = field(default_factory=list)
    proofs_asked: list[dict[str, Any]] = field(default_factory=list)
    closed: int = 0

    def handler(self, req: httpx.Request) -> httpx.Response:
        if req.url.port == engine_cmd.TOPLOC_PORT:
            assert req.url.path == "/proof"
            self.proofs_asked.append(json.loads(req.content))
            return httpx.Response(self.proof_status, json=PROOF)
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": SERVED}]})
        if req.url.path == "/metrics":  # admission reads it; unreadable never refuses
            return httpx.Response(404)
        if req.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        assert req.url.path == "/v1/chat/completions", req.url.path
        self.seen.append(json.loads(req.content))
        if self.status >= 400:
            return httpx.Response(self.status, text=self.error_body)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_Stream(self, self.parts)
        )


# ---- a model release on the fake CDN ----------------------------------------------------------


class Release:
    def __init__(self, tmp_path: Path, hub: StrictHub, settings: dict[str, Any]) -> None:
        src, out = tmp_path / "src", tmp_path / "out"
        src.mkdir()
        out.mkdir()
        (src / "a.bin").write_bytes(os.urandom(CHUNK * 3 + 7))
        (src / "config.json").write_bytes(b"{}")
        self.key = os.urandom(32)
        self.manifest: dict[str, Any] = encrypt_dir(src, out, RID, BASE, CHUNK, self.key, None)
        self.manifest["engine_settings"] = settings
        self.cdn = Server(out)
        self.hub = hub
        hub.weights_keys[RID] = self.key
        # Hugging Face, for releases whose load_model carries `weights`.
        self.hf = FakeHf({"config.json": b'{"model_type": "tiny"}', "model.bin": os.urandom(5000)})

    def http(self) -> httpx.AsyncClient:
        """The box's one HTTP client: Hugging Face by host, the wenc CDN otherwise."""

        def route(request: httpx.Request) -> httpx.Response:
            if request.url.host == "huggingface.co":
                return self.hf.handler(request)
            return self.cdn.handler(request)

        return httpx.AsyncClient(transport=httpx.MockTransport(route))

    def hf_load_args(
        self,
        conn: PlatConn,
        rid: str,
        *,
        source: str = "hf_public",
        settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """A Hugging Face release: the signed manifest carries no files, only settings."""
        manifest = {
            "model_release_id": rid,
            "files": [],
            "chunk_size": CHUNK,
            "ciphertext_base_url": "",
            "engine_settings": settings or {"toploc_layer": 64},
        }
        ch = self.hub.issue(conn, "load_model", model_release_id=rid)
        return {
            "model_release_id": rid,
            "manifest": manifest,
            "manifest_sig": sign_manifest(manifest, self.hub.control_key),
            "nonce": ch.nonce,
            "weights": self.hf.spec(source).model_dump(mode="json"),
        }

    def load_args(self, conn: PlatConn, sign_key: Any = None) -> dict[str, Any]:
        ch = self.hub.issue(conn, "load_model", model_release_id=RID)
        return {
            "model_release_id": RID,
            "manifest": self.manifest,
            "manifest_sig": sign_manifest(self.manifest, sign_key or self.hub.control_key),
            "nonce": ch.nonce,
        }


# ---- the box ----------------------------------------------------------------------------------


@dataclass
class RealBox:
    runtime: AgentRuntime
    engine: StubEngine
    server: RequestServer
    llm: LLM
    task: asyncio.Task[None]
    exits: list[int]

    @property
    def keys(self) -> BoxKeys:
        return self.runtime.keys


MakeBox = Callable[..., RealBox]


@pytest.fixture
async def hub(request: pytest.FixtureRequest) -> AsyncIterator[StrictHub]:
    """Encrypted line (what a released box gets) unless parametrized with "none"."""
    enc = getattr(request, "param", "aes-256-gcm")
    h = StrictHub(encrypted=enc == "aes-256-gcm")
    await h.start()
    try:
        yield h
    finally:
        await h.stop()
    h.assert_clean()
    declared = request.node.get_closest_marker("frames")
    if declared is not None:
        missing = set(declared.args) - h.seen_types()
        assert not missing, f"declared frames never crossed the line: {sorted(missing)}"
    orders = request.node.get_closest_marker("orders")
    if orders is not None:
        missing = set(orders.args) - h.sent_actions
        assert not missing, f"declared orders never sent: {sorted(missing)}"


@pytest.fixture
def release(tmp_path: Path, hub: StrictHub) -> Release:
    return Release(tmp_path, hub, {"toploc_layer": 64})


@pytest.fixture
async def make_real_box(tmp_path: Path, release: Release) -> AsyncIterator[MakeBox]:
    boxes: list[RealBox] = []

    def factory(
        hub: StrictHub,
        *,
        llm: LLM | None = None,
        real_ssh: bool = False,
        dstack: Any = None,
        gpu_health_fn: Any = None,
        gpu_runner: Any = None,
        launcher: Any = None,
        **kw: Any,
    ) -> RealBox:
        home = tmp_path / f"box{len(boxes)}"
        home.mkdir()
        cfg = make_config(hub, home, **kw)
        llm = llm or LLM()
        engine = StubEngine()
        keys = BoxKeys.generate()
        holder: dict[str, AgentRuntime] = {}
        server = RequestServer(
            cfg.engine_url,
            keys,
            lambda: holder["rt"].receipt_context(),
            lambda: engine.engine_settings,
            http=httpx.AsyncClient(transport=httpx.MockTransport(llm.handler)),
            max_in_flight=cfg.max_in_flight,
        )
        exits: list[int] = []
        wd = Watchdog(cfg.state_file, cfg.restart_after_s, cfg.reboot_after_s, exit_fn=exits.append)
        rt = AgentRuntime(
            cfg,
            engine,
            server,
            keys=keys,
            ssh_gateway=None if real_ssh or cfg.confidential else StubGateway(),
            watchdog=wd,
            http=release.http(),
            dstack=dstack,
            gpu_health_fn=gpu_health_fn,
            gpu_runner=gpu_runner,
            launcher=launcher,
            launcher_poll_s=0.01,
        )
        holder["rt"] = rt
        box = RealBox(rt, engine, server, llm, asyncio.create_task(rt.run()), exits)
        boxes.append(box)
        return box

    yield factory
    for b in boxes:
        if not b.task.done():
            b.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await b.task


async def active_box(
    hub: StrictHub, make: MakeBox, release: Release, **kw: Any
) -> tuple[RealBox, PlatConn]:
    """A box admitted, its model loaded through a real `load_model` order, serving."""
    box = make(hub, **kw)
    conn = await hub.wait_admitted()
    result = await hub.order_wait(conn, "load_model", release.load_args(conn))
    assert result == {**result, "ok": True, "code": "ok"}, result
    await hub.wait_for(lambda: len(conn.of("keys")) >= 1)  # the e2e key rotates on a load
    return box, conn
