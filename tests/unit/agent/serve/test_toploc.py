"""TOPLOC (Engy's `provider.require_proof`): with a release's `toploc_layer`, a plain request
that asks for a proof has vLLM keep its hidden states in the engine container; the box asks the
engine's proof server, sends the proof as one last chunk and signs the receipt's
toploc_commitment over it. Without either, nothing changes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import httpx

from trishool_miner.agent.engine import engine_cmd
from trishool_miner.protocol.receipt_v2 import signature_ok

from .conftest import ROLE, Engine, Sink, delta, finish, make_req, sse, usage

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
CONTEXT = {
    "receipt_id": "rcpt-06H4RJS6RT593FK4QV8XV6TBB4",
    "request_id": "chatcmpl-" + "0" * 32,
    "endpoint": "/v1/chat/completions",
    "req_sha256": "ab" * 32,
}


@dataclass
class ProvingEngine(Engine):
    asked: list[dict[str, Any]] = field(default_factory=list)
    proof_status: int = 200

    def handler(self, req: httpx.Request) -> httpx.Response:
        if req.url.port == engine_cmd.TOPLOC_PORT:
            assert req.url.path == "/proof"
            self.asked.append(json.loads(req.content))
            return httpx.Response(self.proof_status, json=PROOF)
        return super().handler(req)


def asking(req: Any) -> Any:
    req.params = {**req.params, "provider": {"require_proof": True}}
    req.receipt_context = dict(CONTEXT)
    return req


async def test_a_request_that_asks_gets_a_proof_its_receipt_commits_to(rig) -> None:
    engine = ProvingEngine(parts=GOOD)
    r = rig(engine, settings={"served_model_name": "served-m", "toploc_layer": 64})
    sink = Sink()

    await r.server.handle(asking(make_req()), sink)

    [sent] = engine.seen
    path = sent["kv_transfer_params"]["hidden_states_path"]
    assert path.startswith(engine_cmd.TOPLOC_DIR + "/") and "provider" not in sent
    assert sent["kv_transfer_params"]["include_output_tokens"] is True
    assert engine.asked == [{"name": path.rsplit("/", 1)[1], "prompt_tokens": 7}]
    proof = sink.events[-1]["proof"]
    assert proof == {"toploc": PROOF} and sink.events[-1]["choices"] == []
    receipt = sink.of("done")[0]["receipt"]
    canonical = json.dumps(proof, sort_keys=True, separators=(",", ":")).encode()
    assert receipt["toploc_commitment"] == "sha256:" + hashlib.sha256(canonical).hexdigest()
    assert signature_ok(receipt, r.keys.session_pubkey)


async def test_no_proof_without_the_release_setting_or_the_ask(rig) -> None:
    for settings, req in (
        ({"served_model_name": "served-m"}, asking(make_req())),
        ({"served_model_name": "served-m", "toploc_layer": 64}, make_req()),
    ):
        engine = ProvingEngine(parts=GOOD)
        r = rig(engine, settings=settings)
        sink = Sink()
        if req.receipt_context is None:
            req.receipt_context = dict(CONTEXT)

        await r.server.handle(req, sink)

        assert "kv_transfer_params" not in engine.seen[0] and engine.asked == []
        assert sink.of("done")[0]["receipt"]["toploc_commitment"] is None
        assert all("proof" not in event for event in sink.events)


async def test_a_failed_proof_leaves_the_answer_and_a_null_commitment(rig) -> None:
    engine = ProvingEngine(parts=GOOD, proof_status=500)
    r = rig(engine, settings={"served_model_name": "served-m", "toploc_layer": 64})
    sink = Sink()

    await r.server.handle(asking(make_req()), sink)

    assert sink.of("done")[0]["receipt"]["toploc_commitment"] is None
    assert all("proof" not in event for event in sink.events)
    assert (
        "".join(
            e["choices"][0]["delta"].get("content", "") for e in sink.events if e.get("choices")
        )
        == "Hello"
    )


async def test_a_proof_made_is_counted_for_the_heartbeat(rig) -> None:
    """Proofs made: the heartbeat's TOPLOC count."""
    r = rig(
        ProvingEngine(parts=GOOD), settings={"served_model_name": "served-m", "toploc_layer": 64}
    )

    await r.server.handle(asking(make_req()), Sink())

    assert r.server.features.proofs_made == 1


def _sealed(r: Any, opener: Any, *, stream: bool) -> Any:
    """A sealed request whose DECRYPTED body asks for a proof (N24: no cleartext hint)."""
    from trishool_miner.agent.serve.sealed import accept_e2e
    from trishool_miner.protocol.e2e import open_request

    body: dict[str, Any] = {
        "model": "served-m",
        "messages": [{"role": "user", "content": "hi"}],
        "provider": {"require_proof": True},
    }
    if stream:
        body["stream"] = True
    blob, nbytes = opener.seal_blob(body)
    headers = {
        "model": "served-m",
        "max_tokens": 16,
        "body_bytes": nbytes,
        "stream": stream,
        "path": "/v1/chat/completions",
    }
    trishool = {"client_nonce": "n-1", "cache_salt": "platform-salt"}
    req = accept_e2e("r1", open_request(r.keys, blob, 0), headers, trishool, "served-m")
    req.receipt_context = dict(CONTEXT)
    return req


async def test_a_sealed_answer_that_asks_carries_its_proof_inside_the_seal(rig) -> None:
    """N24 (dev, 9 Dec): a sealed request whose decrypted body asks provider.require_proof gets
    the proof inside the sealed chat.completion (`proof.toploc`, as on a plain answer), and the
    receipt commits to it. The gateway and hub never see that a proof was asked."""
    from trishool_miner.protocol import signing
    from trishool_miner.protocol.e2e import Opener

    engine = ProvingEngine(parts=GOOD)
    r = rig(engine, settings={"served_model_name": "served-m", "toploc_layer": 64})
    opener = Opener(signing.from_text(r.keys.e2e_key))
    sink = Sink()

    await r.server.handle(_sealed(r, opener, stream=False), sink)

    [sent] = engine.seen
    assert "kv_transfer_params" in sent and "provider" not in sent
    [chunk] = sink.of("chunk")
    opened = opener.open_answer(json.loads(chunk["data"]))
    assert opened["proof"] == {"toploc": PROOF}
    assert opened["choices"][0]["message"]["content"] == "Hello"
    receipt = sink.of("done")[0]["receipt"]
    canonical = json.dumps(opened["proof"], sort_keys=True, separators=(",", ":")).encode()
    assert receipt["toploc_commitment"] == "sha256:" + hashlib.sha256(canonical).hexdigest()
    assert signature_ok(receipt, r.keys.session_pubkey)


async def test_a_sealed_stream_that_asks_ends_with_its_proof_sealed_once(rig) -> None:
    """Protocol v1.1: a sealed stream that asks gets the whole answer's proof once, in one sealed
    end piece after the last text piece and before the sealed [DONE]; the receipt commits to it.
    The text pieces are unchanged, so a v1 reader still opens the stream."""
    from trishool_miner.protocol import signing
    from trishool_miner.protocol.e2e import Opener

    engine = ProvingEngine(parts=GOOD)
    r = rig(engine, settings={"served_model_name": "served-m", "toploc_layer": 64})
    opener = Opener(signing.from_text(r.keys.e2e_key))
    sink = Sink()

    await r.server.handle(_sealed(r, opener, stream=True), sink)

    assert "kv_transfer_params" in engine.seen[0] and len(engine.asked) == 1
    pieces = [json.loads(chunk["data"]) for chunk in sink.of("chunk")]
    ends = [index for index, piece in enumerate(pieces) if "e2e_end" in piece]
    assert ends == [len(pieces) - 2] and set(pieces[-2]) == {"e2e_end", "usage"}
    assert opener.open_stream(pieces) == ["Hel", "lo"]
    receipt = sink.of("done")[0]["receipt"]
    canonical = json.dumps({"toploc": PROOF}, sort_keys=True, separators=(",", ":")).encode()
    commitment = "sha256:" + hashlib.sha256(canonical).hexdigest()
    assert receipt["toploc_commitment"] == commitment
    assert opener.open_stream_end(pieces) == {
        "finish_reason": "stop",
        "usage": usage()["usage"],
        "proof": {"toploc": PROOF},
        "toploc_commitment": commitment,
    }
    assert signature_ok(receipt, r.keys.session_pubkey)


async def test_a_sealed_stream_that_does_not_ask_ends_with_no_proof(rig) -> None:
    """The end piece is sent on every finished sealed stream; without the ask it has no proof and
    a null commitment, like the receipt."""
    from trishool_miner.protocol import signing
    from trishool_miner.protocol.e2e import Opener

    engine = ProvingEngine(parts=GOOD)
    r = rig(engine, settings={"served_model_name": "served-m"})
    opener = Opener(signing.from_text(r.keys.e2e_key))
    sink = Sink()

    await r.server.handle(_sealed(r, opener, stream=True), sink)

    assert "kv_transfer_params" not in engine.seen[0] and engine.asked == []
    assert sink.of("done")[0]["receipt"]["toploc_commitment"] is None
    pieces = [json.loads(chunk["data"]) for chunk in sink.of("chunk")]
    assert opener.open_stream_end(pieces) == {
        "finish_reason": "stop",
        "usage": usage()["usage"],
        "toploc_commitment": None,
    }
    assert opener.open_stream(pieces) == ["Hel", "lo"]
