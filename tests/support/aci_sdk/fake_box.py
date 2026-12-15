"""A fake box (fake dstack, fake engine; the real key, card, request and receipt code) serves
one plain request and prints what an ACI client would hold: the keyset card it attested, the
card's digest, the request body the box processed and the ACI receipt. verify.mjs checks that
with @phala/aci-verifier. Run: uv run python -m tests.support.aci_sdk.fake_box > out.json"""

from __future__ import annotations

import asyncio
import json
import secrets
import time

import httpx
from tests.unit.agent.serve.conftest import ROLE, Engine, Sink, delta, finish, sse, usage

from trishool_miner.agent.attest.customer import CustomerAttestor
from trishool_miner.agent.attest.fake import FakeDstack
from trishool_miner.agent.interfaces import ReceiptContext
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.serve import RequestServer
from trishool_miner.agent.serve.policy import parse_request
from trishool_miner.protocol import keyset
from trishool_miner.protocol.receipt_v2 import new_receipt_id, plain_sha256

SUBJECT = {"replica": "fake-1", "release": "fake-release"}


def now_ms() -> int:
    return time.time_ns() // 1_000_000


async def main() -> dict:
    keys = BoxKeys.generate()
    attestor = CustomerAttestor(FakeDstack(), keys, now_ms, lambda: SUBJECT)
    proof = await attestor.run(secrets.token_hex(32))
    ctx = ReceiptContext(
        "srv-fake",
        "srv-fake",
        "7d" * 32,
        "fake-release",
        None,
        "rel-1",
        "cd" * 32,
        keyset_digest=keyset.fingerprint(attestor.card()),
        served_tee="fake",
    )
    engine = Engine(parts=sse(ROLE, delta("Hel"), delta("lo"), finish("stop"), usage()))
    server = RequestServer(
        "http://engine:8000",
        keys,
        lambda: ctx,
        lambda: {"served_model_name": "served-m"},
        http=httpx.AsyncClient(transport=httpx.MockTransport(engine.handler)),
    )
    payload = json.dumps(
        {
            "model": "served-m",
            "messages": [{"role": "user", "content": "hi"}],
            "trishool": {"cache_salt": "salt-1"},
        }
    )
    req = parse_request("r1", payload)
    req.received_sha256 = plain_sha256(payload)
    req.receipt_context = {
        "receipt_id": new_receipt_id(),
        "request_id": "chatcmpl-" + secrets.token_hex(16),
        "endpoint": "/v1/chat/completions",
        "req_sha256": "ab" * 32,
        "aci": True,
    }
    sink = Sink()
    await server.handle(req, sink)
    done = sink.of("done")[0]
    return {
        "keyset": json.loads(proof["card"]),
        "keyset_digest": proof["keyset_digest"],
        "request_body": payload,
        "receipt": done["aci_receipt"],
        "v2_receipt": done["receipt"],
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main())))
