"""Recorder splits one large write into flush-sized parts."""

from __future__ import annotations

import json
from typing import Any

from trishool_miner.agent.ssh.recording import Recorder
from trishool_miner.protocol.signing import from_text


async def test_one_large_write_is_split_into_flush_sized_parts() -> None:
    sent: list[dict[str, Any]] = []

    async def send(_kind: str, body: dict[str, Any]) -> None:
        sent.append(body)

    rec = Recorder("c1", send, {}, flush_bytes=2000, flush_interval_s=0)
    rec.output(b"a" * 20000)
    await rec.finish()

    assert len(sent) > 2
    assert [p["final"] for p in sent] == [False] * (len(sent) - 1) + [True]
    assert all(len(from_text(p["data"])) <= 2000 for p in sent if not p["final"])
    text = b"".join(from_text(p["data"]) for p in sent).decode()
    events = [json.loads(line) for line in text.splitlines()]
    assert "".join(e[2] for e in events[1:] if e[1] == "o") == "a" * 20000
