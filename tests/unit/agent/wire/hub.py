"""A strict hub: the fake platform's real WebSocket server, plus a check of every frame the box
sent against the spec's table and the answer rules (one ending per request, chunks counted
from 0, nothing after the ending).

The fake platform already decodes each frame (the line's AES-GCM layer when it is on), parses
it with `protocol.messages`, verifies the session-key signature and the sequence, and keeps
anything that fails in `PlatConn.rejected`. A frame the box itself refuses to send (its own
check in `LineClient.send`) never arrives: the tests see that as a missing answer."""

from __future__ import annotations

import json
from typing import Any

from ..line.fakeplat import FakePlatform, PlatConn
from .spec import doc_violations

ENDINGS = ("done", "failed")


class StrictHub(FakePlatform):
    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.sent_types: set[str] = set()
        self.sent_actions: set[str] = set()

    async def send(self, conn: PlatConn, mtype: str, body: dict[str, Any], **kw: Any) -> None:
        self.sent_types.add(mtype)
        if mtype == "order":
            self.sent_actions.add(body["action"])
        await super().send(conn, mtype, body, **kw)

    async def wait_admitted(self, n: int = 1, timeout: float = 10.0) -> PlatConn:  # noqa: ASYNC109
        """Admitted on both ends: the hub sent `admitted` and the box has taken it, shown by its
        first frame after the join. A test that drives the box before then races the box's own
        reading of `admitted` (the box refuses to send in that gap)."""
        conn = await super().wait_admitted(n, timeout)
        await self.wait_for(
            lambda: any(t not in ("hello", "evidence") for t, _ in conn.received), timeout
        )
        return conn

    # ---- what the box sent -------------------------------------------------------------------

    def seen_types(self) -> set[str]:
        got = {t for c in self.conns for t, _ in c.received}
        return got | self.sent_types

    def answer(self, conn: PlatConn, request_id: str) -> list[tuple[str, dict[str, Any]]]:
        return [
            (t, b)
            for t, b in conn.received
            if t in ("chunk", *ENDINGS) and b["request_id"] == request_id
        ]

    def ending(self, conn: PlatConn, request_id: str) -> tuple[str, dict[str, Any]] | None:
        return next(((t, b) for t, b in self.answer(conn, request_id) if t in ENDINGS), None)

    async def wait_ending(
        self,
        conn: PlatConn,
        request_id: str,
        timeout: float = 10.0,  # noqa: ASYNC109
    ) -> tuple[str, dict[str, Any]]:
        try:
            await self.wait_for(lambda: self.ending(conn, request_id) is not None, timeout)
        except AssertionError:
            raise AssertionError(
                f"no done/failed for {request_id}; box sent {[t for t, _ in conn.received]}; "
                f"hub rejected {conn.rejected}"
            ) from None
        return self.ending(conn, request_id)  # type: ignore[return-value]

    def events(self, conn: PlatConn, request_id: str) -> list[dict[str, Any]]:
        """Every engine event the box forwarded for a plain request, in order."""
        return [
            json.loads(line.removeprefix("data: "))
            for t, b in self.answer(conn, request_id)
            if t == "chunk"
            for line in b["data"].split("\n\n")
            if line
        ]

    async def order_wait(
        self,
        conn: PlatConn,
        action: str,
        args: dict[str, Any],
        timeout: float = 10.0,  # noqa: ASYNC109
    ) -> dict[str, Any]:
        body = await self.order(conn, action, args)
        await self.wait_for(lambda: self.result_of(conn, body["order_id"]) is not None, timeout)
        return self.result_of(conn, body["order_id"])  # type: ignore[return-value]

    # ---- the checks --------------------------------------------------------------------------

    def problems(self) -> list[str]:
        out = [f"hello refused: {code}" for code in self.hello_rejects]
        for n, conn in enumerate(self.conns):
            out += [f"line {n}: frame refused by the hub ({code})" for code in conn.rejected]
            if conn.seqs != sorted(set(conn.seqs)):
                out.append(f"line {n}: seq not strictly increasing {conn.seqs}")
            for mtype, body in conn.received:
                out += [f"line {n}: {p}" for p in doc_violations(mtype, body, "box")]
            out += [f"line {n}: {p}" for p in _answer_rules(conn)]
        return out

    def assert_clean(self) -> None:
        problems = self.problems()
        assert not problems, "\n".join(problems)


def _answer_rules(conn: PlatConn) -> list[str]:
    out: list[str] = []
    next_index: dict[str, int] = {}
    ended: set[str] = set()
    for mtype, body in conn.received:
        if mtype not in ("chunk", *ENDINGS):
            continue
        rid = body["request_id"]
        if rid in ended:
            out.append(f"{mtype} for {rid} after its done/failed")
        if mtype == "chunk":
            want = next_index.get(rid, 0)
            if body["index"] != want:
                out.append(f"chunk {body['index']} for {rid}, expected {want}")
            next_index[rid] = body["index"] + 1
        else:
            ended.add(rid)
    return out
