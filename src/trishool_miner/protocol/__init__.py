"""The box side of the wire protocol (spec: docs/box_protocol_v1.md), plus the receipt
format later. Runs on miners' machines only; the platform has its own implementation, and
both are checked against the same test vectors (tests/vectors/box_protocol_v1.json).

One line per box: the box dials `wss://<platform>/v1/box/connect` and every frame is one
JSON envelope `{"v", "type", "seq", "body", "sig"}`, signed with Ed25519 over its canonical
bytes (sorted keys, no spaces, no `sig`, no floats).

    messages.py   the fixed message list, parsing and canonical bytes
    signing.py    Ed25519 keys, sign and verify
    orders.py     the box's check of the platform's signed orders (60 s life, once only)
    errors.py     ProtocolError with a stable code
"""
