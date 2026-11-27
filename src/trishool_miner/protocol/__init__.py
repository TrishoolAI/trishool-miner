"""Wire messages, receipt format and signing. A public library, versioned by git tag.

One line per box: the box dials `wss://<platform>/v1/box/connect` and every frame is one
JSON envelope `{"v", "type", "seq", "body", "sig"}`, signed with Ed25519 over its canonical
bytes (sorted keys, no spaces, no `sig`, no floats).

    messages.py   the fixed message list, parsing and canonical bytes
    signing.py    Ed25519 keys, sign and verify
    orders.py     the platform's signed orders (60 s life) and the box's replay guard
    errors.py     ProtocolError with a stable code
"""
