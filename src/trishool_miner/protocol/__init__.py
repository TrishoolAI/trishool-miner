"""
The box wire protocol v1 (spec: docs/box_protocol_v1.md): the dial-out line between a sealed
box and the platform. Public contract; checked against tests/vectors/box_protocol_v1.json.

One line per box: the box dials `wss://<platform>/v1/box/connect` and every frame is one
JSON envelope `{"v", "type", "seq", "body", "sig"}`, signed with Ed25519 over its canonical
bytes (sorted keys, no spaces, no `sig`, no floats).

    messages.py   the fixed message list, parsing and canonical bytes
    linecrypt.py  AES-256-GCM frames after admitted (the only encrypted-line layout)
    signing.py    Ed25519 keys, sign and verify, unpadded base64url
    orders.py     the box's check of the platform's signed orders (60 s life, once only)
    objects.py    shapes of the objects inside bodies: declared, evidence, order args, manifest
    binding.py    report_data and GPU nonce that tie hardware evidence to a session
    keyset.py     customer attestation card, statement and report_data
    e2e.py        customer seal: ML-KEM-768, HKDF labels, ChaCha20-Poly1305 blob layout
    receipt.py    signed per-request receipts and their verification
    errors.py     ProtocolError with a stable code
"""
