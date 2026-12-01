"""
The box wire protocol v1 (spec: docs/box_protocol_v1.md): the dial-out line between a sealed
box and the platform. Public contract; checked against tests/vectors/box_protocol_v1.json.

    canonical.py   RFC 8785 canonical JSON, the bytes every signature covers
    keys.py        Ed25519 keys, unpadded base64url, key ids
    envelope.py    signed envelope: signing, verification, sequence numbers
    messages.py    every message body, its direction, parsing
    binding.py     report_data and GPU nonce that tie hardware evidence to a session
    receipt.py     signed per-request receipts and their verification
"""
