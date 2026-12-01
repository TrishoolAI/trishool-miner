"""
Runs first inside the sealed VM: attest, receive the weight key, fetch and hash-check weights,
start the engine. Fails closed.

`release.py` builds the measured compose file, `app-compose.json` and the compose hash.
"""
