"""
Runs first inside the sealed VM: attest, receive the weight key, fetch and hash-check weights,
start the engine. Fails closed.

`release.py` builds the measured compose file, `app-compose.json` and the compose hash.
`release_phala.py` puts Phala Cloud's measured app-compose into release.json's register.
`own_deploy.py` renders a box's app-compose, has the platform list it on its KMS, then boots.
`release_check.py` decides whether a quote matches a pinned release. The agent does not call it.
"""
