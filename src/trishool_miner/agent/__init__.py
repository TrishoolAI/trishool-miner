"""
Dials out to the network, reports load, relays requests, signs every receipt, answers
challenges.

Map: `runtime` wires everything; `config` reads the environment; `steps` the update step a
heartbeat names; `line/` the dial-out connection, heartbeat and watchdog; `serve/` request
relay and receipts; `attest/` TEE and GPU evidence; `weights/` encrypted weight loading;
`engine/` the engine supervisor; `ssh/` the recorded operator gateway.
"""
