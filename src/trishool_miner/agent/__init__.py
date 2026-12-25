"""
Dials out to the network, reports load, relays requests, signs every receipt, answers
challenges.

Map: `runtime` wires everything; `config` reads the environment; `steps` the update step a
heartbeat names; `engine_progress` what an engine start reports while it runs; `engine_log_ship`
sends the guarded engine log; `line/` the dial-out connection, heartbeat and watchdog; `serve/`
request relay and receipts; `attest/` TEE and GPU evidence; `weights/` encrypted weight loading;
`engine/` the engine supervisor; `ssh/` the recorded operator gateway; `one_box` starts agent +
engine in one container (non-TEE `docker run`); `launcher_link` talks to the v1 box's launcher;
`name_layer` a renamed release's public name, switched with no engine restart.
"""
