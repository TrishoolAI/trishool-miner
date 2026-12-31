"""The box launcher: the one container on a non-TEE box that holds the Docker socket. It swaps,
restarts and rolls back the engine container and opens, closes and recreates the training
container, only on orders an admin signed, or approved with a passkey and the platform signed
(and an engine-only restart the agent asks for). Only the agent can reach it.

`orders.py` checks hand-signed (v1) orders. `orders_v2.py` checks v2 orders and `permits.py` the
passkey permit they carry. `lists.py` checks the lists of admins and engines the box keeps.
`known_test_keys.py` lists keys it never trusts (test seeds). `docker_api.py` talks to Docker over
its socket. `counter.py` keeps the replay counter, training flag, ended jobs, used permits and
both lists across recreates. `box.py` does the container work. `server.py` is the HTTP API.
`tool.py` signs, sends and reads (operators).
"""
