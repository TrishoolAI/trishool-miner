"""The box launcher: the one container on a non-TEE box that holds the Docker socket. It swaps,
restarts and rolls back the engine container and opens, closes and recreates the training
container, only on admin-signed orders (and an engine-only restart the agent asks for). Only the
agent can reach it.

`orders.py` checks signed orders. `known_test_keys.py` lists keys it never trusts (test
seeds). `docker_api.py` talks to Docker over its socket.
`counter.py` keeps the replay counter and training flag across recreates. `box.py` does the
container work. `server.py` is the HTTP API. `tool.py` signs, sends and reads (operators).
"""
