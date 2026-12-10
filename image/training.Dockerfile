# syntax=docker/dockerfile:1

# trishool-training image: the training user's environment (design §4a). Build context = repo root.
# It is the engine's vLLM base (CUDA + PyTorch) plus the relay; nothing from the agent. Its
# separation does NOT come from this image: compose runs it as uid 20001 with a read-only root, no
# capabilities, no-new-privileges, no volumes and no secrets (release.py, training lint), so a
# setuid binary or sudo inside the base cannot give root. The image is not measured on an
# operator-attested box; only TRAINING_IMAGE's digest in the compose pins it.
ARG BASE_IMAGE=vllm/vllm-openai:v0.34.0
FROM ${BASE_IMAGE}
COPY src/trishool_miner/training/relay.py /opt/trishool/training_relay.py
ENTRYPOINT ["python3", "/opt/trishool/training_relay.py"]
