# syntax=docker/dockerfile:1
# An opt-in research derivative of the published glm54-de7e825-e2 engine.
# Normal builds use engine.Dockerfile unchanged. Use CAPTURE_NETWORK=box
# only for the two-container private box network. Do not publish port 8002.
# The published engine only supports Linux on x86-64.
ARG ENGINE_PLATFORM=linux/amd64
FROM --platform=$ENGINE_PLATFORM ghcr.io/trishoolai/trishool-engine@sha256:9bdc15392c487c249c138a4667c5b6ce8f4cf7049e5cc2dbd6dd4e6feb932529
ARG CAPTURE_NETWORK=loopback
# Another model's "LAYERS:WIDTH:TP", for a cheap one-GPU check of this patch; empty is GLM-5.4.
ARG CAPTURE_SHAPE=
RUN --network=none \
    --mount=type=bind,source=image/patch_dflash_capture.py,target=/tmp/patch_dflash_capture.py \
    --mount=type=bind,source=src/trishool_miner/agent/engine/dflash_capture.py,target=/tmp/dflash_capture.py \
    python3 -B /tmp/patch_dflash_capture.py --install /tmp/dflash_capture.py --network "$CAPTURE_NETWORK" --shape "$CAPTURE_SHAPE"
