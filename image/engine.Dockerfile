# engine image: pinned vLLM + our supervisor. Build context = repo root (trishool-miner/).
#   docker buildx build --platform linux/amd64 -f image/engine.Dockerfile \
#       --build-arg VLLM_IMAGE=vllm/vllm-openai@sha256:<digest> -t trishool-engine:dev .
# Local builds default to the v0.34.0 tag; release builds MUST pass the digest form (a tag
# cannot be written as `@${DIGEST}`, so the whole reference is the build arg).
ARG VLLM_IMAGE=vllm/vllm-openai:v0.34.0
FROM ${VLLM_IMAGE}

ENV VLLM_LOGGING_LEVEL=WARNING \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    VLLM_CACHE_ROOT=/data/engine/cache

# supervisor.py + controlfile.py + engine_cmd.py + crash_reason.py are stdlib-only and live flat
# next to each other.
COPY src/trishool_miner/agent/engine/supervisor.py src/trishool_miner/agent/engine/controlfile.py \
     src/trishool_miner/agent/engine/engine_cmd.py \
     src/trishool_miner/agent/engine/crash_reason.py \
     /opt/trishool/

# No EXPOSE and no ports: vLLM listens on 8000 inside the internal `box` network only.
ENTRYPOINT ["python3", "/opt/trishool/supervisor.py"]
