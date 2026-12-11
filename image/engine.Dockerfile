# engine image: pinned vLLM + our supervisor. Build context = repo root (trishool-miner/).
#   docker buildx build --platform linux/amd64 -f image/engine.Dockerfile \
#       --build-arg VLLM_IMAGE=vllm/vllm-openai@sha256:<digest> -t trishool-engine:dev .
# Local builds default to the v0.34.0 tag; release builds MUST pass the digest form (a tag
# cannot be written as `@${DIGEST}`, so the whole reference is the build arg).
ARG VLLM_IMAGE=vllm/vllm-openai:v0.34.0
FROM ${VLLM_IMAGE}

# The supervisor starts vLLM with an allow-listed environment and fixes these privacy values itself
# (supervisor.py engine_env); they are set here too for anything else run in this image.
ENV VLLM_LOGGING_LEVEL=INFO \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    VLLM_CACHE_ROOT=/data/engine/cache

# The flags that keep request and access logging off (engine_cmd.py REQUEST_LOG_FLAGS; a
# unit test keeps this list equal to it) must exist in the pinned vLLM, or the build fails. Read
# from vLLM's source: its help screen needs a GPU, the build machine has none. Not left in the image.
# `--disable-log-stats` is deliberately NOT in this list: in vLLM 0.35 it also removes every
# `vllm:*` metric, so the box would report no room and get no requests. Its stats line and metrics
# carry counts and server-config labels only (engine_cmd.py has the review).
RUN --mount=type=bind,source=image/check_vllm_flags.py,target=/tmp/check_vllm_flags.py \
    python3 /tmp/check_vllm_flags.py --no-enable-log-requests --disable-uvicorn-access-log

# supervisor.py + controlfile.py + engine_cmd.py + crash_reason.py + start_phase.py are stdlib-only
# and live flat next to each other.
COPY src/trishool_miner/agent/engine/supervisor.py src/trishool_miner/agent/engine/controlfile.py \
     src/trishool_miner/agent/engine/engine_cmd.py src/trishool_miner/agent/engine/toploc_server.py \
     src/trishool_miner/agent/engine/crash_reason.py src/trishool_miner/agent/engine/start_phase.py \
     /opt/trishool/

# Every environment name the image sets must be reviewed: kept for the engine, fixed, or known to
# be dropped (supervisor.py). A new base image that adds one fails here until someone looks.
RUN python3 -c "import os, sys; sys.path.insert(0, '/opt/trishool'); import supervisor; \
unseen = supervisor.unreviewed_env(dict(os.environ)); \
sys.exit('unreviewed engine environment: ' + ' '.join(unseen) if unseen else 0)"

# TOPLOC proofs (Prime Intellect's toploc, MIT), built from its source against this image's own
# torch: the PyPI wheels are linked to the torch they were built with. Pinned by the sdist's
# hash; no dependencies pulled (torch and numpy come with vLLM). Off unless TOPLOC=1.
ARG TOPLOC=0
RUN if [ "$TOPLOC" = "1" ]; then \
      printf 'toploc==0.1.6 --hash=sha256:7a566c2db29d94865baa2c53b5563b426fd118b56a163b515551419b65ea7072\n' > /tmp/toploc.txt && \
      python3 -m pip install --no-cache-dir --no-deps --no-build-isolation --no-binary toploc \
          --require-hashes -r /tmp/toploc.txt && \
      python3 -c "import toploc" && rm /tmp/toploc.txt; \
    fi

# No EXPOSE and no ports: vLLM listens on 8000 inside the internal `box` network only.
ENTRYPOINT ["python3", "/opt/trishool/supervisor.py"]
