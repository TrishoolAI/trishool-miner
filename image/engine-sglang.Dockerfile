# SGLang engine image: pinned SGLang + our supervisor. Build context = repo root (trishool-miner/).
#   docker buildx build --platform linux/amd64 -f image/engine-sglang.Dockerfile \
#       -t trishool-engine-sglang:dev .
# The base is SGLang v1.0.1 (CUDA 13.4) by digest: proven in a TEE test on 24 Dec (GPU seen in
# confidential mode, ready in 90 s, cache_salt isolation held). Another base is the whole
# reference as the build arg, by digest; the check below still requires SGLang 1.0.1.
ARG SGLANG_IMAGE=lmsysorg/sglang@sha256:a5e89fd879e37fe08dedf8f764c3a9af54a018350b5e316b73f4dea3942f1850
FROM ${SGLANG_IMAGE}

# The supervisor starts SGLang with an allow-listed environment and fixes these values itself
# (supervisor.py engine_env, SGLANG_ENV_FIXED); they are set here too for anything else run in
# this image. TRISHOOL_ENGINE tells the supervisor which engine this image holds.
ENV TRISHOOL_ENGINE=sglang \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    DO_NOT_TRACK=1 \
    SGLANG_LOGGING_CONFIG_PATH=/opt/trishool/sglang/logging.json \
    SGLANG_PYSPY_DUMP_BEFORE_CRASH=0 \
    SGLANG_CUDA_COREDUMP_BEFORE_CRASH=0 \
    SGLANG_CUDA_COREDUMP=0

# The installed SGLang must be 1.0.1 and define every flag the box passes (engine_cmd.py
# SGLANG_IMAGE_CHECKED_FLAGS; a unit test keeps this list equal to it), or the build fails. Read
# from SGLang's source: it needs a GPU to start, the build machine has none. Not left in the image.
RUN --mount=type=bind,source=image/check_sglang_flags.py,target=/tmp/check_sglang_flags.py \
    python3 /tmp/check_sglang_flags.py --sglang-version 1.0.1 --model-path --host --port --served-model-name --enable-metrics --enable-cache-report --log-level --page-size --uvicorn-access-log-exclude-prefixes --kv-events-config --tp-size --context-length --mem-fraction-static --dtype --quantization --kv-cache-dtype --max-running-requests --chunked-prefill-size --disable-radix-cache --tool-call-parser --reasoning-parser --chat-template --disable-cuda-graph

# The same stdlib-only supervisor files as the vLLM image, flat next to each other.
COPY src/trishool_miner/agent/engine/supervisor.py src/trishool_miner/agent/engine/controlfile.py \
     src/trishool_miner/agent/engine/engine_cmd.py src/trishool_miner/agent/engine/toploc_server.py \
     src/trishool_miner/agent/engine/crash_reason.py src/trishool_miner/agent/engine/start_phase.py \
     src/trishool_miner/agent/engine/engine_log.py \
     src/trishool_miner/agent/engine/engine_log_rules.py \
     /opt/trishool/
# Our logging config (every line carries `[file.py:line]`, which the log guard matches on) and
# the one-file PYTHONPATH folder (sitecustomize.py).
COPY image/sglang/logging.json /opt/trishool/sglang/logging.json
COPY image/sglang/sitecustomize.py /opt/trishool/sglang/site/sitecustomize.py

# Every environment name the image sets must be reviewed: kept for the engine, fixed, or known to
# be dropped (supervisor.py). A new base image that adds one fails here until someone looks.
RUN python3 -c "import os, sys; sys.path.insert(0, '/opt/trishool'); import supervisor; \
unseen = supervisor.unreviewed_env(dict(os.environ)); \
sys.exit('unreviewed engine environment: ' + ' '.join(unseen) if unseen else 0)"

# No EXPOSE and no ports: SGLang listens on 8000 inside the internal `box` network only.
ENTRYPOINT ["python3", "/opt/trishool/supervisor.py"]
