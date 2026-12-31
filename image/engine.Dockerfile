# engine image: pinned vLLM + our supervisor. Build context = repo root (trishool-miner/).
#   docker buildx build --platform linux/amd64 -f image/engine.Dockerfile \
#       --build-arg VLLM_IMAGE=vllm/vllm-openai@sha256:<digest> -t trishool-engine:dev .
# The default is vLLM v0.35.0's multi-arch index by digest (37 published advisories against 0.34
# are fixed in 0.35.0). Another base is the whole reference as the build arg, by digest (a tag
# cannot be written as `@${DIGEST}`); the check below still requires vLLM 0.35.0.
ARG VLLM_IMAGE=vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56
FROM ${VLLM_IMAGE}

# A model-family build (GLM-5.4 at TP4, 24 Dec) sets all four; the default build sets none:
#   VLLM_VERSION     the base's exact vLLM version (checked below; it needs an audited log ruleset)
#   ENGINE_PROFILE   image/profiles/<name>.json: that family's fixed vLLM flags (engine_cmd.py)
#   GLM_LOOP_PATCH=1 image/patch_glm_loop_nvfp4.py (vLLM glm_loop + ModelOpt NVFP4 slot keys)
#   HS_CPU_PATCH=0   skip the CPU hidden-states patch (GPU-only image; it is written for 0.35)
#   GLM47_THINK_PATCH=0 skip the glm47 output-parser patch (it is written for 0.35)
ARG VLLM_VERSION=0.35.0
ARG ENGINE_PROFILE=
ARG GLM_LOOP_PATCH=0
ARG HS_CPU_PATCH=1
ARG GLM47_THINK_PATCH=1

# The supervisor starts vLLM with an allow-listed environment and fixes these privacy values itself
# (supervisor.py engine_env); they are set here too for anything else run in this image.
ENV VLLM_LOGGING_LEVEL=INFO \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    VLLM_MEDIA_URL_ALLOW_REDIRECTS=0 \
    VLLM_CACHE_ROOT=/data/engine/cache

# Build-time checks run with -B: a .pyc of a bind-mounted file would be left in the image and its
# bytes differ between builds (the image must rebuild to the same digest; 24 Dec).
# The installed vLLM must be 0.35.0 with an audited engine-log ruleset (engine_log_rules.py,
# vLLM upgrade review), and the flags that keep request and access logging off and
# media fetching closed (engine_cmd.py IMAGE_CHECKED_FLAGS; a unit test keeps this list equal to
# it) must exist in it, or the build fails. Read
# from vLLM's source: its help screen needs a GPU, the build machine has none. Not left in the image.
# `--disable-log-stats` is deliberately NOT in this list: in vLLM 0.35 it also removes every
# `vllm:*` metric, so the box would report no room and get no requests. Its stats line and metrics
# carry counts and server-config labels only (engine_cmd.py has the review).
RUN --mount=type=bind,source=image/check_vllm_flags.py,target=/tmp/check_vllm_flags.py \
    --mount=type=bind,source=src/trishool_miner/agent/engine/engine_log_rules.py,target=/tmp/engine_log_rules.py \
    python3 -B /tmp/check_vllm_flags.py --vllm-version "$VLLM_VERSION" --log-rules /tmp/engine_log_rules.py --no-enable-log-requests --disable-uvicorn-access-log --allowed-media-domains --limit-mm-per-prompt --kv-transfer-config

# TOPLOC on a CPU engine: vLLM 0.35's hidden-states connector copies with CUDA streams, events and
# pinned memory only, so on a CPU engine the first finished request killed the engine
# ("pin_memory=True requires a CUDA ... backend"). The patch adds a
# CPU branch (copy inline); the GPU path is unchanged. It fails the build if vLLM's source differs.
RUN --mount=type=bind,source=image/patch_hidden_states_cpu.py,target=/tmp/patch_hidden_states_cpu.py \
    if [ "$HS_CPU_PATCH" = "1" ]; then python3 -B /tmp/patch_hidden_states_cpu.py; fi

# vLLM 0.35's glm47 output parser (Python front end) swallowed a `</think>` the model writes after
# reasoning has ended, so an answer that quotes the tag lost those characters. The patch keeps it
# as answer text; it fails the build if vLLM's source has moved. The Rust front end's parser
# already keeps it.
RUN --mount=type=bind,source=image/patch_glm47_later_think_end.py,target=/tmp/patch_glm47_later_think_end.py \
    if [ "$GLM47_THINK_PATCH" = "1" ]; then python3 -B /tmp/patch_glm47_later_think_end.py | grep -q '^patched:'; fi

# GLM-5.4 (vLLM glm_loop) with a ModelOpt NVFP4 checkpoint: vLLM looks quantized layers up by
# virtual slot, the checkpoint names physical layers (KeyError at slot 82, 24 Dec). The patch
# rewrites the keys once per load; it fails the build if vLLM's source has moved.
RUN --mount=type=bind,source=image/patch_glm_loop_nvfp4.py,target=/tmp/patch_glm_loop_nvfp4.py \
    if [ "$GLM_LOOP_PATCH" = "1" ]; then python3 -B /tmp/patch_glm_loop_nvfp4.py | grep -q '^patched:'; fi

# supervisor.py + controlfile.py + engine_cmd.py + crash_reason.py + start_phase.py + engine_log.py
# + engine_log_rules.py are stdlib-only and live flat next to each other.
COPY src/trishool_miner/agent/engine/supervisor.py src/trishool_miner/agent/engine/controlfile.py \
     src/trishool_miner/agent/engine/engine_cmd.py src/trishool_miner/agent/engine/toploc_server.py \
     src/trishool_miner/agent/engine/crash_reason.py src/trishool_miner/agent/engine/start_phase.py \
     src/trishool_miner/agent/engine/engine_log.py \
     src/trishool_miner/agent/engine/engine_log_rules.py \
     /opt/trishool/

# The model family's fixed flags (engine_cmd.py image profile): checked against the allow-list
# and every flag looked up in the installed vLLM's source, or the build fails. A profile that
# serves through the Rust front end (rust_frontend) also needs vllm-rs, its audited log ruleset
# and vLLM passing it the start-up limit (check_vllm_flags.py --rust-frontend).
COPY image/profiles/ /tmp/profiles/
RUN --mount=type=bind,source=image/check_vllm_flags.py,target=/tmp/check_vllm_flags.py \
    if [ -n "$ENGINE_PROFILE" ]; then \
      cp "/tmp/profiles/$ENGINE_PROFILE.json" /opt/trishool/engine_profile.json && \
      python3 -B -c "import sys; sys.path.insert(0, '/opt/trishool'); import engine_cmd; \
p = engine_cmd.load_profile(); assert p and p.get('name') == '$ENGINE_PROFILE', p; print('profile', p)" && \
      RUST=$(python3 -B -c "import sys; sys.path.insert(0, '/opt/trishool'); import engine_cmd; \
print('--rust-frontend' if engine_cmd.uses_rust_frontend(engine_cmd.load_profile()) else '')") && \
      python3 -B /tmp/check_vllm_flags.py --log-rules /opt/trishool/engine_log_rules.py $RUST \
        --attention-backend --kernel-config --speculative-config \
      || exit 1; \
    fi; rm -rf /tmp/profiles

# Every environment name the image sets must be reviewed: kept for the engine, fixed, or known to
# be dropped (supervisor.py). A new base image that adds one fails here until someone looks.
RUN python3 -B -c "import os, sys; sys.path.insert(0, '/opt/trishool'); import supervisor; \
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
