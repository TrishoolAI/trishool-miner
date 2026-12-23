# syntax=docker/dockerfile:1
# trishool-box: the one-container box for a non-TEE (operator-attested) server. The engine image
# plus the agent (its own Python 3.12), started by `trishool_miner.agent.one_box`; a miner runs it with only
# `-e TRISHOOL_MINER_KEY=...` (image/README.md "Non-TEE box"). Never used on a TEE box.
# Build context = repo root. Release builds pass every ARG; the image refuses to build without
# the two digests it reports (a container cannot read its own digest, so the box reports the
# agent + engine images it was built from: the same build record as the two-container compose).
#   docker buildx build --platform linux/amd64 -f image/box.Dockerfile \
#     --build-arg ENGINE_IMAGE=ghcr.io/trishoolai/trishool-engine@sha256:<e> --build-arg ENGINE_DIGEST=sha256:<e> \
#     --build-arg AGENT_DIGEST=sha256:<a> --build-arg BOX_RELEASE_ID=<id> -t ghcr.io/trishoolai/trishool-box:<ver> .
ARG PYTHON_BASE=python:3.12-slim@sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217
ARG ENGINE_IMAGE=trishool-engine:dev

# The agent needs Python 3.12; the engine image's Python is vLLM's (3.14 in vLLM 0.35). So the
# agent gets its own portable CPython 3.12 (python-build-standalone via uv: needs glibc >= 2.17)
# and its own venv from the lock, at the same path in both stages. vLLM's packages are untouched.
FROM ${PYTHON_BASE} AS agent
ARG UV_VERSION=0.7.6
ARG AGENT_PYTHON=3.12.10
ENV UV_PYTHON_INSTALL_DIR=/opt/trishool-agent/python \
    UV_PROJECT_ENVIRONMENT=/opt/trishool-agent/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON_PREFERENCE=only-managed
RUN pip install --no-cache-dir "uv==${UV_VERSION}"
WORKDIR /src
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv python install "${AGENT_PYTHON}" \
    && uv sync --frozen --no-dev --no-editable --python "${AGENT_PYTHON}" \
    && /opt/trishool-agent/venv/bin/python -c "import trishool_miner.agent.one_box"

FROM ${ENGINE_IMAGE}
ARG ENGINE_IMAGE
ARG ENGINE_DIGEST
ARG AGENT_DIGEST
ARG BOX_RELEASE_ID
ARG PLATFORM_LINE_URL=
ARG PLATFORM_CONTROL_PUBKEY=
ARG DEV_LINE_URL=
ARG DEV_CONTROL_PUBKEY=

COPY --from=agent /opt/trishool-agent /opt/trishool-agent
COPY image/defaults/ /etc/trishool/
# The strict seccomp profile, for the miner to copy to the host once (README "Run a box").
COPY image/seccomp/trishool-strict.json /etc/trishool/trishool-strict.json
RUN set -eu; \
    hex64() { printf '%s' "$2" | grep -Eq '^sha256:[0-9a-f]{64}$' || { echo "$1 must be sha256:<64 hex>"; exit 1; }; }; \
    both() { if [ -n "$2" ] && [ -n "$3" ]; then return 0; fi; if [ -z "$2$3" ]; then return 1; fi; echo "$1: set both or neither"; exit 1; }; \
    hex64 ENGINE_DIGEST "$ENGINE_DIGEST"; hex64 AGENT_DIGEST "$AGENT_DIGEST"; \
    case "$ENGINE_IMAGE" in *@"$ENGINE_DIGEST") ;; *) echo "ENGINE_IMAGE must be pinned @ENGINE_DIGEST"; exit 1;; esac; \
    test -n "$BOX_RELEASE_ID"; \
    printf 'TRISHOOL_AGENT_IMAGE_DIGEST=%s\nTRISHOOL_ENGINE_IMAGE_DIGEST=%s\nTRISHOOL_BOX_RELEASE_ID=%s\n' \
        "$AGENT_DIGEST" "$ENGINE_DIGEST" "$BOX_RELEASE_ID" >> /etc/trishool/box.env; \
    if both PLATFORM_LINE_URL/PLATFORM_CONTROL_PUBKEY "$PLATFORM_LINE_URL" "$PLATFORM_CONTROL_PUBKEY"; then \
        printf 'TRISHOOL_LINE_URL=%s\nTRISHOOL_CONTROL_PUBKEY=%s\n' "$PLATFORM_LINE_URL" "$PLATFORM_CONTROL_PUBKEY" >> /etc/trishool/box.env; \
    fi; \
    if both DEV_LINE_URL/DEV_CONTROL_PUBKEY "$DEV_LINE_URL" "$DEV_CONTROL_PUBKEY"; then \
        printf 'TRISHOOL_LINE_URL=%s\nTRISHOOL_CONTROL_PUBKEY=%s\n' "$DEV_LINE_URL" "$DEV_CONTROL_PUBKEY" > /etc/trishool/env/dev.env; \
    else \
        rm /etc/trishool/env/dev.env; \
    fi; \
    id -u 10001 >/dev/null 2>&1 || useradd --uid 10001 --user-group --no-create-home --shell /bin/sh trishool; \
    for network in "" $(ls /etc/trishool/env | sed 's/\.env$//'); do \
        if [ -z "$network" ] && [ -z "$PLATFORM_LINE_URL" ]; then continue; fi; \
        TRISHOOL_ENV="$network" TRISHOOL_MINER_KEY=trmk_build_check /opt/trishool-agent/venv/bin/python -c \
            "from trishool_miner.agent.config import AgentConfig; AgentConfig.from_env()"; \
    done

ENTRYPOINT ["/opt/trishool-agent/venv/bin/python", "-m", "trishool_miner.agent.one_box"]
CMD []
