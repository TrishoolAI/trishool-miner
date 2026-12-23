# syntax=docker/dockerfile:1

# trishool-agent image. Build context = repo root (trishool-miner/).
#   docker buildx build --platform linux/amd64 -f image/agent.Dockerfile \
#       --build-arg SOURCE_DATE_EPOCH=0 --provenance=false --sbom=false \
#       --output type=registry,rewrite-timestamp=true,push=true,unpack=false,name=ghcr.io/trishoolai/trishool-agent:ver .
# PYTHON_BASE is the linux/amd64 manifest of python:3.12-slim (3.12.16-slim-trixie),
# the image whose layers this build starts from:
# sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217
# The syntax frontend applies SOURCE_DATE_EPOCH to created timestamps. Export with
# rewrite-timestamp so COPY and layer tar headers use that epoch instead of the clock.
# nvidia-smi is NOT installed here: the compose file reserves the GPU with capabilities
# [gpu, utility] and the NVIDIA container toolkit injects nvidia-smi at run time.
ARG SOURCE_DATE_EPOCH=0
ARG PYTHON_BASE=python:3.12-slim@sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217
FROM ${PYTHON_BASE}

ARG UV_VERSION=0.7.6
ARG SOURCE_DATE_EPOCH
ENV SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH} \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH

# pip stamps the files it writes with the clock. Clamp those mtimes to the epoch
# after the install, or the layer changes on every build.
RUN pip install "uv==${UV_VERSION}" \
    && find /usr/local -mtime -1 -depth -exec touch -h -d "@${SOURCE_DATE_EPOCH}" {} +

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable \
    && pip uninstall -y uv \
    && rm -rf /app/src /root/.cache \
    && find /opt/venv -name uv_cache.json -delete \
    && find /opt/venv -name RECORD -exec sed -i '/uv_cache.json/d' {} + \
    && find /opt/venv /usr/local /app -mtime -1 -depth -exec touch -h -d "@${SOURCE_DATE_EPOCH}" {} +

# Non-root. /data is the mount point of the box's encrypted data volume.
# useradd records today's day count in /etc/shadow; pin that field so the layer
# does not depend on the build date, then clamp the files this step wrote.
RUN useradd --uid 10001 --user-group --no-create-home --shell /bin/sh trishool \
    && sed -i 's/^\(trishool:[^:]*:\)[0-9][0-9]*/\10/' /etc/shadow \
    && mkdir -p /data \
    && chown 10001:10001 /data \
    && find /etc /var /data -mtime -1 -depth \
        ! -path /etc/hosts ! -path /etc/hostname ! -path /etc/resolv.conf \
        -exec touch -h -d "@${SOURCE_DATE_EPOCH}" {} +
USER 10001:10001
WORKDIR /data

ENTRYPOINT ["python", "-m", "trishool_miner.agent"]
