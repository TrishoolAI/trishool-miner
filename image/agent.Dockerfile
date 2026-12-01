# trishool-agent image. Build context = repo root (trishool-miner/).
#   docker buildx build --platform linux/amd64 -f image/agent.Dockerfile \
#       --build-arg SOURCE_DATE_EPOCH=0 -t trishool-agent:dev .
# Release builds pass PYTHON_BASE=python:3.12-slim@sha256:<digest>.
# nvidia-smi is NOT installed here: the compose file reserves the GPU with capabilities
# [gpu, utility] and the NVIDIA container toolkit injects nvidia-smi at run time.
ARG PYTHON_BASE=python:3.12-slim
FROM ${PYTHON_BASE}

ARG UV_VERSION=0.7.6
ARG SOURCE_DATE_EPOCH=0
ENV SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH} \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH

RUN pip install "uv==${UV_VERSION}"

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable \
    && pip uninstall -y uv \
    && rm -rf /app/src /root/.cache

# Non-root. /data is the mount point of the box's encrypted data volume.
RUN useradd --uid 10001 --user-group --no-create-home --shell /bin/sh trishool \
    && mkdir -p /data \
    && chown 10001:10001 /data
USER 10001:10001
WORKDIR /data

ENTRYPOINT ["python", "-m", "trishool_miner.agent"]
