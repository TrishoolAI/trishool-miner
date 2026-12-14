# syntax=docker/dockerfile:1
# trishool-training image: the training user's environment (training design D18, §5.3). Build
# context = repo root. It is the engine image (CUDA, PyTorch, transformers) plus OpenSSH, run as
# uid 20001 with no root. Its walls come from compose (release.py training rules): read-only root,
# no capabilities, no-new-privileges, the strict seccomp profile; a setuid binary gives nothing.
ARG ENGINE_IMAGE=trishool-engine:dev
FROM ${ENGINE_IMAGE}
USER 0
RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-server \
    && rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_* \
    && groupadd --gid 20001 trishool-train \
    && useradd --uid 20001 --gid 20001 --no-create-home --home-dir /scratch/home \
        --shell /bin/bash trishool-train \
    && install -d -o 20001 -g 20001 -m 0750 /scratch
COPY image/training/sshd_config /etc/trishool/sshd_config
COPY --chmod=0755 image/training/entrypoint.sh /usr/local/bin/trishool-training
ENV HOME=/scratch/home
USER 20001:20001
WORKDIR /scratch
ENTRYPOINT ["/usr/local/bin/trishool-training"]
