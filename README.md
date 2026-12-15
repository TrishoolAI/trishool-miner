# trishool-miner

Trishool miner for Bittensor subnet 23: sealed-VM bootstrap, worker agent, engine configuration, wire protocol and the miner CLI.

## Run a box

You need one secret: your **Miner Key** (`trmk_…`, from the subnet site's miner pages).
Everything else is built into the image. `--stop-timeout 45` lets the engine stop cleanly;
`--init` reaps stray processes. The first `docker run` feeds the box's strict seccomp profile from
the image to the second on stdin, so nothing is installed on the host; the hardening flags make the
container read-only and keep only the capabilities its starter needs to hand the data folders to
the agent. Docker makes the two data folders if they are missing. Each `--tmpfs` names its mode:
without one, Docker 29 brings it back owned by root after a restart and the agent cannot write it.

**Box minimums:** a CPU-only box (no GPU; dev test boxes only, production refuses them) needs at
least **16 GB RAM**. On 8 GB the CPU engine ran out of memory while loading and the box stalled;
on 16 GB the same box loaded, served and healed itself.

**Non-TEE server** (one container):

```bash
docker run --rm --entrypoint cat "<box image reference>" /etc/trishool/trishool-strict.json \
  | docker run -d --name trishool-box --restart always --init --stop-timeout 45 \
  --gpus all --shm-size 16g \
  --read-only --tmpfs /tmp:mode=1777 --tmpfs /root:mode=0700 --tmpfs /run/trishool:mode=0700 \
  --cap-drop ALL --cap-add CHOWN --cap-add DAC_OVERRIDE --cap-add FOWNER \
  --cap-add SETUID --cap-add SETGID --cap-add KILL \
  --security-opt no-new-privileges \
  --security-opt seccomp=/dev/stdin \
  -e TRISHOOL_MINER_KEY="trmk_..." \
  -v /data/trishool/runtime:/data -v /data/trishool/models:/data/models \
  "<box image reference>"
```

**TEE server (dstack):** take the release's `app-compose.json` as published (never edit it: its
hash is what the network admits) and put only the key in `.env`:

```bash
echo 'TRISHOOL_MINER_KEY=trmk_...' > .env
```

then deploy it with your dstack tool, which encrypts `.env` to the box (for example
`dstack-cloud deploy`, or `vmm-cli deploy --compose app-compose.json --env-file .env`).

Staff testing on another network add `-e TRISHOOL_ENV=dev` (or put it in a second env file);
miners never need it. Settings set in the environment still override the image's defaults; the
box logs `env_redundant` naming any it no longer needs. See `image/README.md` for every setting.

## Develop

```bash
uv sync
make hooks
make check
```

Standards: [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) and [docs/MINER_STANDARDS.md](docs/MINER_STANDARDS.md).
