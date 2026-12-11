# trishool-miner

Trishool miner for Bittensor subnet 23: sealed-VM bootstrap, worker agent, engine configuration, wire protocol and the miner CLI.

## Run a box

You need one secret: your **Miner Key** (`trmk_…`, from the subnet site's miner pages).
Everything else is built into the image. `--stop-timeout 45` lets the engine stop cleanly;
`--init` reaps stray processes.

**Non-TEE server** (one container):

```bash
mkdir -p /data/trishool/runtime /data/trishool/models
docker run -d --name trishool-box --restart always --init --stop-timeout 45 \
  --gpus all --shm-size 16g \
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
