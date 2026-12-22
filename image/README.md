# image — the Trishool box release

A **box release** = a pinned dstack production guest OS (v0.6.x, NVIDIA variant) + **our compose
file**. dstack measures the compose file (via `app-compose.json`) into RTMR3 as the *compose hash*;
any change (a port, an extra container, an env value) changes the hash and the box gets no keys.

Layout
- `agent.Dockerfile`, `engine.Dockerfile` — the two images (build context = repo root).
- `src/trishool_miner/bootstrap/release.py` (`python -m trishool_miner.bootstrap.release`) — canonical compose dict, YAML emitter, sealed-box
  lint, `app-compose.json` builder, compose hash, CLI. Tested by `tests/unit/bootstrap/`.
- `compose/docker-compose.template.yml` (GPU, release), `compose/docker-compose.cpu.template.yml`
  (dev CPU-only VM) — **generated** from the dict (`make compose-template`; a test keeps them in sync).
- `compose/docker-compose.dev.yml` — local `docker compose` testing (fake TEE, not a release).
- `values.dev.json`, `values.dev-cpu.json` — example values (placeholders for keys/URLs).
- `box.Dockerfile` — the one-container **non-TEE** box (engine image + agent, started by
  `trishool_miner.agent.one_box`), run with one `docker run` and only the Miner Key (below).
  `defaults/` — its baked-in settings. (`TRISHOOL_TEE_MODE=fake` is dev only; the release lint
  rejects it.)

## Settings (one-key start)

A miner gives one value, `TRISHOOL_MINER_KEY`. The agent reads, lowest first: the image's
`/etc/trishool/box.env` → `/etc/trishool/env/<TRISHOOL_ENV>.env` (staff only, e.g. `dev`; an
unknown name stops the box) → the environment. A defaults file never holds the Miner Key. Names
set in the environment that equal the image's value, or that the agent no longer reads, are
logged once as `env_redundant` and still honoured (old composes keep working).

| Setting | Class | Where it comes from |
|---|---|---|
| `TRISHOOL_MINER_KEY` (or `_FILE`: mode 0400, owned by uid 10001) | **keep** | the miner: `-e` (non-TEE) or the encrypted `.env` (TEE) |
| `LINE_URL`, `CONTROL_PUBKEY` | default | box image build args `PLATFORM_*` (`DEV_*` → `env/dev.env`, else that file is removed); TEE: measured compose |
| `BOX_RELEASE_ID`, `AGENT_IMAGE_DIGEST`, `ENGINE_IMAGE_DIGEST` | default | stamped by the box image build; TEE/compose: the compose |
| `TEE_MODE`, `CONFIDENTIAL`, `GPU_REPORT`, `ALLOW_INSECURE_LINE`, `DATA_DIR`, `ENGINE_URL`, `KV_EVENTS_URL`, `ENGINE_HEALTH_URL`, `ENGINE_LOG`, `WEIGHTS_DIR` | default | `defaults/box.env`; TEE: measured compose |
| `DSTACK_SOCKET`, `STATE_FILE`, `SSH_PRINCIPAL`, `CONTROL_DIR`, `ENGINE_LOG_DIR`, `ENGINE_FILE`, timing/tuning (`*_S`, `GPU_EVERY`, `MAX_IN_FLIGHT`, `BACKUP_AFTER`, `ENGINE_LOG_MAX_BYTES`, `SUPERVISOR_POLL_S`) | default | code defaults |
| `LINE_BACKUP_URL`, `SSH_CA_PUBKEYS`, `PATCH_ID` | default (empty) | none at launch; set by the platform's release when used |
| `ENV`, `DEFAULTS_DIR`, `REBOOT_COMMAND`, `BOOT_ID_FILE`, `MEMORY_PEAK_FILE`, `AGENT_UID/GID` | dev-only | tests and staff |
| `DECLARED_PROFILE`, `EXPECT_GPUS`, `GPU_PROOF`, `GPU_COUNT`, `NVSWITCH_COUNT` | unused | ignored (logged as `hardware_env_ignored`); the agent detects its GPUs, NVSwitches and GPU proof, and the platform reads the box type from that proof |

Nothing is fetched from the platform after the key authenticates: every value above is either
public and fixed per image, or a security setting that must be measured (TEE) or stamped (non-TEE).

## Non-TEE box (one container)

        docker run --rm --entrypoint cat REGISTRY/trishool-box@sha256:<digest> /etc/trishool/trishool-strict.json \
      | docker run -d --name trishool-box --restart always --init --stop-timeout 45 \
      --gpus all --shm-size 16g \
      --read-only --tmpfs /tmp:mode=1777 --tmpfs /root:mode=0700 --tmpfs /run/trishool:mode=0700 \
      --cap-drop ALL --cap-add CHOWN --cap-add DAC_OVERRIDE --cap-add FOWNER \
      --cap-add SETUID --cap-add SETGID --cap-add KILL \
      --security-opt no-new-privileges \
      --security-opt seccomp=/dev/stdin \
      -e TRISHOOL_MINER_KEY="trmk_..." \
      -v /data/trishool/runtime:/data -v /data/trishool/models:/data/models \
      REGISTRY/trishool-box@sha256:<digest>

Docker makes the two host folders if they are missing, and the root starter hands `/data` and
`/data/models` to the agent (`one_box.prepare_data`): nothing to prepare on the host.

Hardening (TS6): read-only root (`/tmp`, root's home and `/run/trishool` are memory-only, each with its mode written in; compiled kernels go to
`/data/engine/cache`), no privilege gain, the strict seccomp profile (`seccomp/`, Docker's default
minus capability-gated and cross-process memory calls), and every capability dropped except
CHOWN, DAC_OVERRIDE, FOWNER (hand `/data` and the control folder to the agent), SETUID, SETGID
(start the agent as uid 10001) and KILL (stop it). Where the host allows, run Docker with
`userns-remap` so root in the box is not root on the host; the box reports it before a training
claim and refuses a claim on a host kernel older than 5.15 (`agent/host_check.py`).

Hardening per container (non-TEE; the sealed TEE compose's own rules are under "Rules enforced"):

| Container | Root | User | Capabilities | Seccomp | Network | Mounts |
|---|---|---|---|---|---|---|
| agent (compose) | read-only, tmpfs /tmp (1777) | 10001 | none | strict | egress + box (+ `launcher_net`, `training_net` on a v1 box) | data volume, Miner Key secret; v1 box: writes `training-access`, reads `training-sshd-log` |
| prepare (compose, runs once) | read-only | 10001 | none | strict | box only | data volume: makes `/data/models` before the engine is created |
| engine (compose) | read-only, tmpfs /tmp (1777), home + /run/trishool (10001, 0700) | 10001 | none | strict | box only | data volume, weights read-only |
| one-container box | read-only, tmpfs /tmp, /root, /run/trishool | root starter → agent 10001 | CHOWN, DAC_OVERRIDE, FOWNER, SETUID, SETGID, KILL | strict | host's default bridge | /data, /data/models |
| training (`training.Dockerfile`: the engine image + OpenSSH) | `hardening.harden()`, `init` | 20001 (`trishool-train`) | none | strict | `training_net` (internal; the agent is its only peer, for the SSH relay) + `training_egress` (outbound only for downloads: no published ports, no other service on it) | scratch volume; `training-access` read-only (in memory: the allow-list as `authorized_keys`, this job's host key and certificate, written by the agent); `training-sshd-log` (in memory: sshd's log, which the agent reads to cut a key's sessions) |
| launcher (added by TS4) | `hardening.harden()` | as TS4 sets | none | strict | `launcher_net` only (internal, shared with the agent alone) | **only** the Docker socket; the only service allowed it; no privileged, no host network/pid/ipc/userns (`hardening.launcher_violations`) |

The supervisor runs as root and the agent as uid 10001; the Miner Key is only in the agent's
environment (root in the container can still read the starter's; the miner owns this host). On a non-TEE box the miner controls the host, so the TEE compose's split
networks would protect nothing; the box's trust stays `operator_attested` (staff approve its box
key and build). XID faults are read through NVML (no `/dev/kmsg` device is passed).

Every tmpfs names its mode, and a private one its owner (`uid=10001,gid=10001,mode=0700`); the
lint refuses one that does not. Without options, Docker 29 mounts a tmpfs 1777 on the first start
but root 755 after any container restart, so the engine could no longer write `engine.json` and
the box was marked failed after a crash restart, a reboot or a rollback.

On a clean host the operator compose's one-shot `prepare` step (the agent image, `mkdir -p
/data/models`) runs before the engine is created: Docker refuses the engine's read-only
`/weights` subpath mount while that folder does not exist. A fresh data volume copies the agent
image's `/data`, so it is owned by the box user. The compose needs no host step.

## Training container (v1 box)
The operator value `TRAINING_IMAGE` (by digest) is `training.Dockerfile`: the engine image plus
OpenSSH, run as `trishool-train` (uid 20001, home `/scratch/home`). Its entrypoint waits for the
job's host key and certificate in `/run/trishool-training`, then runs `sshd` as that user
(`training/sshd_config`: keys only, no root, no passwords, local forwards and SFTP only) and
starts it again when the certificate changes. The agent writes those files; for each allowed
training session it opens one TCP connection to `training:2222` and copies the sealed bytes, within
the session's `ssh_window` credit. Cut access at the box: the agent rewrites `authorized_keys`, and
closes every open session that sshd's log does not show on a key still allowed. sshd runs as the
training user, so this second lock holds against outsiders, not against someone already inside;
the door's own cut never relies on it.

## Rules enforced
The sealed (dstack) compose: exactly `trishool-agent`, `engine`, `launcher` and `training`
(release values `TRAINING_IMAGE`, by digest, and `LAUNCHER_ORDER_PUBKEY`, the admin order keys,
comma-separated; left out, a release pins the production admin keys, `PRODUCTION_ORDER_KEYS`).
The launcher and training follow the v1 box rules below the core ones (`_launcher_box_violations`):
the launcher alone mounts `/var/run/docker.sock`, runs the agent image as root with no
capabilities on `launcher_net` only, and is given only the order key (it has no project name: it
reads its own compose label);
training runs its pinned image as uid 20001 with `init`, on exactly `training_net` (internal,
shared with the agent for the SSH relay) and `training_egress` (its one network with a way out, for
model, dataset and package downloads; no `ports`, and no other service may join it), with only its
scratch and in-memory access volumes, and is the one service whose image may name `ssh`. Both are
read-only, drop every capability and set `no-new-privileges`. dstack writes only the compose, so
no seccomp file can sit beside it: both keep Docker's default profile, and any `seccomp=` option is
refused. A confidential release still carries no SSH CA key (training SSH does not use it).
The core rules, for agent and engine: images by digest only; no `ports`/`expose`,
`privileged`, `cap_add`, `devices`, `network_mode`/`pid`/`ipc` (host), `command`/`entrypoint`,
`env_file`; any key outside an allow-list is rejected; no `ssh` in image/command; volumes only the
named data volume at `/data` (+ `/var/run/dstack.sock` on **trishool-agent only**), never docker.sock;
GPU only via `deploy.resources.reservations.devices` (nvidia; `gpu`/`utility`); networks exactly
`egress` (agent only, outbound) and `box` (`internal: true`, agent + engine; engine only on `box`);
`TRISHOOL_MINER_KEY` must be the literal `${TRISHOOL_MINER_KEY}`; release mode also requires
`TEE_MODE=dstack`, `ALLOW_INSECURE_LINE=false` + GPU reservation (no hardware values: the agent detects them).
Agent: `read_only` rootfs + tmpfs `/tmp`, `cap_drop: ALL`, `no-new-privileges`, non-root user.
Engine: `shm_size: 16gb` (no `ipc: host`), no `ports`, network `box` only, and the weights read-only at
`/weights` (the data volume's `models` subpath; the agent downloads to `/data/models/<release>`, the
supervisor points vLLM at `/weights/<release>`).

Engine tuning: on 1× H100 vLLM's default `max_num_seqs` of 1024 fails for this model family, so the
signed engine settings should set `max_num_seqs` to 256 (the box never hardcodes it). The compile cache
is `/data/engine/cache` (`VLLM_CACHE_ROOT` in the engine image), so a later run reuses it. The base
`vllm/vllm-openai` image already carries the CUDA runtime, so the Dockerfile installs no second toolkit.
Every engine command includes `--enable-prompt-tokens-details` (vLLM 0.34.0, default off). That flag
lives in the engine image, and the measured compose pins that image by digest, so a release cannot
turn the cached-token count off. vLLM 0.34.0 always accepts a request field `cache_salt` (no
server flag turns it on or off): 1 to 128 characters, none of `@ / \` or NUL, mixed into the
hash of the prompt's first cache block, so prompts with different salts never share cached
blocks. The agent sets it from `trishool.cache_salt` (the gateway's per-account salt: 64 hex), or
for a sealed request with its own salt, SHA-256 hex of both (64 hex). The salt lives in the agent
image, which the measured compose pins by digest. Each v2 receipt signs it as `cache`.

When a release sets `engine_settings.cache_events` to true, the command also passes
`--kv-events-config` with the publisher bound at `tcp://*:5557` inside the engine container.
The engine is only on the internal `box` network and the compose lint rejects a published port,
so that port cannot be reached from outside the box. The agent reads `/metrics` for cache use
and the waiting-request count. vLLM serves that page by default; the command does not disable it.

## Miner Key (secret, per miner, not in the compose hash)
The compose only contains `TRISHOOL_MINER_KEY: ${TRISHOOL_MINER_KEY}`. `app-compose.json` has
`"allowed_envs": ["TRISHOOL_MINER_KEY"]`; the miner supplies the value as dstack **encrypted env**
(`vmm-cli ... --env-file`/ dstack-cloud env, encrypted to the app's env key and decrypted in the CVM
into the compose environment). dstack rejects any env not in `allowed_envs`; the value is not part of
`app-compose.json`, so the hash never depends on it (test: `test_compose_hash_independent_of_miner_key`).
dstack 0.6 stops boot if an encrypted env cannot be decrypted (needs a KMS: `KEY_PROVIDER=kms`;
see checklist for the `local` key provider).

## Reboot helper
The agent container is unprivileged and cannot reboot the VM. `app-compose.json` always carries a
measured `pre_launch_script` that starts a root helper (`trishool-reboot-helper`, transient systemd
unit). Every 5 s it looks for `.trishool/reboot-request` in the host path of the data volume
(`dstack_trishool-data`); on the line-down watchdog's request it removes the file and force-reboots.
Dev only: `RESTART_AFTER_S` shortens the offline process restart (needs `--allow-tags`).
`REBOOT_AFTER_S` is still written into the agent environment; it does not reboot an outage.

## Deploying without the pre_launch_script (dev only)
Both need `--allow-tags`.
- `DATA_INIT: true` adds `data-init`, a one-shot root step that does the script's volume job: it
  creates `/data/models` and gives it to the box user. Without the script or this step, Docker
  refuses the engine's read-only `/weights` mount on a fresh volume. The agent and the engine wait
  for it to complete. The lint accepts only its exact shape.
- `ENGINE_NO_PROGRESS_S` sets the agent's stuck-engine window in seconds. A large model's first
  steps move no token counter for minutes. CPU boxes already render 1800.

## Agent concurrency (dev only)
`MAX_IN_FLIGHT` (1 to 256, needs `--allow-tags`) is the number of chats the agent declares and
takes at once; the agent's default is 64, and a CPU box renders 4. A large GPU box can serve more
than 64, so a test box may declare up to 256 and let the engine's own limit decide.

## Compose hash
`compose_hash = SHA-256(bytes of app-compose.json)` — dstack-util hashes the file as deployed
(`sha256_file(app-compose.json)`, event `compose-hash` in RTMR3). Bytes are produced the way the dstack
SDKs do (docs/normalized-app-compose.md): keys sorted recursively, compact separators, UTF-8 without
ASCII escaping. `release.py` writes exactly those bytes; **deploy that file unmodified**.
`app-compose.json` fields: `manifest_version "3"`, `name`, `runner "docker-compose"`,
`docker_compose_file`, `kms_enabled`/`local_key_provider_enabled`, `gateway_enabled false`,
`public_logs false`, `public_sysinfo false`, `public_tcbinfo false`, `allowed_envs`,
`no_instance_id false`, `secure_time true`. Note: with GPUs attached dstack 0.6 attests them by
default (`requirements.gpu_policy`, also measured as `gpu-policy-hash`); we leave it at the default.

## Phala Cloud: gateway off by default
Phala's gateway is **off** by default (decided 22 Dec, after the dev H200 served and passed
trishool-verify with it off): a box only dials out to our hub, so it needs no inbound route. Off is
measured as `gateway_enabled false`, `tproxy_enabled false`, `features ["kms"]`. `phala-provision`
sends that; with the Phala CLI pass `--no-gateway`. Only a release that truly needs inbound access
turns it on (`phala-provision --gateway`, or the CLI without `--no-gateway`), and that is a
different compose hash.

## Phala Cloud: gateway ports
`release.py render` also writes `phala.toml`: a `[port_policy]` that lets Phala's gateway forward
only 8090 (dstack's guest agent), never 22 and never a port of ours. The policy is kept with the
gateway off too (it is measured either way). Run `phala deploy --no-gateway` from the
render folder so the CLI sends it, on create and on update; without it a new CVM set up for SSH
opens 22, and an update keeps whatever the CVM had. The policy is measured into Phala's
app-compose, so predict that compose hash with it. Our own dstack hosts run no gateway; their
`app-compose.json` is unchanged.

Two things the Phala CLI (1.3.1) does with this file:
- Deploy with `--compose docker-compose.yml`, never `--app-compose`. From a folder whose
  `phala.toml` has `[port_policy]`, `--app-compose` is refused before anything is created ("Do not
  combine [port_policy] in phala.toml with --app-compose").
- Updating a CVM in place whose current policy forwards 22 closes 22, which the CLI asks you to
  confirm. In a script or with `--json` it stops instead, so pass `--confirm-close 22`.
  `phala port-policy show --cvm-id <vm_uuid>` reads a CVM's policy.

## Phala Cloud: register and deploy (one command, one approval)
Phala measures its own app-compose, not the render's: it adds its fields (gateway off, its KMS as
`key_provider_id`, storage, the port policy), so the render's compose hash is never the hash a Phala
box boots with. `phala-provision --values` renders for the phala host too, so there is no separate
`render` and no sources file (image refs as `name:tag@sha256:…`, a committed checkout: see below):

    python -m trishool_miner.bootstrap.release phala-provision --values my.json --out OUT \
        --name NAME --instance-type tdx.xlarge --os-image dstack-0.6.7 \
        --phala-key-file KEY                                                      # creates nothing
    trishool-admin register-release OUT/release.json ...                          # the one approval
    python -m trishool_miner.bootstrap.release phala-commit --out OUT \
        --phala-key-file KEY --miner-key-file MINER_KEY                            # after approval

`phala-provision` asks Phala for the app-compose it would measure, refuses if Phala changed any
field of ours (compose file, pre-launch script, envs, logs, KMS, port policy, the gateway setting)
and writes Phala's exact text and hash into `release.json`'s `register`. `phala-commit` creates the
CVM from that same provision, with the Miner Key sealed to the app's env key, so the box boots the
registered hash.
Don't `phala deploy` a registered release: a fresh provision is a new app, and may be a new hash.

## Build images
From the repo root (linux/amd64). Each Dockerfile pins its base image by digest in an `ARG` default, so
no base needs passing:

    make images        # trishool-agent:dev, trishool-engine:dev (local tags, for testing only)

Agent (the release command in `agent.Dockerfile`'s header): file times are fixed to
`SOURCE_DATE_EPOCH`, and `rewrite-timestamp` applies it to the layer tar headers too.

    docker buildx build --platform linux/amd64 -f image/agent.Dockerfile \
        --build-arg SOURCE_DATE_EPOCH=0 --provenance=false --sbom=false \
        --output type=registry,rewrite-timestamp=true,push=true,unpack=false,name=REGISTRY/trishool-agent:<ver> .

Engine: the base defaults to vLLM v0.35.0 by digest (`VLLM_IMAGE` in `engine.Dockerfile`); the build
fails unless the installed vLLM is 0.35.0 with an audited log ruleset (see "Upgrading vLLM").

    docker buildx build --platform linux/amd64 -f image/engine.Dockerfile \
        -t REGISTRY/trishool-engine:<ver> --push .

CPU engine (dev CPU boxes): the same, on vLLM's CPU image, pinned in `CPU_ENGINE_BUILD_ARGS`
(`src/trishool_miner/bootstrap/release_register.py`), which the register then records:

    docker buildx build --platform linux/amd64 -f image/engine.Dockerfile \
        --build-arg VLLM_IMAGE=vllm/vllm-openai-cpu:v0.35.0-x86_64@sha256:5af55dea0e78377c16e1c54d328e6a39134d62ea6c88374fd6bebe2918977a35 \
        -t REGISTRY/trishool-engine:<ver>-cpu --push .

Training: it starts from the engine image, so pass the engine you just pushed, by digest (the default
`trishool-engine:dev` is a local tag).

    docker buildx build --platform linux/amd64 -f image/training.Dockerfile \
        --build-arg ENGINE_IMAGE=REGISTRY/trishool-engine@sha256:<engine digest> \
        -t REGISTRY/trishool-training:<ver> --push .

Reproducibility: the agent build is set up for it (pinned base and uv, no apt upgrade, fixed file
times), but a bit-for-bit match between two independent builds is not yet verified. The engine and
training builds do not fix file times yet, so rebuilding them gives a different digest.

Then use `REGISTRY/trishool-agent@sha256:<pushed digest>` in the values. The agent image has no
`nvidia-smi`; the GPU reservation with capabilities `gpu, utility` makes the NVIDIA container toolkit
inject it. The agent has `/bin/sh` (python:3.12-slim) for the ops shell.
The data volume is a named docker volume (on dstack's encrypted disk). The agent image owns `/data`
as uid 10001, and the measured pre-launch script chowns the volume the same way after it creates
`models/` (that early directory would otherwise leave the volume root-owned). The engine runs as
root, so both can write.

## Upgrading vLLM

The engine log leaves the box through a privacy guard whose rules are audited per vLLM version
(`src/trishool_miner/agent/engine/engine_log_rules.py`). An image whose vLLM has no audited ruleset
does not build (`check_vllm_flags.py --log-rules`), and an engine that still starts on one
withholds every engine line and says so. So a vLLM upgrade is a short review, in this order:

1. **Diff the logging.** List every log call, print and raise that is new or changed since the last
   audited version. Flagged calls (request-like values in the text) come first:

       python3 image/vllm_log_audit_diff.py 0.35.0 0.36.0 -o audit-0.36.0.md

   Each side can be a version (the wheel is fetched with pip, no dependencies), a wheel, or a
   source folder.
2. **Review.** Tick every line of the checklist:
   - Section 1, flagged: add a drop pattern, or note why the value can never hold request text.
   - Section 2, fixed-text raises: add the ones staff need to read to `safe_messages`, as a full
     match of the fixed text, quoted from the source.
   - Section 3, everything else: read and confirm.

   Also check the request-logging flags still exist and still default off (`engine_cmd.py`).
3. **Add the ruleset.** Add `_V<version>_DROP` and `_V<version>_SAFE_MESSAGES` and an entry in
   `RULESETS`. Start from the previous version's lists and apply the review. Never edit an audited
   version's ruleset: a fix to it is a new review.
4. **Flags check.** Move `--vllm-version` and the `VLLM_IMAGE` digest in `engine.Dockerfile` and
   build. The build fails on a missing logging flag or a missing ruleset.
5. **Canary tests.** `make check`. The engine-log tests feed request-bearing lines and a unique
   prompt every way the audit found; none may come out. Add a canary line for each new flagged
   call you dropped.
6. **Move the pin.** Commit the ruleset, the Dockerfile pin and the audit checklist together, then
   publish the new engine image as a new release (a new compose hash).

**Pools can run different vLLM versions.** Each engine image carries every audited ruleset and
picks the one for its own vLLM at start, from the installed package's metadata. One pool can stay
on the old image while another runs the new one, and the platform admits each release by its own
compose hash. A built image keeps the rulesets it was built with, so removing an old version's
ruleset here only stops new builds of that vLLM; do it once no pool needs a rebuild of it.

## Render + hash

    cp image/values.dev.json my.json   # fill CONTROL_PUBKEY, SSH_CA_PUBKEYS, LINE_URL, ...
    make compose-hash VALUES=my.json OUT=image/out ALLOW_TAGS=--allow-tags   # dev; releases: no flag
    # -> out/docker-compose.yml, app-compose.json, compose-hash.txt, release.json

**Register it in one approval.** No extra file is needed when the values give each image as
`name:tag@sha256:…` (the line `docker buildx build --push` prints) and the checkout has no
uncommitted changes: the tag comes from the ref (it never reaches the compose, so the hash is the
same), the commit is the checkout's, and the build arguments follow from the release (the CPU
engine's base, the training image's engine). The host is `own` (`phala-provision` sets `phala`).
To override, or to retire older builds, give `render` a `--sources` file naming where each pinned
image was built from (full 40-hex commit and tag; `dockerfile`, `build_args` and `repo_url` are
optional), plus the host (`own` or `phala`, default `own`) and any builds this release replaces:

    {"host": "own",
     "images": {"trishool-agent":    {"repo_commit": "<40 hex>", "tag": "<tag>"},
                "trishool-engine":   {"repo_commit": "<40 hex>", "tag": "<tag>"},
                "trishool-training": {"repo_commit": "<40 hex>", "tag": "<tag>"}},
     "retire": [{"name": "<old release>", "agent_digest": "sha256:…", "engine_digest": "sha256:…"}]}

release.json then carries a `register` object (compose hash, exact app-compose text, every
pinned image with its source, the agent + engine pair), and `render` prints the one command that
files it. Without either (or with tag-only refs) `register` is null and `register_missing` says
why. Nothing in it is measured: the compose hash is the same either way.

Gate: `make check`.

## Dev box on a confidential cloud VM
Uses dstack-cloud v0.6.6. The dev platform is `tests/support/devplatform` (a fake platform for dev
and tests only; never part of an image). Generic commands, run with `PYTHONPATH=tests/support`:
`python -m devplatform keygen | ca-keygen | serve | declare | ssh | issue-cert`.

### (a) Cheap CPU-only TDX smoke test (small confidential VM with TDX)
Give the VM at least 16 GB RAM: on 8 GB the CPU engine runs out of memory while loading.
1. On a reachable host run the dev platform (`keygen`, `ca-keygen`, `serve`); note the control public
   key, the SSH CA public key and the public URL (`ws://<host>:<port>/v1/box/connect`; use TLS if possible).
2. Build + push both images; take digests (or push to a registry and use tags with `--allow-tags`).
3. Copy `values.dev-cpu.json` (GPU=false, ALLOW_INSECURE_LINE only for ws://),
   fill keys/URL, `make compose-hash VALUES=... ALLOW_TAGS=--allow-tags`.
4. Deploy with dstack-cloud (the `dstack/scripts/bin/dstack-cloud` script at dstack tag `v0.6.6`):
   - Run it from Linux with the cloud CLI (authenticated), `mtools` and `gdisk` installed.
   - Global config `~/.config/dstack-cloud/config.json` (or `$DSTACK_CLOUD_CONFIG`): cloud project,
     zone and bucket (create the bucket first; the CLI does not create it), `image_search_paths`,
     `services.kms_urls`.
   - Guest OS: `dstack-cloud pull <URL of the dstack-0.6.6-uki.tar.gz release asset>`.
     `dstack-cloud pull dstack-0.6.6` builds a `guest-os-v0.6.6` URL that 404s; the 0.6 image is
     unified (GPU support included).
   - Project: `dstack-cloud new <name> --os-image dstack-0.6.6 --project <project> --zone <zone>
     --machine-type <TDX machine type> --key-provider <kms|tpm> --no-gw`. This writes `app.json`;
     the machine type and provisioning model (spot for the GPU box) live there.
   - Set `app.json` `app_compose_file` to our generated `app-compose.json` so dstack ships it verbatim
     and the compose hash equals `compose-hash.txt`.
   - Encrypted `.env` (for `TRISHOOL_MINER_KEY`) only works with `key_provider: kms` (the CLI fetches
     the env key from `kms_urls[0]`). With `tpm`, there is no encrypted env, so the dev smoke test uses
     a throwaway Miner Key in the compose instead.
   - `dstack-cloud deploy`, then `dstack-cloud status` / `dstack-cloud logs -f`. No `fw allow` is
     needed: the box only dials out.
5. Watch the agent connect to the dev platform, `declare` the compose hash/MRs there, check that the
   box is admitted (hardware checks degrade on CPU-only), then `issue-cert` + `ssh` through the line.
6. Drain / restart_engine from the platform; confirm no prompt text in `docker logs` / console.

### (b) Full single-GPU run
Same, with `values.dev.json` (GPU=true), NVIDIA-variant dstack guest, TLS line URL,
digest-pinned images (drop `--allow-tags` to dry-run the release lint), then `load_model` from the
platform. Verify GPU attestation passes in the guest before the app starts.

## Open verification checklist (not verifiable offline)
- [x] dstack guest endpoint names (verified, dstack v0.6.6): `/v1/Attest` returns a MessagePack
  VersionedAttestation (`{"attestation": hex}`; platform `tdx`/`gcp-tdx`), `/v1/AttestGpu` returns
  `{"bundles": [...]}` (501 without GPU attestation). The unversioned `/Attest` is the frozen v0 API
  (no `quote`). `trishool_miner.agent` calls `/v1/*` and falls back to `/GetQuote` / `/AttestGpu` on 404 (<0.6).
- [ ] Reboot from a non-privileged container: dstack guest has a poweroff path in guest-agent, but no
  documented reboot RPC for apps; `TRISHOOL_REBOOT_COMMAND` is empty in the compose until verified.
- [x] dstack socket permissions for the non-root agent user (uid 10001): verified on a real GCP TDX box
  (guest-agent access log `dstack.sock pid=..,uid=10001 "POST /Attest" 200`).
- [ ] Encrypted env with `KEY_PROVIDER=local` (docs say undecryptable env stops boot without a KMS).
- [ ] `docker compose` GPU reservation `count: all` + `utility` works under dstack's runtime; nvidia-smi
  injected into the agent.
- [x] vLLM request logging: the engine passes `--no-enable-log-requests --disable-uvicorn-access-log`
  (the image build checks both exist in the pinned vLLM). Serving stats stay on (vLLM 0.35's
  `--disable-log-stats` also removes the metrics the router needs); reviewed 11 Dec in 0.35's
  source: counts and server-config labels only. Still needed per image: the marker-prompt test over
  every log, the stats output and /data.
- [ ] TDX quote `report_data` offset (bytes 568..632 of the v4 quote body) used by the verifier.
- [ ] Compose hash: confirm `compose-hash` from a real quote's event log == `compose-hash.txt`.
- [ ] `read_only` agent rootfs + `cap_drop: ALL` don't break the SSH server / ops shell.
- [ ] Image reproducibility (rebuild twice, compare digests).
