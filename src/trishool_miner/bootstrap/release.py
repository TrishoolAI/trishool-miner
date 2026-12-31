"""Box release builder: compose file  -> dstack app-compose.json -> compose hash.

The canonical source of truth for the release compose file is the Python dict built by
`compose_dict()`. It is serialised by a tiny deterministic YAML emitter (JSON scalars are valid
YAML), linted against the sealed-box rules, wrapped into dstack's `app-compose.json` and hashed.

Compose hash (verified against github.com/Dstack-TEE/dstack, v0.6 line):
  dstack-util `sha256_file(app-compose.json)` -> measured as the `compose-hash` runtime event
  (RTMR3). So hash = SHA-256 of the exact bytes of the deployed app-compose.json. The dstack SDKs
  (docs/normalized-app-compose.md) produce those bytes as: keys sorted recursively, compact
  separators, UTF-8 without ASCII escaping. We write exactly such bytes (no trailing newline) and
  hash them; the deployed file must be byte-identical (use the written app-compose.json as-is).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from trishool_miner.agent.config import MAX_IN_FLIGHT_LIMIT
from trishool_miner.bootstrap import hardening, release_register
from trishool_miner.launcher.orders import order_keys
from trishool_miner.launcher.orders_v2 import read_pins
from trishool_miner.protocol.errors import ProtocolError

AGENT = "trishool-agent"
ENGINE = "engine"
DATA_VOLUME = "trishool-data"
DSTACK_SOCKET = "/var/run/dstack.sock"
MINER_KEY_ENV = "TRISHOOL_MINER_KEY"
MINER_KEY_REF = "${" + MINER_KEY_ENV + "}"
MANIFEST_VERSION = "3"

PLACEHOLDER_RE = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")
DIGEST_REF_RE = re.compile(r"^[a-z0-9][a-z0-9._\-/:]*@sha256:[0-9a-f]{64}$")
TAG_REF_RE = re.compile(r"^[a-z0-9][a-z0-9._\-/:]*$")

# Placeholders substituted into the compose file (all measured).
REQUIRED_VALUES = (
    "AGENT_IMAGE",
    "ENGINE_IMAGE",
    "LINE_URL",
    "CONTROL_PUBKEY",
    "SSH_CA_PUBKEYS",
)
# The release id is generated, never typed: `box-YYYY.MM.DD` (the UTC day it is rendered), and
# `.N` for the day's second release on (`--number N`; the platform refuses an id it already
# has). A typed id (who built it, where, on what hardware) would sit in the measured compose,
# public in every proof, for good. The release's identity is its compose hash; the id is a
# readable label. Lower layers still take BOX_RELEASE_ID so the generated id can be filled in.
RELEASE_ID_VALUE = "BOX_RELEASE_ID"
RELEASE_ID_RE = re.compile(r"^box-(\d{4})\.(\d{2})\.(\d{2})(?:\.([2-9]|[1-9][0-9]+))?$")
# The dstack app name sits in the measured app-compose: one fixed name for every release.
APP_NAME = "trishool-box"
# Hardware is never in a compose: the agent detects its GPUs,
# NVSwitches and GPU proof itself and the platform decides the box type from that evidence, so
# one compose serves every machine. A values file still naming one of these is refused.
HARDWARE_VALUES = ("HARDWARE_PROFILE", "EXPECT_GPUS", "GPU_PROOF", "GPU_COUNT", "NVSWITCH_COUNT")
HARDWARE_ENV = (
    "TRISHOOL_DECLARED_PROFILE",
    "TRISHOOL_EXPECT_GPUS",
    "TRISHOOL_GPU_PROOF",
    "TRISHOOL_GPU_COUNT",
    "TRISHOOL_NVSWITCH_COUNT",
)
DEFAULT_VALUES: dict[str, str] = {
    "BOX_RELEASE_ID": "",
    "LINE_BACKUP_URL": "",
    "ALLOW_INSECURE_LINE": "false",
    "TEE_MODE": "dstack",
}
# Structural / app-compose options (not placeholders).
DEFAULT_OPTIONS: dict[str, Any] = {
    "GPU": True,  # False -> no GPU reservations (dev CPU-only VM); never for prod
    "NAME": APP_NAME,  # fixed in a sealed release; an operator-attested box may name its project
    "KEY_PROVIDER": "kms",  # 'kms' | 'local' | 'tpm' (Google TDX has no 'local')
    "DSTACK_OS_IMAGE": "",  # recorded in the release record only (measured via RTMR0-2)
    # Dev only (needs allow_tags): literal Miner Key in the compose, for key providers without
    # encrypted env (tpm). The key becomes part of the measured compose; never for a release.
    "DEV_MINER_KEY": "",
    # Dev only (needs allow_tags): [{"image", "url", "sha256"}] archives (`docker save`) that a
    # measured preload-only pre_launch_script downloads, checks and `docker load`s, so no registry
    # is needed. Without it a release has no pre_launch_script at all.
    "PRELOAD_IMAGES": [],
    # Dev only (needs allow_tags): seconds in the agent environment. RESTART_AFTER_S shortens the
    # offline process restart (agent default 300). REBOOT_AFTER_S is still passed through so an
    # older compose loads; the agent does not reboot an outage because of it. "" = omit.
    "RESTART_AFTER_S": "",
    "REBOOT_AFTER_S": "",
    # Dev only (needs allow_tags): seconds. The first warm-up try of each engine start is cut
    # after this long; later tries wait to the start deadline. A test aid to see a cut try in the
    # box's steps and log, then the next try succeed (Phala CPU retest, 13 Dec). "" = no cut.
    "WARM_UP_FIRST_TRY_S": "",
    # Dev only (needs allow_tags): seconds the agent waits on an engine whose token counters do not
    # move before it counts the engine as stuck. A large model's first steps move none for
    # minutes. "" = the agent's default (CPU boxes set their own, below).
    "ENGINE_NO_PROGRESS_S": "",
    # How the agent heals a local fault (TRISHOOL_FAULT_HEAL). build_release sets "container" for
    # an own-host release (no host helper: the engine and agent containers restart); "" leaves the
    # agent's reboot chain (Phala, and any render for another host). Only "" or "container".
    "FAULT_HEAL": "",
    # Dev only (needs allow_tags): seconds after the box first comes up on a boot until the agent's
    # watchdog fires one synthetic local fault and heals it (engine + agent container restart), to
    # prove self-heal live on a box with no shell. "" = never.
    "FAULT_DRILL_AFTER_S": "",
    # Dev only (needs allow_tags): seconds after the agent starts until, for 15 minutes, its
    # proofs treat the launcher as silent and fall back to binding 1 (shown live). "" = never.
    "BINDING_FALLBACK_DRILL_AFTER_S": "",
    # Dev only (needs allow_tags): the chats the agent declares and takes at once (agent default
    # 128, at most 256). A 4-GPU dev box still scaled at 64; declaring more leaves the engine's own
    # limit as the knob. Replaces a CPU box's 4. "" = the agent's default.
    "MAX_IN_FLIGHT": "",
    # GPU only, prod too: the engine container's /dev/shm in GB ("" = 16). vLLM's RAM overflow
    # (engine_cmd kv_offload_gib) keeps its buffer there, so it must exceed the release's size
    # (e.g. overflow + 16). It stays the engine's own (no shared IPC); a limit, not a reservation.
    "ENGINE_SHM_GB": "",
    # A leased test box: when its lease deletes it, unix milliseconds. The agent reports it, so no
    # training job is started that would outlive the box. "" = not leased.
    "DELETES_AT_MS": "",
    # The data-init step (DATA_INIT_SERVICE) prepares /data/models in every sealed release: no
    # release carries a start-up script of ours (14 Dec ruling, 23 Dec). Always on; kept as an
    # option so older values files still render, and False is refused.
    "DATA_INIT": True,
    # True only on a release with no engineer shell. False leaves the compose unchanged.
    "CONFIDENTIAL": False,
}
DEV_TIMER_ENV = {
    "RESTART_AFTER_S": "TRISHOOL_RESTART_AFTER_S",
    "REBOOT_AFTER_S": "TRISHOOL_REBOOT_AFTER_S",
    "WARM_UP_FIRST_TRY_S": "TRISHOOL_WARM_UP_FIRST_TRY_S",
    "ENGINE_NO_PROGRESS_S": "TRISHOOL_ENGINE_NO_PROGRESS_S",
    "FAULT_DRILL_AFTER_S": "TRISHOOL_FAULT_DRILL_AFTER_S",
    "BINDING_FALLBACK_DRILL_AFTER_S": "TRISHOOL_BINDING_FALLBACK_DRILL_AFTER_S",
}
MAX_IN_FLIGHT_ENV = "TRISHOOL_MAX_IN_FLIGHT"
ENGINE_SHM_GB = (16, 4096)
FAULT_HEAL_ENV = "TRISHOOL_FAULT_HEAL"
FAULT_HEALS = ("", "container")
DELETES_AT_ENV = "TRISHOOL_DELETES_AT_MS"
OWN_HOST = "own"
PHALA_HOST = "phala"
KEY_PROVIDERS = ("kms", "local", "tpm")
STOP_GRACE_PERIOD = "30s"

ALLOWED_SERVICE_KEYS = frozenset(
    {
        "image",
        "restart",
        "read_only",
        "tmpfs",
        "environment",
        "volumes",
        "networks",
        "deploy",
        "shm_size",
        "security_opt",
        "cap_drop",
        "logging",
        "user",
        "stop_grace_period",
        "depends_on",
        "ulimits",
    }
)
# Both processes hold prompts in memory: neither may write a core file (soft and hard limit 0).
NO_CORE_DUMPS: dict[str, int] = {"core": 0}
FORBIDDEN_SERVICE_KEYS = (
    "ports",
    "expose",
    "privileged",
    "cap_add",
    "devices",
    "device_cgroup_rules",
    "network_mode",
    "pid",
    "ipc",
    "uts",
    "userns_mode",
    "extra_hosts",
    "entrypoint",
    "command",
    "env_file",
    "sysctls",
    "build",
)


# The one named exception to FORBIDDEN_SERVICE_KEYS: the engine container (root, no shell) may read
# the guest VM's own kernel log, for GPU XIDs only. dstack's guest kernel sets dmesg_restrict, so
# reading /dev/kmsg needs CAP_SYSLOG, and the agent (non-root, no-new-privileges) cannot hold it.
# Exactly these values on the engine only; anything else stays refused.
ENGINE_KMSG_GRANT: dict[str, list[str]] = {
    "cap_add": ["SYSLOG"],
    "devices": ["/dev/kmsg:/dev/kmsg:r"],
}

# vLLM reads the weights through this read-only view of the data volume's `models` directory; the
# agent downloads to /data/models/<release>, which is the same files.
WEIGHTS_MOUNT: dict[str, Any] = {
    "type": "volume",
    "source": DATA_VOLUME,
    "target": "/weights",
    "read_only": True,
    "volume": {"subpath": "models"},
}


class ReleaseError(ValueError):
    pass


# ---- compose (canonical dict) ------------------------------------------------------------------


def ph(name: str) -> str:
    return "{{" + name + "}}"


# NVIDIA driver capabilities a service may ask for: compute is libcuda, utility is NVML and
# nvidia-smi. Nothing that reaches the host (graphics, display, video) is allowed.
GPU_CAPABILITIES = frozenset({"gpu", "compute", "utility"})


def _gpu_reservation(capabilities: list[str]) -> dict[str, Any]:
    return {
        "resources": {
            "reservations": {
                "devices": [{"driver": "nvidia", "count": "all", "capabilities": capabilities}]
            }
        }
    }


def compose_dict(gpu: bool = True) -> dict[str, Any]:
    """The release compose file, with `{{PLACEHOLDER}}`s for the release-specific values."""
    agent_env: dict[str, str] = {
        "TRISHOOL_LINE_URL": ph("LINE_URL"),
        "TRISHOOL_LINE_BACKUP_URL": ph("LINE_BACKUP_URL"),
        "TRISHOOL_CONTROL_PUBKEY": ph("CONTROL_PUBKEY"),
        "TRISHOOL_SSH_CA_PUBKEYS": ph("SSH_CA_PUBKEYS"),
        "TRISHOOL_BOX_RELEASE_ID": ph("BOX_RELEASE_ID"),
        "TRISHOOL_ALLOW_INSECURE_LINE": ph("ALLOW_INSECURE_LINE"),
        "TRISHOOL_TEE_MODE": ph("TEE_MODE"),
        "TRISHOOL_DATA_DIR": "/data",
        "TRISHOOL_DSTACK_SOCKET": DSTACK_SOCKET,
        "TRISHOOL_ENGINE_URL": "http://engine:8000",
        # Secret, per miner: injected by dstack's encrypted env (allowed_envs), NOT measured.
        MINER_KEY_ENV: MINER_KEY_REF,
    }
    agent: dict[str, Any] = {
        "image": ph("AGENT_IMAGE"),
        "restart": "always",
        "read_only": True,
        "tmpfs": ["/tmp"],  # noqa: S108
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
        "ulimits": dict(NO_CORE_DUMPS),
        "environment": agent_env,
        "volumes": [f"{DATA_VOLUME}:/data", f"{DSTACK_SOCKET}:{DSTACK_SOCKET}"],
        "networks": ["egress", "box"],
        "logging": {"driver": "json-file", "options": {"max-size": "10m", "max-file": "2"}},
        # The agent drains answers for up to 25 s on SIGTERM (Docker's default is 10 s), and
        # stops before the engine so the engine still serves the answers it is finishing.
        "stop_grace_period": STOP_GRACE_PERIOD,
        "depends_on": [ENGINE],
    }
    engine: dict[str, Any] = {
        "image": ph("ENGINE_IMAGE"),
        "restart": "always",
        "tmpfs": ["/tmp"],  # noqa: S108
        "security_opt": ["no-new-privileges:true"],
        "ulimits": dict(NO_CORE_DUMPS),
        "environment": {
            "TRISHOOL_DATA_DIR": "/data",
            "TRISHOOL_ENGINE_HEALTH_URL": "http://127.0.0.1:8000/health",
        },
        "volumes": [f"{DATA_VOLUME}:/data", copy.deepcopy(WEIGHTS_MOUNT)],
        "networks": ["box"],
        "shm_size": "16gb",
        "logging": {"driver": "json-file", "options": {"max-size": "10m", "max-file": "2"}},
    }
    if gpu:
        agent["deploy"] = _gpu_reservation(["gpu", "utility"])
        # compute: libcuda; utility: NVML. vLLM cannot find the GPU without both.
        engine["deploy"] = _gpu_reservation(["gpu", "compute", "utility"])
        engine.update(copy.deepcopy(ENGINE_KMSG_GRANT))  # GPU XIDs from the kernel log
    else:
        # vLLM on CPU compiles its kernels into /tmp and loads them; Docker mounts a tmpfs
        # noexec, so the engine exited 1 right after the weights loaded. GPU keeps noexec.
        engine["tmpfs"] = ["/tmp:exec"]  # noqa: S108
        # vLLM on CPU otherwise reserves 92% of the RAM and an 8 GB box fails its memory check.
        # GiB; a sealed 8 GB box had 1.87 GiB left after the weights, and the small dev test
        # models CPU boxes run need far less.
        engine["environment"]["VLLM_CPU_KVCACHE_SPACE"] = "1"
        # vLLM's compile step stalled the CPU engine inside a sealed VM until its worker died
        # (12 Dec); eager served in under two minutes. The supervisor adds --enforce-eager.
        engine["environment"]["TRISHOOL_ENGINE_EAGER"] = "1"
        # The first request on a CPU box carries ~150-170 s of one-time warm-up; with TOPLOC on
        # one step passed vLLM's 300 s limit and the engine was killed and restarted for ever
        # (Phala Sierra Forest, 13 Dec). With the limit raised the first answer took 585 s on
        # 8 vCPUs, warm requests about 1 s; 1800 leaves room for a 4-vCPU box.
        engine["environment"]["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] = "1800"
        # The agent's stuck check (slow vs stuck S1) restarted that same engine every few minutes:
        # a fresh engine's first steps move no token counter for minutes, and 30 s with a request
        # in flight counted as stuck (13 Dec, #154). Same 1800 s as the step limit.
        agent["environment"]["TRISHOOL_ENGINE_NO_PROGRESS_S"] = "1800"
        # The engine warm-up burst is max_in_flight wide (plus one long prompt). On a 4-vCPU box
        # with the engine on 2 cores the default 64 held the engine ~7 min (~6.5 s a request)
        # after Live: Serving but not routable (13 Dec). 4 keeps the burst near 30 s, and the
        # same limit is the concurrency the box declares, which 2 cores cannot serve beyond.
        agent["environment"]["TRISHOOL_MAX_IN_FLIGHT"] = "4"
    return {
        "services": {AGENT: agent, ENGINE: engine},
        "networks": {"egress": {"driver": "bridge"}, "box": {"driver": "bridge", "internal": True}},
        "volumes": {DATA_VOLUME: {}},
    }


# ---- tiny deterministic YAML emitter -----------------------------------------------------------


def _scalar(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, int | float):
        return json.dumps(v)
    return json.dumps(str(v), ensure_ascii=False)


def to_yaml(obj: Any, indent: int = 0) -> str:
    pad = "  " * indent
    lines: list[str] = []
    if isinstance(obj, Mapping):
        if not obj:
            return pad + "{}\n"
        for key, val in obj.items():
            k = json.dumps(str(key), ensure_ascii=False)
            if (isinstance(val, Mapping) and val) or (isinstance(val, list) and val):
                lines.append(f"{pad}{k}:\n{to_yaml(val, indent + 1)}".rstrip("\n"))
            elif isinstance(val, Mapping):
                lines.append(f"{pad}{k}: {{}}")
            elif isinstance(val, list):
                lines.append(f"{pad}{k}: []")
            else:
                lines.append(f"{pad}{k}: {_scalar(val)}")
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, Mapping | list) and item:
                inner = to_yaml(item, indent + 1).split("\n")
                first = inner[0].lstrip()
                lines.append(f"{pad}- {first}")
                lines.extend(x for x in inner[1:] if x)
            elif isinstance(item, Mapping):
                lines.append(f"{pad}- {{}}")
            elif isinstance(item, list):
                lines.append(f"{pad}- []")
            else:
                lines.append(f"{pad}- {_scalar(item)}")
    else:
        return pad + _scalar(obj) + "\n"
    return "\n".join(lines) + "\n"


# ---- values / substitution ---------------------------------------------------------------------


def _option_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def normalize_values(values: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    """Split user values into placeholder strings and structural options; validate presence."""
    hardware = [key for key in HARDWARE_VALUES if key in values]
    if hardware:
        raise ReleaseError(
            f"{', '.join(hardware)}: hardware is not in a compose; the agent detects it"
        )
    merged: dict[str, Any] = {**DEFAULT_VALUES, **DEFAULT_OPTIONS, **values}
    ssh = merged.get("SSH_CA_PUBKEYS")
    if isinstance(ssh, list):
        merged["SSH_CA_PUBKEYS"] = "\n".join(str(x).strip() for x in ssh if str(x).strip())
    if isinstance(merged.get("SSH_CA_PUBKEYS"), str):
        merged["SSH_CA_PUBKEYS"] = _without_key_comments(merged["SSH_CA_PUBKEYS"])
    if isinstance(merged.get("ALLOW_INSECURE_LINE"), bool):
        merged["ALLOW_INSECURE_LINE"] = "true" if merged["ALLOW_INSECURE_LINE"] else "false"
    merged["CONFIDENTIAL"] = _option_bool(merged.get("CONFIDENTIAL", False))
    merged["DATA_INIT"] = _option_bool(merged.get("DATA_INIT", False))
    if merged["CONFIDENTIAL"] and not str(merged.get("SSH_CA_PUBKEYS") or "").strip():
        merged["SSH_CA_PUBKEYS"] = ""
    required = [
        key for key in REQUIRED_VALUES if not (merged["CONFIDENTIAL"] and key == "SSH_CA_PUBKEYS")
    ]
    missing = [k for k in required if not str(merged.get(k, "")).strip()]
    if missing:
        raise ReleaseError(f"missing required values: {', '.join(missing)}")
    options = {k: merged[k] for k in DEFAULT_OPTIONS}
    placeholders = {k: str(merged[k]) for k in (*REQUIRED_VALUES, *DEFAULT_VALUES)}
    if options["KEY_PROVIDER"] not in KEY_PROVIDERS:
        raise ReleaseError(f"KEY_PROVIDER must be one of {', '.join(KEY_PROVIDERS)}")
    options["DEV_MINER_KEY"] = str(options["DEV_MINER_KEY"] or "").strip()
    options["PRELOAD_IMAGES"] = _preload_images(options["PRELOAD_IMAGES"])
    for key in DEV_TIMER_ENV:
        options[key] = str(options[key] or "").strip()
        if options[key] and not re.fullmatch(r"[0-9]+(\.[0-9]+)?", options[key]):
            raise ReleaseError(f"{key} must be a number of seconds")
    options["FAULT_HEAL"] = str(options["FAULT_HEAL"] or "").strip()
    if options["FAULT_HEAL"] not in FAULT_HEALS:
        raise ReleaseError("FAULT_HEAL must be empty or container")
    options["DELETES_AT_MS"] = str(options["DELETES_AT_MS"] or "").strip()
    if options["DELETES_AT_MS"] and not re.fullmatch(r"[0-9]{13}", options["DELETES_AT_MS"]):
        raise ReleaseError("DELETES_AT_MS must be unix milliseconds (13 digits)")
    options["MAX_IN_FLIGHT"] = str(options["MAX_IN_FLIGHT"] or "").strip()
    given = options["MAX_IN_FLIGHT"]
    if given and not (given.isdigit() and 1 <= int(given) <= MAX_IN_FLIGHT_LIMIT):
        raise ReleaseError(f"MAX_IN_FLIGHT must be a whole number from 1 to {MAX_IN_FLIGHT_LIMIT}")
    options["ENGINE_SHM_GB"] = str(options["ENGINE_SHM_GB"] or "").strip()
    shm = options["ENGINE_SHM_GB"]
    if shm and not (shm.isdigit() and ENGINE_SHM_GB[0] <= int(shm) <= ENGINE_SHM_GB[1]):
        raise ReleaseError(
            f"ENGINE_SHM_GB must be a whole number from {ENGINE_SHM_GB[0]} to {ENGINE_SHM_GB[1]}"
        )
    if shm and not options["GPU"]:
        raise ReleaseError("ENGINE_SHM_GB is for GPU boxes only")
    return placeholders, options


def _without_key_comments(keys: str) -> str:
    """Each SSH public key as `type base64` only: a key's comment is free text (often a person or
    a machine) and the keys are measured into the compose."""
    lines = keys.replace(";", "\n").splitlines()
    return "\n".join(" ".join(line.split()[:2]) for line in lines if line.strip())


PRELOAD_URL_RE = re.compile(r"^https?://[A-Za-z0-9.\-:/_%]+$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _preload_images(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        raise ReleaseError("PRELOAD_IMAGES must be a list")
    out: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, Mapping) or set(item) != {"image", "url", "sha256"}:
            raise ReleaseError("PRELOAD_IMAGES entries need exactly image, url, sha256")
        image, url, digest = (str(item[k]) for k in ("image", "url", "sha256"))
        if not TAG_REF_RE.match(image) or not PRELOAD_URL_RE.match(url):
            raise ReleaseError(f"PRELOAD_IMAGES: bad image or url in {dict(item)}")
        if not SHA256_RE.match(digest):
            raise ReleaseError(f"PRELOAD_IMAGES: sha256 must be 64 lowercase hex: {image}")
        out.append({"image": image, "url": url, "sha256": digest})
    return out


def pre_launch_script(images: list[dict[str, str]]) -> str:
    """Dev only (PRELOAD_IMAGES): dstack 0.6 sources this under `set -euo pipefail` after dockerd,
    before compose up. It only loads the listed image archives; a release has no script at all.
    The volume is prepared by the data-init step, and nothing here reboots the host."""
    lines = [
        "preload() {",
        '  if docker image inspect "$1" >/dev/null 2>&1; then return 0; fi',
        '  f="/tmp/preload-$3.tar"',
        '  curl -fsSL --retry 5 --retry-delay 2 "$2" -o "$f"',
        '  echo "$3  $f" | sha256sum -c -',
        '  docker load -i "$f"',
        '  rm -f "$f"',
        '  docker image inspect "$1" >/dev/null',
        "}",
    ]
    lines += [f"preload '{i['image']}' '{i['url']}' '{i['sha256']}'" for i in images]
    return "\n".join(lines) + "\n"


def check_image_ref(name: str, ref: str, allow_tags: bool) -> None:
    if DIGEST_REF_RE.match(ref):
        return
    if allow_tags and TAG_REF_RE.match(ref) and "@" not in ref:
        return
    raise ReleaseError(
        f"{name}={ref!r} must be a digest reference name@sha256:<64 hex>"
        + ("" if allow_tags else " (tags are refused; use --allow-tags for dev)")
    )


def _substitute(obj: Any, values: Mapping[str, str]) -> Any:
    if isinstance(obj, str):

        def repl(m: re.Match[str]) -> str:
            name = m.group(1)
            if name not in values:
                return m.group(0)
            return values[name].replace("$", "$$")  # compose interpolation escape

        return PLACEHOLDER_RE.sub(repl, obj)
    if isinstance(obj, Mapping):
        return {k: _substitute(v, values) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute(v, values) for v in obj]
    return obj


def _find_placeholders(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return PLACEHOLDER_RE.findall(obj)
    if isinstance(obj, Mapping):
        return [p for v in obj.values() for p in _find_placeholders(v)]
    if isinstance(obj, list):
        return [p for v in obj for p in _find_placeholders(v)]
    return []


def build_compose(values: Mapping[str, Any], allow_tags: bool = False) -> dict[str, Any]:
    """Substitute values into the canonical compose dict. Fails on any unreplaced placeholder."""
    placeholders, options = normalize_values(values)
    check_image_ref("AGENT_IMAGE", placeholders["AGENT_IMAGE"], allow_tags)
    check_image_ref("ENGINE_IMAGE", placeholders["ENGINE_IMAGE"], allow_tags)
    filled = {**placeholders, **_launcher_values(values, allow_tags)}
    compose = _substitute(sealed_compose_dict(gpu=bool(options["GPU"])), filled)
    left = _find_placeholders(compose)
    if left:
        raise ReleaseError(f"unreplaced placeholders: {sorted(set(left))}")
    _pin_v2_keys(compose, values)
    if options["DELETES_AT_MS"]:
        compose["services"][AGENT]["environment"][DELETES_AT_ENV] = options["DELETES_AT_MS"]
    if options["PRELOAD_IMAGES"] and not allow_tags:
        raise ReleaseError("PRELOAD_IMAGES is dev only (needs --allow-tags)")
    if options["DEV_MINER_KEY"]:
        if not allow_tags:
            raise ReleaseError("DEV_MINER_KEY is dev only (needs --allow-tags)")
        env = compose["services"][AGENT]["environment"]
        env[MINER_KEY_ENV] = options["DEV_MINER_KEY"].replace("$", "$$")
    for key, env_name in DEV_TIMER_ENV.items():
        if options[key]:
            if not allow_tags:
                raise ReleaseError(f"{key} is dev only (needs --allow-tags)")
            compose["services"][AGENT]["environment"][env_name] = options[key]
    if options["MAX_IN_FLIGHT"]:
        if not allow_tags:
            raise ReleaseError("MAX_IN_FLIGHT is dev only (needs --allow-tags)")
        compose["services"][AGENT]["environment"][MAX_IN_FLIGHT_ENV] = options["MAX_IN_FLIGHT"]
    if options["FAULT_HEAL"]:
        compose["services"][AGENT]["environment"][FAULT_HEAL_ENV] = options["FAULT_HEAL"]
    if options["ENGINE_SHM_GB"]:
        compose["services"][ENGINE]["shm_size"] = f"{options['ENGINE_SHM_GB']}gb"
    if not options["DATA_INIT"]:
        raise ReleaseError(
            "DATA_INIT is always on: a release carries no pre-launch script, so data-init "
            "prepares the data volume; remove DATA_INIT from the values"
        )
    _add_data_init(compose)
    if options["CONFIDENTIAL"]:
        _make_confidential(compose)
    return compose  # type: ignore[no-any-return]


def _launcher_values(values: Mapping[str, Any], allow_tags: bool) -> dict[str, str]:
    """The training image and the admin order keys the launcher obeys, both checked."""
    training_image = str(values.get("TRAINING_IMAGE") or "").strip()
    if not training_image:
        raise ReleaseError("missing required values: TRAINING_IMAGE")
    check_image_ref("TRAINING_IMAGE", training_image, allow_tags)
    return {"TRAINING_IMAGE": training_image, "LAUNCHER_ORDER_PUBKEY": _order_keys(values)}


def _add_data_init(compose: dict[str, Any]) -> None:
    services = compose["services"]
    services[DATA_INIT] = _data_init_service(services[AGENT]["image"])
    services[ENGINE]["depends_on"] = {DATA_INIT: dict(PREPARE_DONE)}
    services[AGENT]["depends_on"] = copy.deepcopy(DATA_INIT_AGENT_WAIT)


def _data_init_service(agent_image: str) -> dict[str, Any]:
    return {"image": agent_image, **copy.deepcopy(DATA_INIT_SERVICE)}


def _make_confidential(compose: dict[str, Any]) -> None:
    agent_env = compose["services"][AGENT]["environment"]
    agent_env["TRISHOOL_CONFIDENTIAL"] = "true"
    # No keys: the line is written out empty; a key here is refused by lint_compose.
    if not str(agent_env.get("TRISHOOL_SSH_CA_PUBKEYS", "")).strip():
        agent_env["TRISHOOL_SSH_CA_PUBKEYS"] = ""
    compose["services"][ENGINE]["environment"]["TRISHOOL_ENGINE_LOG"] = "memory"


def render(values: Mapping[str, Any], allow_tags: bool = False) -> str:
    """Render the release docker-compose.yml text (linted)."""
    _, options = normalize_values(values)
    compose = build_compose(values, allow_tags)
    lint_compose(compose, allow_tags=allow_tags, dev_miner_key=bool(options["DEV_MINER_KEY"]))
    return to_yaml(compose)


def render_template(gpu: bool = True) -> str:
    """The committed template files are generated from the canonical dict (see test)."""
    return (
        "# GENERATED by src/trishool_miner/bootstrap/release.py (`make compose-template`); "
        "do not edit.\n# {{PLACEHOLDERS}} are filled by `release.py render`.\n"
        + to_yaml(sealed_compose_dict(gpu=gpu))
    )


# Sealed-box lint


def _devices(service: Mapping[str, Any]) -> list[Any]:
    deploy = service.get("deploy") or {}
    res = (deploy.get("resources") or {}).get("reservations") or {}
    return list(res.get("devices") or [])


def lint_compose(
    compose: Mapping[str, Any], allow_tags: bool = False, dev_miner_key: bool = False
) -> None:
    """Enforce the sealed-box rules; raise ReleaseError listing every violation."""
    errors = _shared_violations(
        _core_view(compose), allow_tags, SEALED_TOP_KEYS, ALLOWED_SERVICE_KEYS
    )
    errors += _launcher_box_violations(compose, sealed=True, allow_tags=allow_tags)
    errors += _dstack_violations(compose, allow_tags, dev_miner_key)
    errors += _data_init_violations(compose, allow_tags)
    if errors:
        raise ReleaseError("sealed-box violations:\n  - " + "\n  - ".join(errors))


SEALED_TOP_KEYS = frozenset({"services", "networks", "volumes"})


def _data_init_violations(compose: Mapping[str, Any], allow_tags: bool) -> list[str]:
    """Every sealed release has the data-init step, in exactly one shape; both services wait
    for it. `allow_tags` no longer matters: dev and release composes are the same here."""
    del allow_tags
    services = compose.get("services") or {}
    if DATA_INIT not in services:
        return [f"{DATA_INIT}: missing (it prepares the data volume; no pre-launch script does)"]
    errors: list[str] = []
    agent_image = str((services.get(AGENT) or {}).get("image", ""))
    if services[DATA_INIT] != _data_init_service(agent_image):
        errors.append(f"{DATA_INIT}: must be exactly the one-shot /data/models step")
    if (services.get(ENGINE) or {}).get("depends_on") != {DATA_INIT: PREPARE_DONE}:
        errors.append(f"{ENGINE}: depends_on must wait for {DATA_INIT} to complete")
    if (services.get(AGENT) or {}).get("depends_on") != DATA_INIT_AGENT_WAIT:
        errors.append(f"{AGENT}: depends_on must wait for {DATA_INIT} to complete")
    return errors


def _hardware_env_violations(agent: Mapping[str, Any]) -> list[str]:
    """A hardware value in the agent's environment: the agent detects its hardware itself."""
    env = agent.get("environment") or {}
    found = [name for name in HARDWARE_ENV if name in env]
    return [f"{AGENT}: hardware is detected, not set: {', '.join(found)}"] if found else []


def _shared_violations(
    compose: Mapping[str, Any],
    allow_tags: bool,
    top_keys: frozenset[str],
    service_keys: frozenset[str],
    service_names: tuple[str, ...] = (AGENT, ENGINE),
) -> list[str]:
    """The rules every box compose follows, sealed or operator-attested."""
    errors: list[str] = []
    extra_top = set(compose) - top_keys
    if extra_top:
        errors.append(f"unexpected top-level keys: {sorted(extra_top)}")
    services = compose.get("services") or {}
    if sorted(services) != sorted(service_names):
        errors.append(f"services must be exactly {sorted(service_names)}, got {sorted(services)}")

    errors.extend(_hardware_env_violations(services.get(AGENT) or {}))
    for name, svc in services.items():
        for key in FORBIDDEN_SERVICE_KEYS:
            granted = (
                name == ENGINE
                and key in ENGINE_KMSG_GRANT
                and svc.get(key) == ENGINE_KMSG_GRANT[key]
            ) or (name == PREPARE and key == "entrypoint" and svc[key] == PREPARE_ENTRYPOINT)
            if key in svc and not granted:
                errors.append(f"{name}: forbidden key '{key}'")
        for key in set(svc) - service_keys - set(FORBIDDEN_SERVICE_KEYS):
            errors.append(f"{name}: key '{key}' is not in the allow-list")
        image = str(svc.get("image", ""))
        if not DIGEST_REF_RE.match(image) and not (allow_tags and TAG_REF_RE.match(image)):
            errors.append(f"{name}: image {image!r} is not referenced by digest")
        if "ssh" in image.lower():
            errors.append(f"{name}: 'ssh' in image reference")
        for key in ("command", "entrypoint"):
            if "ssh" in json.dumps(svc.get(key, "")).lower():
                errors.append(f"{name}: 'ssh' in {key}")
        if svc.get("privileged"):
            errors.append(f"{name}: privileged")
        if svc.get("ulimits") != NO_CORE_DUMPS:
            errors.append(f"{name}: core dumps must be off (ulimits {NO_CORE_DUMPS})")
        for dev in _devices(svc):
            caps = set(dev.get("capabilities") or [])
            if dev.get("driver") != "nvidia" or not caps or not caps <= GPU_CAPABILITIES:
                errors.append(
                    f"{name}: device reservation other than nvidia {GPU_CAPABILITIES}: {dev}"
                )
        if "restart" in svc and svc["restart"] != "always":
            errors.append(f"{name}: restart must be 'always'")
        vols = list(svc.get("volumes") or [])
        sockets = _socket_mounts(svc)
        data = [v for v in vols if str(v) == f"{DATA_VOLUME}:/data"]
        weights = [v for v in vols if name == ENGINE and v == WEIGHTS_MOUNT]
        others = [v for v in vols if v not in sockets and v not in data and v not in weights]
        if others:
            errors.append(f"{name}: volumes other than the data volume/dstack socket: {others}")
        if len(data) != 1:
            errors.append(f"{name}: must mount exactly the data volume at /data")
        if name == ENGINE and len(weights) != 1:
            errors.append(
                f"{ENGINE}: must mount the weights read-only at /weights (subpath models)"
            )
        if "docker.sock" in json.dumps(vols):
            errors.append(f"{name}: docker socket mounted")

    nets = compose.get("networks") or {}
    if set(nets) != {"egress", "box"}:
        errors.append(f"networks must be exactly egress and box, got {sorted(nets)}")
    if not (nets.get("box") or {}).get("internal"):
        errors.append("network 'box' must be internal: true")
    if (nets.get("egress") or {}).get("internal"):
        errors.append("network 'egress' must not be internal")
    if services.get(ENGINE, {}).get("networks") != ["box"]:
        errors.append("engine must be on network 'box' only")
    if sorted(services.get(AGENT, {}).get("networks") or []) != ["box", "egress"]:
        errors.append(f"{AGENT} must be on networks egress and box")
    if set(compose.get("volumes") or {}) != {DATA_VOLUME}:
        errors.append(f"top-level volumes must be exactly [{DATA_VOLUME}]")

    agent_env = _agent_env(compose)
    if str(agent_env.get("TRISHOOL_ENGINE_URL")) != "http://engine:8000":
        errors.append("TRISHOOL_ENGINE_URL must be http://engine:8000")
    if (
        str(agent_env.get("TRISHOOL_CONFIDENTIAL", "")).lower() == "true"
        and str(agent_env.get("TRISHOOL_SSH_CA_PUBKEYS", "")).strip()
    ):
        errors.append("a confidential release cannot include an SSH CA key")
    return errors


def _agent_env(compose: Mapping[str, Any]) -> Mapping[str, Any]:
    return ((compose.get("services") or {}).get(AGENT) or {}).get("environment") or {}


def _socket_mounts(service: Mapping[str, Any]) -> list[Any]:
    return [v for v in service.get("volumes") or [] if DSTACK_SOCKET in str(v)]


def _dstack_violations(
    compose: Mapping[str, Any], allow_tags: bool, dev_miner_key: bool
) -> list[str]:
    errors: list[str] = []
    for name, svc in (compose.get("services") or {}).items():
        sockets = _socket_mounts(svc)
        if name == AGENT and sockets != [f"{DSTACK_SOCKET}:{DSTACK_SOCKET}"]:
            errors.append(f"{AGENT}: must mount the dstack socket (only)")
        if name != AGENT and sockets:
            errors.append(f"{name}: dstack socket must be mounted into {AGENT} only")
    agent_env = _agent_env(compose)
    if dev_miner_key and allow_tags:
        if not agent_env.get(MINER_KEY_ENV) or agent_env.get(MINER_KEY_ENV) == MINER_KEY_REF:
            errors.append(f"{MINER_KEY_ENV} must hold the dev Miner Key")
    elif agent_env.get(MINER_KEY_ENV) != MINER_KEY_REF:
        errors.append(f"{MINER_KEY_ENV} must be the literal {MINER_KEY_REF} (encrypted env)")
    if not allow_tags:  # release mode
        if agent_env.get("TRISHOOL_TEE_MODE") != "dstack":
            errors.append("TRISHOOL_TEE_MODE must be 'dstack' in a release")
        errors += _release_violations(compose)
    return errors


def _release_violations(compose: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    agent_env = _agent_env(compose)
    for env_name in DEV_TIMER_ENV.values():
        if env_name in agent_env:
            errors.append(f"{env_name} is dev only")
    if str(agent_env.get("TRISHOOL_ALLOW_INSECURE_LINE")).lower() == "true":
        errors.append("TRISHOOL_ALLOW_INSECURE_LINE must be false in a release")
    agent = (compose.get("services") or {}).get(AGENT, {})
    if not _devices(agent):
        errors.append("a release must reserve GPUs")
    return errors


# ---- operator-attested box: plain Docker Compose ---------------------------------------------
# A box the network operator runs without a TEE (agent TRISHOOL_TEE_MODE=operator). The same two
# services and rules as the sealed compose, except: no dstack socket, the image digests written
# into the agent's environment (they are what its statement names), and the Miner Key passed as
# a Docker secret file instead of an environment value. Nothing here is measured; the box key
# on the data volume is what the platform approves.

OPERATOR_TEE_MODE = "operator"
MINER_KEY_SECRET = "miner_key"  # noqa: S105  (the secret's name, not a key)
MINER_KEY_FILE_ENV = "TRISHOOL_MINER_KEY_FILE"
ENGINE_DIGEST_ENV = "TRISHOOL_ENGINE_IMAGE_DIGEST"
OPERATOR_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
OPERATOR_TOP_KEYS = frozenset({"name", "services", "networks", "volumes", "secrets"})
OPERATOR_SERVICE_KEYS = ALLOWED_SERVICE_KEYS | {"secrets"}
OPERATOR_DEV_ONLY = ("DEV_MINER_KEY", "PRELOAD_IMAGES", *DEV_TIMER_ENV)
# The engine's user: the agent's uid, which owns the data volume. Separate containers, so the engine
# still cannot see the agent's processes or its Miner Key secret.
ENGINE_USER = "10001:10001"
# vLLM and its libraries write small files under the home folder; with a read-only root it is a
# tmpfs. Compiled kernels go to the data volume instead (supervisor.ENGINE_COMPILE_CACHES).
ENGINE_HOME = "/home/engine"
# The supervisor writes engine.json here (supervisor.ENGINE_FILE), outside the data volume.
ENGINE_RUN_DIR = "/run/trishool"
# A one-shot step that runs before the engine is created. The engine's read-only /weights is the
# data volume's `models` subpath, and Docker refuses to create the engine while that folder does
# not exist, so on a clean host nothing started. It runs from the agent image: a fresh volume
# copies the image's /data, owned by the box user, so the volume and the folder get that owner.
PREPARE = "prepare"
PREPARE_ENTRYPOINT = ["mkdir", "-p", "/data/models"]
PREPARE_DONE = {"condition": "service_completed_successfully"}
# The sealed box's version of that step, for a dstack deploy without the pre_launch_script (dev
# only). Docker creates a fresh volume and copies the image's /data into it, but /data/models must
# exist and belong to the box user before the engine's /weights mount; root with only the two
# capabilities chown needs, no network, read-only root, run once.
DATA_INIT = "data-init"
DATA_INIT_SERVICE: dict[str, Any] = {
    "user": "0:0",
    "entrypoint": [
        "/bin/sh",
        "-c",
        "mkdir -p /data/models && chown 10001:10001 /data /data/models",
    ],
    "restart": "no",
    "network_mode": "none",
    "read_only": True,
    "cap_drop": ["ALL"],
    "cap_add": ["CHOWN", "DAC_OVERRIDE"],
    "security_opt": ["no-new-privileges:true"],
    "volumes": [f"{DATA_VOLUME}:/data"],
}
DATA_INIT_AGENT_WAIT = {
    DATA_INIT: dict(PREPARE_DONE),
    ENGINE: {"condition": "service_started"},
}
# v1 box (D24): agent, launcher, engine, training in this one
# compose. The launcher runs the agent image as root with no capabilities: the Docker socket is
# root's. Training idles until a claim opens it; the real training image comes with the training
# build, until then the engine image waits in it.
LAUNCHER = hardening.LAUNCHER
LAUNCHER_PORT = 8080
LAUNCHER_ENTRYPOINT = ["python", "-m", "trishool_miner.launcher"]
LAUNCHER_USER = "0:0"
LAUNCHER_URL_ENV = "TRISHOOL_LAUNCHER_URL"
LAUNCHER_URL = f"http://{LAUNCHER}:{LAUNCHER_PORT}"
LAUNCHER_KEY_ENV = "TRISHOOL_LAUNCHER_ORDER_PUBKEY"
LAUNCHER_ROOT_ENV = "TRISHOOL_LAUNCHER_ROOT_PUBKEY"
LAUNCHER_PLATFORM_ENV = "TRISHOOL_LAUNCHER_PLATFORM_PUBKEY"
LAUNCHER_V2_ENV = {LAUNCHER_ROOT_ENV, LAUNCHER_PLATFORM_ENV}
LAUNCHER_PROJECT_ENV = "TRISHOOL_LAUNCHER_PROJECT"
# Training (training design §5.3, D18): its own image (the engine's plus OpenSSH), run as the
# training user; its entrypoint starts sshd once the agent has written the job's host key and
# certificate. The agent reaches sshd over training_net and writes its files into an in-memory
# volume the training container mounts read-only; sshd's log comes back the other way.
TRAINING = "training"
TRAINING_NET = "training_net"
# Training downloads models, datasets and packages, so it has one network with a way out. Nothing
# else joins it and nothing is published on it: the only way in stays the agent's SSH relay.
TRAINING_EGRESS_NET = "training_egress"
TRAINING_NETWORK_OPEN = "training_network_open"  # the failure code these refusals carry
TRAINING_USER = "20001:20001"
TRAINING_SSHD = "training:2222"
SCRATCH_VOLUME = "training-scratch"
ACCESS_VOLUME = "training-access"
SSHD_LOG_VOLUME = "training-sshd-log"
ACCESS_DIR = "/run/trishool-training"
SSHD_LOG_DIR = "/run/trishool-training-log"
TRAINING_VOLUMES = [
    f"{SCRATCH_VOLUME}:/scratch",
    f"{ACCESS_VOLUME}:{ACCESS_DIR}:ro",
    f"{SSHD_LOG_VOLUME}:{SSHD_LOG_DIR}",
]
AGENT_TRAINING_VOLUMES = [f"{ACCESS_VOLUME}:{ACCESS_DIR}", f"{SSHD_LOG_VOLUME}:{SSHD_LOG_DIR}:ro"]
TRAINING_MEMORY_VOLUMES = {
    ACCESS_VOLUME: {
        "driver": "local",
        "driver_opts": {
            "type": "tmpfs",
            "device": "tmpfs",
            "o": "size=1m,uid=10001,gid=10001,mode=0755",
        },
    },
    SSHD_LOG_VOLUME: {
        "driver": "local",
        "driver_opts": {
            "type": "tmpfs",
            "device": "tmpfs",
            "o": "size=16m,uid=20001,gid=20001,mode=0755",
        },
    },
}
TRAINING_SSHD_ENV = "TRISHOOL_TRAINING_SSHD"
LAUNCHER_NETWORKS = {
    hardening.LAUNCHER_NET: {"driver": "bridge", "internal": True},
    TRAINING_NET: {"driver": "bridge", "internal": True},
    TRAINING_EGRESS_NET: {"driver": "bridge"},
}


def operator_compose_dict(gpu: bool = True) -> dict[str, Any]:
    compose = compose_dict(gpu)
    agent = compose["services"][AGENT]
    env = agent["environment"]
    del env["TRISHOOL_DSTACK_SOCKET"]
    del env[MINER_KEY_ENV]
    env["TRISHOOL_TEE_MODE"] = OPERATOR_TEE_MODE
    env["TRISHOOL_AGENT_IMAGE_DIGEST"] = ph("AGENT_DIGEST")
    env[ENGINE_DIGEST_ENV] = ph("ENGINE_DIGEST")
    env[MINER_KEY_FILE_ENV] = f"/run/secrets/{MINER_KEY_SECRET}"
    agent["volumes"] = [f"{DATA_VOLUME}:/data"]  # the box key lives here (operator-attest/box_key)
    agent["secrets"] = [MINER_KEY_SECRET]
    compose["services"][PREPARE] = {
        "image": ph("AGENT_IMAGE"),
        "user": ENGINE_USER,
        "entrypoint": list(PREPARE_ENTRYPOINT),
        "ulimits": dict(NO_CORE_DUMPS),
        "volumes": [f"{DATA_VOLUME}:/data"],
        "networks": ["box"],
        "logging": copy.deepcopy(agent["logging"]),
    }
    compose["services"][ENGINE]["depends_on"] = {PREPARE: dict(PREPARE_DONE)}
    _add_launcher_and_training(compose, gpu, {LAUNCHER_PROJECT_ENV: ph("NAME")})
    _harden_operator_services(compose)
    compose["secrets"] = {MINER_KEY_SECRET: {"file": ph("MINER_KEY_FILE")}}
    # A fixed project name, so the data volume is always `<name>_trishool-data`.
    return {"name": ph("NAME"), **compose}


def _add_launcher_and_training(
    compose: dict[str, Any], gpu: bool, launcher_env: dict[str, str]
) -> None:
    """The v1 box's launcher and idle training container, and the agent's way to both. The
    launcher's environment is the order key plus `launcher_env`."""
    agent = compose["services"][AGENT]
    env = agent["environment"]
    env[LAUNCHER_URL_ENV] = LAUNCHER_URL
    agent["networks"] = [*agent["networks"], hardening.LAUNCHER_NET]
    compose["services"][LAUNCHER] = {
        "image": ph("AGENT_IMAGE"),
        "user": LAUNCHER_USER,
        "entrypoint": list(LAUNCHER_ENTRYPOINT),
        "restart": "always",
        "ulimits": dict(NO_CORE_DUMPS),
        "environment": {LAUNCHER_KEY_ENV: ph("LAUNCHER_ORDER_PUBKEY"), **launcher_env},
        "volumes": [f"{hardening.DOCKER_SOCKET}:{hardening.DOCKER_SOCKET}"],
        "networks": [hardening.LAUNCHER_NET],
        "logging": copy.deepcopy(agent["logging"]),
    }
    training: dict[str, Any] = {
        "image": ph("TRAINING_IMAGE"),
        "user": TRAINING_USER,
        "init": True,  # reaps what the users leave behind
        "restart": "always",
        "tmpfs": ["/tmp"],  # noqa: S108
        "ulimits": dict(NO_CORE_DUMPS),
        "volumes": list(TRAINING_VOLUMES),
        "networks": [TRAINING_NET, TRAINING_EGRESS_NET],
        "shm_size": "1gb",
        "logging": copy.deepcopy(agent["logging"]),
    }
    if gpu:
        training["deploy"] = _gpu_reservation(["gpu", "compute", "utility"])
    compose["services"][TRAINING] = training
    agent["networks"] = [*agent["networks"], TRAINING_NET]
    agent["volumes"] = [*agent["volumes"], *AGENT_TRAINING_VOLUMES]
    env[TRAINING_SSHD_ENV] = TRAINING_SSHD
    compose["networks"].update(copy.deepcopy(LAUNCHER_NETWORKS))
    compose["volumes"][SCRATCH_VOLUME] = {}
    compose["volumes"].update(copy.deepcopy(TRAINING_MEMORY_VOLUMES))


def _harden_operator_services(compose: dict[str, Any]) -> None:
    """Both services read-only, capability-free, under the strict seccomp profile. The engine runs
    as the box user (as root with no capabilities it could not write the agent-owned data volume),
    so the kernel-log grant goes: XIDs come from NVML (agent/xid.py)."""
    agent = compose["services"][AGENT]
    engine = compose["services"][ENGINE]
    for key in ENGINE_KMSG_GRANT:
        engine.pop(key, None)
    engine["user"] = ENGINE_USER
    engine["environment"]["HOME"] = ENGINE_HOME
    hardening.harden(agent, writable=[])
    hardening.harden(engine, writable=[ENGINE_HOME, ENGINE_RUN_DIR])
    hardening.harden(compose["services"][PREPARE], writable=[])
    hardening.harden(compose["services"][LAUNCHER], writable=[])
    hardening.harden(compose["services"][TRAINING], writable=[])


def sealed_compose_dict(gpu: bool = True) -> dict[str, Any]:
    """The sealed (dstack) release compose: agent and engine plus the v1 box's launcher and idle
    training container (TEE training, 15 Dec). The launcher's only setting is the order key: its
    project name comes from its own container's compose label, which is the project dstack
    started."""
    compose = compose_dict(gpu)
    _add_launcher_and_training(compose, gpu, {})
    for name in (LAUNCHER, TRAINING):
        hardening.harden(compose["services"][name], writable=[], seccomp=False)
    return compose


def _image_digest(ref: str) -> str:
    return ref.split("@", 1)[1] if "@" in ref else ""


# The production admin order keys (public halves only), in order. A release that names none pins
# these; dev values name the dev key. Rotating or adding an admin is a new release with a new list.
PRODUCTION_ORDER_KEYS = (
    "Zc9hP1bdvJX6pdu-IPHiYihmxtjo2sniRtsUiDQJWNY",
    "ty_dRccWXE12IRP-tUcmkToW5ROweYYgRAmMtgRDtvg",
    "EEzU79YYTaRrRAvEMFXb4yeZP16jHHkzAFJfCAF2cYo",
    "AvU8wQQh1oXk2XOtAe-jTDBUuI7tvDVKPHIZepudZzg",
)


def _order_keys(values: Mapping[str, Any]) -> str:
    """The admin order keys the launcher obeys, as the compose pins them: comma-separated, so a
    second admin, or a new key, is one more entry in a release. Left out: the production list.
    Given but empty or bad: refused (a mistake, never silently the production list)."""
    given = values.get("LAUNCHER_ORDER_PUBKEY")
    text = ",".join(PRODUCTION_ORDER_KEYS) if given is None else str(given)
    try:
        keys = order_keys(text)
    except (ValueError, ProtocolError):
        raise ReleaseError(
            "LAUNCHER_ORDER_PUBKEY must list the admin order keys (distinct Ed25519 public keys,"
            " base64url, comma-separated)"
        ) from None
    return ",".join(keys)


# How the dev values mark a value to fill in (image/values.dev*.json).
FILL_IN = "REPLACE_WITH_"


def _pin_v2_keys(compose: dict[str, Any], values: Mapping[str, Any]) -> None:
    """The root and platform keys, for orders approved with a passkey. A release that names
    neither renders without them (its launcher takes only hand-signed orders); one alone would
    refuse every engine or every order, so it is an error."""
    given = {
        LAUNCHER_ROOT_ENV: values.get("LAUNCHER_ROOT_PUBKEY"),
        LAUNCHER_PLATFORM_ENV: values.get("LAUNCHER_PLATFORM_PUBKEY"),
    }
    if all(value is None for value in given.values()):
        return
    for name in ("LAUNCHER_ROOT_PUBKEY", "LAUNCHER_PLATFORM_PUBKEY"):
        if FILL_IN in str(values.get(name)):
            raise ReleaseError(f"{name} is still a placeholder: put the real public key in it")
    environment = compose["services"][LAUNCHER]["environment"]
    environment |= {name: str(value or "").strip() for name, value in given.items()}
    try:
        read_pins(environment)
    except (ValueError, ProtocolError):
        raise ReleaseError(
            "LAUNCHER_ROOT_PUBKEY (one key) and LAUNCHER_PLATFORM_PUBKEY (comma-separated) go"
            " together: Ed25519 public keys, base64url, none a test key or used twice"
        ) from None


def build_operator_compose(values: Mapping[str, Any]) -> dict[str, Any]:
    placeholders, options = normalize_values(values)
    for key in ("AGENT_IMAGE", "ENGINE_IMAGE"):
        if not DIGEST_REF_RE.match(placeholders[key]):
            raise ReleaseError(
                f"{key}={placeholders[key]!r} must be a digest reference name@sha256:<64 hex>"
                " (an operator-attested box pins both images; tags are refused)"
            )
    for key in OPERATOR_DEV_ONLY:
        if options[key]:
            raise ReleaseError(f"{key} is dev only (not for an operator-attested box)")
    if options["CONFIDENTIAL"]:
        # A confidential agent never declares training, and every operator box carries the
        # training service: it would sit there unusable, with no error anywhere.
        raise ReleaseError(
            "CONFIDENTIAL=true is refused on an operator-attested box: it switches training "
            "off, and this compose always carries the training service"
        )
    key_file = str(values.get("MINER_KEY_FILE") or "").strip()
    if not key_file:
        raise ReleaseError("missing required values: MINER_KEY_FILE")
    training_image = str(values.get("TRAINING_IMAGE") or "").strip()
    if not DIGEST_REF_RE.match(training_image):
        raise ReleaseError(
            f"TRAINING_IMAGE={training_image!r} must be a digest reference name@sha256:<64 hex>"
        )
    order_key = _order_keys(values)
    filled = {
        **placeholders,
        "NAME": str(options["NAME"]),
        "AGENT_DIGEST": _image_digest(placeholders["AGENT_IMAGE"]),
        "ENGINE_DIGEST": _image_digest(placeholders["ENGINE_IMAGE"]),
        "MINER_KEY_FILE": key_file,
        "LAUNCHER_ORDER_PUBKEY": order_key,
        "TRAINING_IMAGE": training_image,
    }
    compose = _substitute(operator_compose_dict(gpu=bool(options["GPU"])), filled)
    left = _find_placeholders(compose)
    if left:
        raise ReleaseError(f"unreplaced placeholders: {sorted(set(left))}")
    _pin_v2_keys(compose, values)
    if options["DELETES_AT_MS"]:
        compose["services"][AGENT]["environment"][DELETES_AT_ENV] = options["DELETES_AT_MS"]
    return compose  # type: ignore[no-any-return]


def lint_operator_compose(compose: Mapping[str, Any]) -> None:
    """The operator-attested box rules; raise ReleaseError listing every violation."""
    errors = _shared_violations(
        _core_view(compose),
        False,
        OPERATOR_TOP_KEYS,
        OPERATOR_SERVICE_KEYS,
        (AGENT, ENGINE, PREPARE),
    )
    errors += _launcher_box_violations(compose)
    if DSTACK_SOCKET in json.dumps(compose):
        errors.append("an operator-attested box must not mount or name the dstack socket")
    services = compose.get("services") or {}
    agent_env = _agent_env(compose)
    if agent_env.get("TRISHOOL_TEE_MODE") != OPERATOR_TEE_MODE:
        errors.append("TRISHOOL_TEE_MODE must be 'operator'")
    for service, env_name in ((AGENT, "TRISHOOL_AGENT_IMAGE_DIGEST"), (ENGINE, ENGINE_DIGEST_ENV)):
        image = str((services.get(service) or {}).get("image", ""))
        digest = str(agent_env.get(env_name, ""))
        if not OPERATOR_DIGEST_RE.match(digest) or digest != _image_digest(image):
            errors.append(f"{env_name} must be the digest of the {service} image")
    if MINER_KEY_ENV in agent_env:
        errors.append(f"{MINER_KEY_ENV} must not be in the environment (use the secret file)")
    if agent_env.get(MINER_KEY_FILE_ENV) != f"/run/secrets/{MINER_KEY_SECRET}":
        errors.append(f"{MINER_KEY_FILE_ENV} must be /run/secrets/{MINER_KEY_SECRET}")
    secret = (compose.get("secrets") or {}).get(MINER_KEY_SECRET)
    if (
        (services.get(AGENT) or {}).get("secrets") != [MINER_KEY_SECRET]
        or any("secrets" in service for name, service in services.items() if name != AGENT)
        or set(compose.get("secrets") or {}) != {MINER_KEY_SECRET}
        or not isinstance(secret, Mapping)
        or set(secret) != {"file"}
        or not str(secret["file"]).strip()
    ):
        errors.append(f"the Miner Key must be the file secret '{MINER_KEY_SECRET}', agent only")
    errors += _prepare_violations(services)
    for name in (AGENT, ENGINE, PREPARE):
        errors += hardening.violations(name, services.get(name) or {})
    for key in ENGINE_KMSG_GRANT:
        if key in (services.get(ENGINE) or {}):
            errors.append(f"{ENGINE}: forbidden key '{key}' (the operator engine holds no grant)")
    errors += _release_violations(compose)
    if errors:
        raise ReleaseError("operator-attested box violations:\n  - " + "\n  - ".join(errors))


def _core_view(compose: Mapping[str, Any]) -> dict[str, Any]:
    """The compose as the shared rules know it (agent, engine, prepare): the launcher, training,
    their networks and the scratch volume have their own rules (_launcher_box_violations)."""
    view = copy.deepcopy(dict(compose))
    services = view.get("services") or {}
    for name in (LAUNCHER, TRAINING, DATA_INIT):
        services.pop(name, None)
    for name in LAUNCHER_NETWORKS:
        (view.get("networks") or {}).pop(name, None)
    for name in (SCRATCH_VOLUME, *TRAINING_MEMORY_VOLUMES):
        (view.get("volumes") or {}).pop(name, None)
    agent = services.get(AGENT) or {}
    own_networks = (hardening.LAUNCHER_NET, TRAINING_NET)
    agent["networks"] = [n for n in agent.get("networks") or [] if n not in own_networks]
    if "volumes" in agent:
        agent["volumes"] = [v for v in agent["volumes"] if v not in AGENT_TRAINING_VOLUMES]
    (agent.get("environment") or {}).pop(TRAINING_SSHD_ENV, None)
    return view


LAUNCHER_KEYS = frozenset(
    {
        "image",
        "user",
        "entrypoint",
        "restart",
        "read_only",
        "tmpfs",
        "cap_drop",
        "security_opt",
        "ulimits",
        "environment",
        "volumes",
        "networks",
        "logging",
    }
)
TRAINING_KEYS = frozenset(
    {
        "image",
        "user",
        "init",
        "restart",
        "read_only",
        "tmpfs",
        "cap_drop",
        "security_opt",
        "ulimits",
        "volumes",
        "networks",
        "shm_size",
        "logging",
        "deploy",
    }
)


def _launcher_box_violations(
    compose: Mapping[str, Any], sealed: bool = False, allow_tags: bool = False
) -> list[str]:
    """The launcher and training rules (D24-D27). `sealed`: the dstack
    compose, which has no seccomp file, no project name and pins the measured engine instead."""
    errors = hardening.launcher_violations(dict(compose), seccomp=not sealed)
    services = compose.get("services") or {}
    launcher = services.get(LAUNCHER) or {}
    training = services.get(TRAINING) or {}
    agent = services.get(AGENT) or {}
    networks = compose.get("networks") or {}
    if not launcher or not training:
        return [*errors, f"a v1 box must have the {LAUNCHER} and {TRAINING} services"]
    for name, service, allowed in (
        (LAUNCHER, launcher, LAUNCHER_KEYS),
        (TRAINING, training, TRAINING_KEYS),
    ):
        errors += [
            f"{name}: key '{key}' is not in the allow-list"
            for key in sorted(set(service) - allowed)
        ]
        errors += hardening.violations(name, service, seccomp=not sealed)
        if service.get("ulimits") != NO_CORE_DUMPS:
            errors.append(f"{name}: core dumps must be off (ulimits {NO_CORE_DUMPS})")
        if service.get("restart") != "always":
            errors.append(f"{name}: restart must be 'always'")
    if launcher.get("image") != agent.get("image"):
        errors.append(f"{LAUNCHER}: must use the agent image")
    if launcher.get("entrypoint") != LAUNCHER_ENTRYPOINT:
        errors.append(f"{LAUNCHER}: entrypoint must be exactly {LAUNCHER_ENTRYPOINT}")
    if launcher.get("user") != LAUNCHER_USER:
        errors.append(f"{LAUNCHER}: user must be {LAUNCHER_USER} (the Docker socket is root's)")
    env = launcher.get("environment") or {}
    wanted = {LAUNCHER_KEY_ENV} if sealed else {LAUNCHER_KEY_ENV, LAUNCHER_PROJECT_ENV}
    if set(env) not in (wanted, wanted | LAUNCHER_V2_ENV) or (
        not sealed and env.get(LAUNCHER_PROJECT_ENV) != compose.get("name")
    ):
        errors.append(
            f"{LAUNCHER}: environment must be exactly the order key"
            + ("" if sealed else " and project name")
            + ", with the root and platform keys both or neither"
        )
    if (agent.get("environment") or {}).get(LAUNCHER_URL_ENV) != LAUNCHER_URL:
        errors.append(f"{LAUNCHER_URL_ENV} must be {LAUNCHER_URL}")
    training_image = str(training.get("image", ""))
    tagged = allow_tags and TAG_REF_RE.match(training_image) and "@" not in training_image
    if not OPERATOR_DIGEST_RE.match(_image_digest(training_image)) and not tagged:
        errors.append(f"{TRAINING}: image must be pinned by digest")
    if training.get("user") != TRAINING_USER:
        errors.append(f"{TRAINING}: user must be {TRAINING_USER} (the training user, never root)")
    if training.get("init") is not True:
        errors.append(f"{TRAINING}: init must be true (reaps the users' processes)")
    if training.get("volumes") != TRAINING_VOLUMES:
        errors.append(f"{TRAINING}: volumes must be exactly {TRAINING_VOLUMES}")
    if [v for v in agent.get("volumes") or [] if "training" in v] != AGENT_TRAINING_VOLUMES:
        errors.append(f"{AGENT}: training volumes must be exactly {AGENT_TRAINING_VOLUMES}")
    if (agent.get("environment") or {}).get(TRAINING_SSHD_ENV) != TRAINING_SSHD:
        errors.append(f"{TRAINING_SSHD_ENV} must be {TRAINING_SSHD}")
    for name, want in TRAINING_MEMORY_VOLUMES.items():
        if (compose.get("volumes") or {}).get(name) != want:
            errors.append(f"top-level volume {name} must be exactly {want}")
    training_networks = list(training.get("networks") or [])
    if training_networks != [TRAINING_NET, TRAINING_EGRESS_NET]:
        errors.append(
            f"{TRAINING}: networks must be exactly [{TRAINING_NET}, {TRAINING_EGRESS_NET}]"
        )
    if not (networks.get(TRAINING_NET) or {}).get("internal"):
        errors.append(f"network '{TRAINING_NET}' must be internal: true")
    ways_out = [n for n in training_networks if not (networks.get(n) or {}).get("internal")]
    if ways_out != [TRAINING_EGRESS_NET]:
        errors.append(
            f"{TRAINING_NETWORK_OPEN}: {TRAINING}: exactly one network with a way out "
            f"({TRAINING_EGRESS_NET})"
        )
    for name, service in services.items():
        if name != TRAINING and TRAINING_EGRESS_NET in (service.get("networks") or []):
            errors.append(
                f"{TRAINING_NETWORK_OPEN}: network '{TRAINING_EGRESS_NET}' is the training "
                "container's alone"
            )
    if SCRATCH_VOLUME not in (compose.get("volumes") or {}):
        errors.append(f"top-level volumes must include {SCRATCH_VOLUME}")
    for device in _devices(training):
        if set(device.get("capabilities") or []) - GPU_CAPABILITIES:
            errors.append(f"{TRAINING}: device reservation beyond {GPU_CAPABILITIES}")
    return errors


def _prepare_violations(services: Mapping[str, Any]) -> list[str]:
    errors = []
    step = services.get(PREPARE) or {}
    if step.get("image") != (services.get(AGENT) or {}).get("image"):
        errors.append(f"{PREPARE}: must use the agent image")
    if step.get("entrypoint") != PREPARE_ENTRYPOINT:
        errors.append(f"{PREPARE}: entrypoint must be exactly {PREPARE_ENTRYPOINT}")
    if "restart" in step:
        errors.append(f"{PREPARE}: runs once; no restart policy")
    if step.get("networks") != ["box"]:
        errors.append(f"{PREPARE}: networks must be exactly [box]")
    if "deploy" in step:
        errors.append(f"{PREPARE}: must not reserve GPUs")
    if (services.get(ENGINE) or {}).get("depends_on") != {PREPARE: PREPARE_DONE}:
        errors.append(f"{ENGINE}: depends_on must wait for {PREPARE} to complete")
    return errors


# Release tooling runs from the repository: the profile is generated next to Docker's default.
REPO_ROOT = Path(__file__).resolve().parents[3]
SECCOMP_DIR = REPO_ROOT / "image" / "seccomp"
STRICT_SECCOMP = SECCOMP_DIR / hardening.SECCOMP_FILE_NAME


def strict_seccomp_text() -> str:
    docker_default = json.loads((SECCOMP_DIR / "docker-default.json").read_text())
    return json.dumps(hardening.strict_profile(docker_default), indent=2) + "\n"


OPERATOR_RENDER_HELP = (
    "Render an operator-attested (non-TEE) box's plain Docker Compose file. CONFIDENTIAL=true "
    "is refused here: it would switch training off on a box that always carries it."
)


def render_operator_template() -> str:
    """The committed operator-attested template, generated from operator_compose_dict (see test)."""
    return (
        "# GENERATED by src/trishool_miner/bootstrap/release.py (`make compose-template`); "
        "do not edit.\n# {{PLACEHOLDERS}} are filled by `release.py render-operator`.\n"
        + to_yaml(operator_compose_dict())
    )


def render_operator(
    values: Mapping[str, Any], release_day: date | None = None, release_number: int = 1
) -> str:
    """The operator-attested box's docker-compose.yml text (linted), with its generated release
    id."""
    values = _with_release_id(values, release_day, release_number)
    compose = build_operator_compose(values)
    lint_operator_compose(compose)
    name = compose["name"]
    return (
        "# Operator-attested Trishool box (no TEE). GENERATED by release.py render-operator.\n"
        "# Before the first `docker compose up`, as root on the host:\n"
        "#   - the Miner Key file holds only the key, owned by uid 10001, mode 0400, in a\n"
        "#     folder only root can open (0700);\n"
        f"#   - keep {hardening.SECCOMP_FILE_NAME} next to this file (written with it): compose\n"
        "#     reads the seccomp profile from this file's folder;\n"
        "#   - only for a data volume from an older release: hand its engine folder to the\n"
        "#     box user once,\n"
        f"#     docker run --rm --user 0 --entrypoint chown -v {name}_{DATA_VOLUME}:/data \\\n"
        f"#       {compose['services'][AGENT]['image']} -R 10001:10001 /data/engine\n"
        + to_yaml(compose)
    )


# ---- dstack app-compose.json + hash ------------------------------------------------------------


def allowed_envs(options: Mapping[str, Any]) -> list[str]:
    return [] if options["DEV_MINER_KEY"] else [MINER_KEY_ENV]


def app_compose_dict(compose_yaml: str, options: Mapping[str, Any]) -> dict[str, Any]:
    provider = options["KEY_PROVIDER"]
    # Empty: no script (dstack and the platform read "" as none; the Phala provision drops the
    # field). Only a dev render with PRELOAD_IMAGES carries one, and it only loads images.
    script = pre_launch_script(options["PRELOAD_IMAGES"]) if options["PRELOAD_IMAGES"] else ""
    return {
        "pre_launch_script": script,
        "manifest_version": MANIFEST_VERSION,
        "name": options["NAME"],
        "runner": "docker-compose",
        "docker_compose_file": compose_yaml,
        # dstack 0.6 reads `key_provider` first; the booleans are the pre-0.6 fallback.
        "key_provider": provider,
        "kms_enabled": provider == "kms",
        "gateway_enabled": False,
        "public_logs": False,
        "public_sysinfo": False,
        "public_tcbinfo": False,
        "local_key_provider_enabled": provider == "local",
        "allowed_envs": allowed_envs(options),
        "no_instance_id": False,
        "secure_time": True,
    }


def canonical_json(obj: Any) -> bytes:
    """dstack's deterministic JSON: sorted keys, compact, UTF-8 (no ASCII escaping)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def compose_hash(app_compose_bytes: bytes) -> str:
    return hashlib.sha256(app_compose_bytes).hexdigest()


def release_id_for(day: date, number: int = 1) -> str:
    """`box-YYYY.MM.DD` for the day's first release, `box-YYYY.MM.DD.N` for the N-th."""
    if number < 1:
        raise ReleaseError(f"the release number must be 1 or more, not {number}")
    base = f"box-{day:%Y.%m.%d}"
    return base if number == 1 else f"{base}.{number}"


def is_release_id(text: str) -> bool:
    """True for a generated release id: the date form, on a real calendar day."""
    found = RELEASE_ID_RE.match(text)
    if not found:
        return False
    try:
        date(int(found.group(1)), int(found.group(2)), int(found.group(3)))
    except ValueError:
        return False
    return True


def _with_release_id(
    values: Mapping[str, Any], release_day: date | None, release_number: int
) -> dict[str, Any]:
    """`values` with BOX_RELEASE_ID set to the generated id (today in UTC unless a day is
    given). A typed id is refused."""
    if str(values.get(RELEASE_ID_VALUE) or "").strip():
        raise ReleaseError(
            "BOX_RELEASE_ID is generated (box-YYYY.MM.DD, .N with --number for the day's N-th "
            "release); remove it from the values"
        )
    day = release_day or datetime.now(UTC).date()
    return {**values, RELEASE_ID_VALUE: release_id_for(day, release_number)}


def _sealed_app_bytes(values: Mapping[str, Any], allow_tags: bool) -> bytes:
    _, options = normalize_values(values)
    return canonical_json(app_compose_dict(render(values, allow_tags), options))


def _refuse_free_text(app: Mapping[str, Any]) -> None:
    """The measured app-compose carries no comment line and a generated release id only."""
    texts = (str(app["docker_compose_file"]), str(app.get("pre_launch_script", "")))
    if any(line.lstrip().startswith("#") for text in texts for line in text.splitlines()):
        raise ReleaseError("the measured compose may not carry comment lines")
    found = re.search(r'"TRISHOOL_BOX_RELEASE_ID": "([^"]*)"', str(app["docker_compose_file"]))
    if not found or not is_release_id(found.group(1)):
        raise ReleaseError("the measured compose must set a generated box-YYYY.MM.DD release id")


def build_release(
    values: Mapping[str, Any],
    allow_tags: bool = False,
    sources: Mapping[str, Any] | None = None,
    *,
    host: str = "own",
    source_commit: str | None = None,
    source_commit_missing: str = "the miner checkout's commit is not known",
    release_day: date | None = None,
    release_number: int = 1,
) -> dict[str, Any]:
    """Return {'docker_compose', 'app_compose' (bytes), 'compose_hash', 'record'}. `sources`
    (each image's commit and tag) fills the record's `register` object; without it, the tags in
    the image refs and `source_commit` do."""
    values, tags = release_register.split_image_tags(values)
    values = _with_release_id(values, release_day, release_number)
    # Own-host boxes have no host helper to reboot them: the agent heals at container level.
    # Phala (and any other host) keeps the agent's default, so its render is unchanged.
    target = sources.get("host", host) if isinstance(sources, Mapping) else host
    if target == OWN_HOST and "FAULT_HEAL" not in values:
        values = {**values, "FAULT_HEAL": "container"}
    placeholders, options = normalize_values(values)
    if options["NAME"] != APP_NAME:
        raise ReleaseError(
            f"NAME is fixed ({APP_NAME}) in a sealed release: the app name is measured and public "
            "in every proof; remove NAME from the values"
        )
    compose_yaml = render(values, allow_tags)
    app = app_compose_dict(compose_yaml, options)
    if target == PHALA_HOST:
        # Phala measures its gateway's port policy into the app-compose: a Phala render
        # registers it too, so the registered reference and the measured app-compose agree
        # (admission requires it to be equal). Own hosts have no gateway.
        app["port_policy"] = copy.deepcopy(PHALA_PORT_POLICY)
    _refuse_free_text(app)
    app_bytes = canonical_json(app)
    chash = compose_hash(app_bytes)
    register_missing: list[str] = []
    if sources is None:
        sources, register_missing = release_register.auto_sources(
            values, tags, source_commit, source_commit_missing, host, bool(options["GPU"])
        )
    register = None
    if sources is not None:
        register, register_missing = release_register.register_object(
            build_compose(values, allow_tags),
            placeholders["BOX_RELEASE_ID"],
            placeholders["AGENT_IMAGE"],
            placeholders["ENGINE_IMAGE"],
            chash,
            app_bytes,
            sources,
            str(options["DSTACK_OS_IMAGE"]),
        )
    record = {
        "box_release_id": placeholders["BOX_RELEASE_ID"],
        "compose_hash": chash,
        "images": {"agent": placeholders["AGENT_IMAGE"], "engine": placeholders["ENGINE_IMAGE"]},
        "dstack_os_image": options["DSTACK_OS_IMAGE"],
        "allowed_envs": allowed_envs(options),
        "key_provider": options["KEY_PROVIDER"],
        "dev_miner_key": bool(options["DEV_MINER_KEY"]),
        "preload_images": options["PRELOAD_IMAGES"],
        "restart_after_s": options["RESTART_AFTER_S"],
        "reboot_after_s": options["REBOOT_AFTER_S"],
        "warm_up_first_try_s": options["WARM_UP_FIRST_TRY_S"],
        "engine_no_progress_s": options["ENGINE_NO_PROGRESS_S"],
        "fault_drill_after_s": options["FAULT_DRILL_AFTER_S"],
        "binding_fallback_drill_after_s": options["BINDING_FALLBACK_DRILL_AFTER_S"],
        "max_in_flight": options["MAX_IN_FLIGHT"],
        "engine_shm_gb": options["ENGINE_SHM_GB"],
        "deletes_at_ms": options["DELETES_AT_MS"],
        "manifest_version": MANIFEST_VERSION,
        "register": register,
        "register_missing": register_missing,
    }
    return {
        "docker_compose": compose_yaml,
        "app_compose": app_bytes,
        "compose_hash": chash,
        "record": record,
    }


# ---- Phala Cloud gateway port policy (BX-29) ------------------------------------------------
#
# On Phala Cloud the gateway's `port_policy` is part of the measured app-compose. Left out, a new
# CVM gets Phala's default (the published ports, 8090, and 22 when the CVM is set up for SSH) and
# an update keeps the CVM's policy. Nothing of ours listens on 22: training SSH reaches the box
# through its own outbound line, never an inbound port. 8090 is dstack's guest agent, which Phala
# Cloud reads status and attestation through (logs stay off: `public_logs` is false); none of our
# containers serve on it. `phala deploy` reads `phala.toml` from the folder it runs in and sends
# this table on create and on update. Phala's gateway itself is off by default (boxes only dial out
# to our hub): pass `--no-gateway`; the policy is kept as is, measured either way.
PHALA_GATEWAY_PORTS = (8090,)
PHALA_PORT_POLICY: dict[str, Any] = {
    "restrict_mode": True,
    "ports": [{"port": port, "pp": False} for port in PHALA_GATEWAY_PORTS],
}
PHALA_TOML = (
    "# Written by `release.py render` (BX-29). Run `phala deploy --no-gateway` from this folder:\n"
    "# Phala's gateway is off by default, and the policy still forwards only dstack's\n"
    "# guest agent (8090) should it be turned on: never 22, never a port of ours.\n"
    "[port_policy]\n"
    "restrict_mode = true\n"
    "ports = ["
    + ", ".join(f"{{ port = {port}, pp = false }}" for port in PHALA_GATEWAY_PORTS)
    + "]\n"
)


def write_release(
    values: Mapping[str, Any],
    out: Path,
    allow_tags: bool = False,
    sources: Mapping[str, Any] | None = None,
    host: str = "own",
    release_day: date | None = None,
    release_number: int = 1,
) -> str:
    """Without `sources`, the image refs' tags and this checkout's commit fill `register`."""
    _, tags = release_register.split_image_tags(values)
    needs_commit = sources is None and bool(tags)
    commit, why = release_register.source_commit(REPO_ROOT) if needs_commit else (None, "")
    rel = build_release(
        values,
        allow_tags,
        sources,
        host=host,
        source_commit=commit,
        source_commit_missing=why,
        release_day=release_day,
        release_number=release_number,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "docker-compose.yml").write_text(rel["docker_compose"])
    (out / "app-compose.json").write_bytes(rel["app_compose"])  # exact bytes: hashed as-is
    (out / "compose-hash.txt").write_text(rel["compose_hash"] + "\n")
    (out / "release.json").write_text(json.dumps(rel["record"], indent=2, sort_keys=True) + "\n")
    (out / "phala.toml").write_text(PHALA_TOML)
    _say_how_to_register(out / "release.json", rel["record"]["register_missing"])
    return str(rel["compose_hash"])


def _say_how_to_register(release_json: Path, missing: list[str]) -> None:
    """On stderr, so stdout stays the compose hash alone."""
    if missing:
        lines = [f"release.json has no `register` object ({len(missing)} to fix):"]
        lines += [f"  - {reason}" for reason in missing]
        lines.append("Render again with --sources to register it in one approval.")
    else:
        lines = [
            "Register this release in one approval (allow-list, build, image sources):",
            f"  trishool-admin register-release {release_json} --api <admin API> "
            "--key-file <your staff key file>",
        ]
    print("\n".join(lines), file=sys.stderr)


# ---- CLI ---------------------------------------------------------------------------------------


def _read_values(path: Path) -> dict[str, Any]:
    values = json.loads(path.read_text())
    if not isinstance(values, dict):
        raise ReleaseError(f"{path} must be a JSON object of values")
    return values


def _phala_command(args: argparse.Namespace) -> str:
    """phala-provision or phala-commit. Run as `python -m`, this file is `__main__`, and
    release_phala's errors derive from the package module's ReleaseError, not this one's: turn
    them into this module's, so the command prints `error: …` and exits 1."""
    from trishool_miner.bootstrap import release_phala  # it imports this module

    try:
        if args.cmd == "phala-provision":
            return _phala_provision(args)
        return _phala_commit(args)
    except release_phala.release.ReleaseError as exc:
        raise ReleaseError(str(exc)) from exc


def _phala_provision(args: argparse.Namespace) -> str:
    from trishool_miner.bootstrap import release_phala  # it imports this module

    if args.values:
        write_release(
            _read_values(args.values),
            args.out,
            args.allow_tags,
            host="phala",
            release_day=args.date,
            release_number=args.number,
        )
    policy = release_phala.port_policy(release_phala.parse_ports(args.ports), args.allow_ssh_port)
    body = release_phala.create_body(
        args.out, args.name, args.instance_type, args.os_image, args.disk_gb, policy, args.gateway
    )
    answer = release_phala.provision(body, args.phala_key_file.read_text().strip())
    chash = release_phala.adopt(args.out, answer, policy, args.gateway)
    _say_how_to_register(args.out / "release.json", [])
    return chash


def _phala_commit(args: argparse.Namespace) -> str:
    from trishool_miner.bootstrap import release_phala  # it imports this module

    env = {MINER_KEY_ENV: args.miner_key_file.read_text().strip()}
    created = release_phala.commit(args.out, env, args.phala_key_file.read_text().strip())
    return str(created.get("id") or created.get("vm_uuid"))


def _day(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a date (YYYY-MM-DD): {text}") from exc


def _release_id_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--number",
        type=int,
        default=1,
        help="the release id's N for the day's N-th release: box-YYYY.MM.DD.N (default 1: none)",
    )
    parser.add_argument(
        "--date",
        type=_day,
        default=None,
        help="the release id's day, YYYY-MM-DD (default today in UTC; to render a past release "
        "again)",
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="release.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="render compose + app-compose.json + hash")
    r.add_argument("--values", required=True, type=Path)
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--allow-tags", action="store_true", help="dev only: accept image tags")
    r.add_argument(
        "--sources",
        type=Path,
        help="JSON: each image's repo_commit and tag (+ host, retire) for release.json's register",
    )
    rs = sub.add_parser(
        "render-operator",
        help="render an operator-attested box's plain compose file",
        description=OPERATOR_RENDER_HELP,
    )
    rs.add_argument("--values", required=True, type=Path)
    rs.add_argument("--out", required=True, type=Path)
    pp = sub.add_parser(
        "phala-provision",
        help="Phala host: provision the render and register Phala's measured app-compose",
    )
    pp.add_argument(
        "--values",
        type=Path,
        help="render these values for the phala host first (no separate `render`)",
    )
    pp.add_argument("--allow-tags", action="store_true", help="dev only: as for render")
    pp.add_argument("--out", required=True, type=Path, help="the render folder")
    pp.add_argument("--name", required=True)
    pp.add_argument("--instance-type", required=True)
    pp.add_argument("--os-image", required=True, help="e.g. dstack-0.6.7")
    pp.add_argument("--disk-gb", type=int, default=60)
    pp.add_argument("--phala-key-file", required=True, type=Path)
    pp.add_argument(
        "--ports",
        default="8090",
        help="the ports Phala's gateway forwards, comma-separated (default 8090 only, BX-29); "
        "known: 8090, and 22 with --allow-ssh-port",
    )
    pp.add_argument(
        "--allow-ssh-port",
        action="store_true",
        help="accept 22 in --ports (warns: it re-opens the SSH port); only to reproduce a box "
        "set up before BX-29 exactly",
    )
    pp.add_argument(
        "--gateway",
        action="store_true",
        help="turn Phala's gateway on (default off: a box only dials out to the hub); "
        "only for a release that truly needs inbound access",
    )
    pc = sub.add_parser(
        "phala-commit",
        help="Phala host: create the CVM from the provision that was registered",
    )
    pc.add_argument("--out", required=True, type=Path, help="the folder `phala-provision` wrote")
    pc.add_argument("--phala-key-file", required=True, type=Path)
    pc.add_argument("--miner-key-file", required=True, type=Path)
    for parser in (r, rs, pp):
        _release_id_options(parser)
    t = sub.add_parser("template", help="(re)generate the committed compose templates")
    t.add_argument("--dir", required=True, type=Path)
    args = p.parse_args(argv)
    try:
        if args.cmd == "render":
            sources = _read_values(args.sources) if args.sources else None
            print(
                write_release(
                    _read_values(args.values),
                    args.out,
                    args.allow_tags,
                    sources,
                    release_day=args.date,
                    release_number=args.number,
                )
            )
        elif args.cmd in ("phala-provision", "phala-commit"):
            print(_phala_command(args))
        elif args.cmd == "render-operator":
            text = render_operator(_read_values(args.values), args.date, args.number)
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "docker-compose.yml").write_text(text)
            (args.out / hardening.SECCOMP_FILE_NAME).write_text(STRICT_SECCOMP.read_text())
        else:
            args.dir.mkdir(parents=True, exist_ok=True)
            (args.dir / "docker-compose.template.yml").write_text(render_template(True))
            (args.dir / "docker-compose.cpu.template.yml").write_text(render_template(False))
            (args.dir / "docker-compose.operator.template.yml").write_text(
                render_operator_template()
            )
            STRICT_SECCOMP.write_text(strict_seccomp_text())
    except (ReleaseError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
