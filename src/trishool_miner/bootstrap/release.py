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
from pathlib import Path
from typing import Any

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
    "BOX_RELEASE_ID",
    "HARDWARE_PROFILE",
)
DEFAULT_VALUES: dict[str, str] = {
    "LINE_BACKUP_URL": "",
    "EXPECT_GPUS": "true",
    "ALLOW_INSECURE_LINE": "false",
    "TEE_MODE": "dstack",
}
# Structural / app-compose options (not placeholders).
DEFAULT_OPTIONS: dict[str, Any] = {
    "GPU": True,  # False -> no GPU reservations (dev CPU-only VM); never for prod
    "NAME": "trishool-box",
    "KEY_PROVIDER": "kms",  # 'kms' | 'local' | 'tpm' (Google TDX has no 'local')
    "DSTACK_OS_IMAGE": "",  # recorded in the release record only (measured via RTMR0-2)
    # Dev only (needs allow_tags): literal Miner Key in the compose, for key providers without
    # encrypted env (tpm). The key becomes part of the measured compose; never for a release.
    "DEV_MINER_KEY": "",
    # Dev only (needs allow_tags): [{"image", "url", "sha256"}] archives (`docker save`) that the
    # measured pre_launch_script downloads, checks and `docker load`s, so no registry is needed.
    "PRELOAD_IMAGES": [],
    # Dev only (needs allow_tags): seconds in the agent environment. RESTART_AFTER_S shortens the
    # offline process restart (agent default 300). REBOOT_AFTER_S is still passed through so an
    # older compose loads; the agent does not reboot an outage because of it. "" = omit.
    "RESTART_AFTER_S": "",
    "REBOOT_AFTER_S": "",
    # True only on a release with no engineer shell. False leaves the compose unchanged.
    "CONFIDENTIAL": False,
}
DEV_TIMER_ENV = {
    "RESTART_AFTER_S": "TRISHOOL_RESTART_AFTER_S",
    "REBOOT_AFTER_S": "TRISHOOL_REBOOT_AFTER_S",
}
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
    }
)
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
        "TRISHOOL_DECLARED_PROFILE": ph("HARDWARE_PROFILE"),
        "TRISHOOL_EXPECT_GPUS": ph("EXPECT_GPUS"),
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
    merged: dict[str, Any] = {**DEFAULT_VALUES, **DEFAULT_OPTIONS, **values}
    ssh = merged.get("SSH_CA_PUBKEYS")
    if isinstance(ssh, list):
        merged["SSH_CA_PUBKEYS"] = "\n".join(str(x).strip() for x in ssh if str(x).strip())
    for key in ("EXPECT_GPUS", "ALLOW_INSECURE_LINE"):
        if isinstance(merged.get(key), bool):
            merged[key] = "true" if merged[key] else "false"
    merged["CONFIDENTIAL"] = _option_bool(merged.get("CONFIDENTIAL", False))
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
    return placeholders, options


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


# The agent (uid 10001, no caps) cannot reboot the VM; it drops a request file on the data volume
# and this root helper, started from the measured pre_launch_script, reboots the host.
REBOOT_HELPER_LOOP = (
    "while :; do "
    'm=$(docker volume inspect -f "{{.Mountpoint}}" dstack_' + DATA_VOLUME + " 2>/dev/null) || m=; "
    'f="$m/.trishool/reboot-request"; '
    'if [ -n "$m" ] && [ -e "$f" ]; then '
    'rm -f "$f"; sync; systemctl reboot --force || reboot -f; '
    "fi; sleep 5; done"
)


def pre_launch_script(images: list[dict[str, str]]) -> str:
    """dstack 0.6 sources this under `set -euo pipefail` after dockerd, before compose up."""
    lines = [
        # The read-only /weights mount is the volume subpath `models`. Docker refuses the
        # mount when that directory does not exist yet, which is before the first download.
        "docker volume create dstack_" + DATA_VOLUME + " >/dev/null 2>&1 || true",
        "wm=$(docker volume inspect -f '{{.Mountpoint}}' dstack_"
        + DATA_VOLUME
        + " 2>/dev/null) || wm=",
        # docker volume create plus this directory makes the volume non-empty, so Docker
        # does not copy the agent image's /data (uid 10001). chown restores that owner;
        # the engine runs as root and can still create its cache under /data.
        'if [ -n "$wm" ]; then mkdir -p "$wm/models" || true; '
        'chown 10001:10001 "$wm" "$wm/models" || true; fi',
        f"trishool_reboot_loop='{REBOOT_HELPER_LOOP}'",
        "if command -v systemd-run >/dev/null 2>&1; then",
        '  systemd-run --unit=trishool-reboot-helper --collect sh -c "$trishool_reboot_loop"'
        " >/dev/null 2>&1 || true",
        "else",
        '  setsid nohup sh -c "$trishool_reboot_loop" >/dev/null 2>&1 &',
        "fi",
    ]
    if images:
        lines += [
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
    # The quote is extended before this script runs. Printing it here is how a
    # release boot is recorded: the guest has no login, and the measured file
    # cannot grow a second channel. Markers keep the serial log parseable.
    lines += [
        "echo TRISHOOL_QUOTE_B64_BEGIN",
        "( dd if=/dev/zero bs=64 count=1 status=none | "
        "/bin/dstack-util quote | base64 -w 76 ) || true",
        "echo TRISHOOL_QUOTE_B64_END",
        "echo TRISHOOL_EVENTLOG_B64_BEGIN",
        "( /bin/dstack-util eventlog | base64 -w 76 ) || true",
        "echo TRISHOOL_EVENTLOG_B64_END",
        "echo TRISHOOL_SHOW_BEGIN",
        "/bin/dstack-util show || true",
        "echo TRISHOOL_SHOW_END",
        "echo TRISHOOL_NPROC $(nproc 2>/dev/null || echo 0)",
        "echo TRISHOOL_MEMKB $(awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)",
    ]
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
    if str(values.get("TRAINING_IMAGE") or "").strip():
        raise ReleaseError("TRAINING_IMAGE is for operator-attested boxes only (TEE: after P2)")
    check_image_ref("AGENT_IMAGE", placeholders["AGENT_IMAGE"], allow_tags)
    check_image_ref("ENGINE_IMAGE", placeholders["ENGINE_IMAGE"], allow_tags)
    compose = _substitute(compose_dict(gpu=bool(options["GPU"])), placeholders)
    left = _find_placeholders(compose)
    if left:
        raise ReleaseError(f"unreplaced placeholders: {sorted(set(left))}")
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
    if options["CONFIDENTIAL"]:
        _make_confidential(compose)
    return compose  # type: ignore[no-any-return]


def _make_confidential(compose: dict[str, Any]) -> None:
    agent_env = compose["services"][AGENT]["environment"]
    agent_env["TRISHOOL_CONFIDENTIAL"] = "true"
    if not str(agent_env.get("TRISHOOL_SSH_CA_PUBKEYS", "")).strip():
        agent_env.pop("TRISHOOL_SSH_CA_PUBKEYS", None)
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
        + to_yaml(compose_dict(gpu=gpu))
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
    errors = _shared_violations(compose, allow_tags, SEALED_TOP_KEYS, ALLOWED_SERVICE_KEYS)
    errors += _dstack_violations(compose, allow_tags, dev_miner_key)
    if errors:
        raise ReleaseError("sealed-box violations:\n  - " + "\n  - ".join(errors))


SEALED_TOP_KEYS = frozenset({"services", "networks", "volumes"})


def _shared_violations(
    compose: Mapping[str, Any],
    allow_tags: bool,
    top_keys: frozenset[str],
    service_keys: frozenset[str],
) -> list[str]:
    """The rules every box compose follows, sealed or operator-attested."""
    errors: list[str] = []
    extra_top = set(compose) - top_keys
    if extra_top:
        errors.append(f"unexpected top-level keys: {sorted(extra_top)}")
    services = compose.get("services") or {}
    if sorted(services) != sorted([AGENT, ENGINE]):
        errors.append(f"services must be exactly [{AGENT}, {ENGINE}], got {sorted(services)}")

    for name, svc in services.items():
        for key in FORBIDDEN_SERVICE_KEYS:
            granted = (
                name == ENGINE
                and key in ENGINE_KMSG_GRANT
                and svc.get(key) == ENGINE_KMSG_GRANT[key]
            )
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
    if str(agent_env.get("TRISHOOL_EXPECT_GPUS")).lower() != "true" or not _devices(agent):
        errors.append("a release must expect GPUs and reserve them")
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


def operator_compose_dict(gpu: bool = True, training: bool = False) -> dict[str, Any]:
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
    compose["secrets"] = {MINER_KEY_SECRET: {"file": ph("MINER_KEY_FILE")}}
    if training:
        _add_training(compose, gpu)
    # A fixed project name, so the data volume is always `<name>_trishool-data`.
    return {"name": ph("NAME"), **compose}


# ---- training service (design §4a): operator-attested boxes only, opt-in by TRAINING_IMAGE -------
# A training user's shell runs here, never in the agent. What makes the box key, the Miner Key and
# the agent unreachable is this service's shape, so the lint below pins every part of it: its own
# uid (not root, not the agent's 10001), read-only root, no capabilities, no-new-privileges, no
# volumes at all (no data volume, no socket), no secrets, no environment, and its own networks.
# /scratch is memory only: a restart or reboot (after every job, P4) leaves nothing behind. The
# agent reaches the image's relay (trishool_miner/training/relay.py) over the internal
# training-ctl network; the agent listens on nothing, so the user cannot reach it back.

TRAINING = "training"
TRAINING_USER = "20001:20001"
TRAINING_CTL = "training-ctl"
TRAINING_EGRESS = "training-egress"
TRAINING_RELAY_ENV = "TRISHOOL_TRAINING_RELAY"
TRAINING_RELAY = "training:7022"
TRAINING_SCRATCH_DEFAULT = "64g"
TRAINING_SCRATCH_SIZE_RE = re.compile(r"^[1-9][0-9]{0,5}[kmg]$")


def _training_tmpfs(size: str) -> str:
    return f"/scratch:uid=20001,gid=20001,mode=0700,size={size}"


def _add_training(compose: dict[str, Any], gpu: bool) -> None:
    service: dict[str, Any] = {
        "image": ph("TRAINING_IMAGE"),
        "restart": "always",
        "user": TRAINING_USER,
        "read_only": True,
        "tmpfs": [_training_tmpfs(ph("TRAINING_SCRATCH_SIZE"))],
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
        "networks": [TRAINING_CTL, TRAINING_EGRESS],
        "shm_size": "16gb",  # PyTorch data loaders; memory only, gone at the reboot
        "logging": {"driver": "json-file", "options": {"max-size": "10m", "max-file": "2"}},
    }
    if gpu:
        service["deploy"] = _gpu_reservation(["gpu", "compute", "utility"])
    compose["services"][TRAINING] = service
    agent = compose["services"][AGENT]
    agent["networks"] = [*agent["networks"], TRAINING_CTL]
    agent["environment"][TRAINING_RELAY_ENV] = TRAINING_RELAY
    compose["networks"][TRAINING_CTL] = {"driver": "bridge", "internal": True}
    compose["networks"][TRAINING_EGRESS] = {"driver": "bridge"}


def _without_training(compose: Mapping[str, Any]) -> dict[str, Any]:
    """The compose minus the training parts, for the rules every box follows."""
    rest = copy.deepcopy(dict(compose))
    services = rest.get("services") or {}
    services.pop(TRAINING, None)
    for net in (TRAINING_CTL, TRAINING_EGRESS):
        (rest.get("networks") or {}).pop(net, None)
    agent = services.get(AGENT) or {}
    if isinstance(agent.get("networks"), list):
        agent["networks"] = [n for n in agent["networks"] if n != TRAINING_CTL]
    (agent.get("environment") or {}).pop(TRAINING_RELAY_ENV, None)
    return rest


def _training_violations(compose: Mapping[str, Any]) -> list[str]:
    services = compose.get("services") or {}
    nets = compose.get("networks") or {}
    svc = services.get(TRAINING)
    agent = services.get(AGENT) or {}
    if svc is None:
        errors = []
        if (
            TRAINING_CTL in nets
            or TRAINING_EGRESS in nets
            or TRAINING_CTL in (agent.get("networks") or [])
        ):
            errors.append("training networks without a training service")
        if TRAINING_RELAY_ENV in (agent.get("environment") or {}):
            errors.append(f"{TRAINING_RELAY_ENV} without a training service")
        return errors
    errors = []
    vols = json.dumps(svc.get("volumes") or [])
    if DATA_VOLUME in vols:
        errors.append("training: data volume mounted")
    if "docker.sock" in vols:
        errors.append("training: docker socket mounted")
    if svc.get("volumes"):
        errors.append("training: volumes are not allowed (scratch is memory only)")
    if svc.get("user") != TRAINING_USER:
        errors.append(f"training: user must be {TRAINING_USER}")
    if svc.get("read_only") is not True:
        errors.append("training: read_only must be true")
    if svc.get("cap_drop") != ["ALL"]:
        errors.append("training: cap_drop must be [ALL]")
    if svc.get("security_opt") != ["no-new-privileges:true"]:
        errors.append("training: security_opt must be [no-new-privileges:true]")
    tmpfs = svc.get("tmpfs") or []
    size = str(tmpfs[0]).rsplit("size=", 1)[-1] if len(tmpfs) == 1 else ""
    if not TRAINING_SCRATCH_SIZE_RE.match(size) or tmpfs != [_training_tmpfs(size)]:
        errors.append("training: tmpfs must be exactly the private /scratch")
    if "environment" in svc:
        errors.append("training: environment is not allowed")
    if "secrets" in svc:
        errors.append("training: secrets are not allowed")
    if svc.get("networks") != [TRAINING_CTL, TRAINING_EGRESS]:
        errors.append(f"training: networks must be [{TRAINING_CTL}, {TRAINING_EGRESS}]")
    if nets.get(TRAINING_CTL) != {"driver": "bridge", "internal": True}:
        errors.append(f"network {TRAINING_CTL} must be internal: true")
    if (nets.get(TRAINING_EGRESS) or {}).get("internal"):
        errors.append(f"network {TRAINING_EGRESS} must not be internal")
    if sorted(agent.get("networks") or []) != sorted(["egress", "box", TRAINING_CTL]):
        errors.append(f"{AGENT} must be on networks egress, box and {TRAINING_CTL}")
    if (agent.get("environment") or {}).get(TRAINING_RELAY_ENV) != TRAINING_RELAY:
        errors.append(f"{TRAINING_RELAY_ENV} must be {TRAINING_RELAY}")
    for key in FORBIDDEN_SERVICE_KEYS:
        if key in svc:
            errors.append(f"training: forbidden key '{key}'")
    for key in set(svc) - ALLOWED_SERVICE_KEYS - set(FORBIDDEN_SERVICE_KEYS):
        errors.append(f"training: key '{key}' is not in the allow-list")
    if not DIGEST_REF_RE.match(str(svc.get("image", ""))):
        errors.append(f"training: image {svc.get('image')!r} is not referenced by digest")
    for dev in _devices(svc):
        caps = set(dev.get("capabilities") or [])
        if dev.get("driver") != "nvidia" or not caps or not caps <= GPU_CAPABILITIES:
            errors.append(f"training: device reservation other than nvidia: {dev}")
    if svc.get("restart") != "always":
        errors.append("training: restart must be 'always'")
    for name, other in services.items():
        if name not in (AGENT, TRAINING) and TRAINING_CTL in (other.get("networks") or []):
            errors.append(f"{name} must not join {TRAINING_CTL}")
        if name != TRAINING and TRAINING_EGRESS in (other.get("networks") or []):
            errors.append(f"{name} must not join {TRAINING_EGRESS}")
    return errors


def _image_digest(ref: str) -> str:
    return ref.split("@", 1)[1] if "@" in ref else ""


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
    key_file = str(values.get("MINER_KEY_FILE") or "").strip()
    if not key_file:
        raise ReleaseError("missing required values: MINER_KEY_FILE")
    filled = {
        **placeholders,
        "NAME": str(options["NAME"]),
        "AGENT_DIGEST": _image_digest(placeholders["AGENT_IMAGE"]),
        "ENGINE_DIGEST": _image_digest(placeholders["ENGINE_IMAGE"]),
        "MINER_KEY_FILE": key_file,
    }
    training_image = str(values.get("TRAINING_IMAGE") or "").strip()
    if training_image:
        if not DIGEST_REF_RE.match(training_image):
            raise ReleaseError(
                f"TRAINING_IMAGE={training_image!r} must be a digest reference"
                " name@sha256:<64 hex> (tags are refused)"
            )
        size = str(values.get("TRAINING_SCRATCH_SIZE", TRAINING_SCRATCH_DEFAULT)).strip()
        if not TRAINING_SCRATCH_SIZE_RE.match(size):
            raise ReleaseError(f"TRAINING_SCRATCH_SIZE={size!r} must be like 64g, 512m")
        filled |= {"TRAINING_IMAGE": training_image, "TRAINING_SCRATCH_SIZE": size}
    compose = _substitute(
        operator_compose_dict(gpu=bool(options["GPU"]), training=bool(training_image)), filled
    )
    left = _find_placeholders(compose)
    if left:
        raise ReleaseError(f"unreplaced placeholders: {sorted(set(left))}")
    # CONFIDENTIAL on an operator-attested box is hardening only (no SSH CA, in-memory engine
    # log). It does NOT make the box sealed or a TEE: its trust stays operator_attested.
    if options["CONFIDENTIAL"]:
        _make_confidential(compose)
    return compose  # type: ignore[no-any-return]


def lint_operator_compose(compose: Mapping[str, Any]) -> None:
    """The operator-attested box rules; raise ReleaseError listing every violation."""
    errors = _shared_violations(
        _without_training(compose), False, OPERATOR_TOP_KEYS, OPERATOR_SERVICE_KEYS
    )
    errors += _training_violations(compose)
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
        or "secrets" in (services.get(ENGINE) or {})
        or set(compose.get("secrets") or {}) != {MINER_KEY_SECRET}
        or not isinstance(secret, Mapping)
        or set(secret) != {"file"}
        or not str(secret["file"]).strip()
    ):
        errors.append(f"the Miner Key must be the file secret '{MINER_KEY_SECRET}', agent only")
    errors += _release_violations(compose)
    if errors:
        raise ReleaseError("operator-attested box violations:\n  - " + "\n  - ".join(errors))


OPERATOR_RENDER_HELP = (
    "Render an operator-attested (non-TEE) box's plain Docker Compose file. CONFIDENTIAL=true "
    "on an operator-attested box is hardening only (no SSH, in-memory engine log); it does NOT "
    "make the box sealed or a TEE."
)


def render_operator_template(training: bool = False) -> str:
    """The committed operator-attested templates, made from operator_compose_dict (see test)."""
    return (
        "# GENERATED by src/trishool_miner/bootstrap/release.py (`make compose-template`); "
        "do not edit.\n# {{PLACEHOLDERS}} are filled by `release.py render-operator`.\n"
        + to_yaml(operator_compose_dict(training=training))
    )


def operator_reboot_helper(name: str) -> str:
    """The root host loop that reboots when the agent asks (the agent, uid 10001 with no
    capabilities, can only drop a request file on its data volume). Same loop as a TEE box's."""
    return REBOOT_HELPER_LOOP.replace("dstack_" + DATA_VOLUME, f"{name}_{DATA_VOLUME}")


def render_operator(values: Mapping[str, Any]) -> str:
    """The operator-attested box's docker-compose.yml text (linted)."""
    compose = build_operator_compose(values)
    lint_operator_compose(compose)
    name = compose["name"]
    helper = ""
    if TRAINING in compose["services"]:
        helper = (
            "#   - training ends every job with a reboot (design §4a, P4): run this reboot helper\n"
            "#     as root at boot (e.g. a systemd unit), or the box stays in `wiping`:\n"
            f"#       sh -c '{operator_reboot_helper(name)}'\n"
            "#   - block the training network from 169.254.0.0/16 (cloud metadata) and from the\n"
            "#     host's own addresses before the first training job (P1).\n"
        )
    return (
        "# Operator-attested Trishool box (no TEE). GENERATED by release.py render-operator.\n"
        "# Before the first `docker compose up`, as root on the host:\n"
        "#   - the Miner Key file holds only the key, owned by uid 10001, mode 0400, in a\n"
        "#     folder only root can open (0700);\n"
        f"#   - docker volume create {name}_{DATA_VOLUME}\n"
        f"#   - docker run --rm --entrypoint mkdir -v {name}_{DATA_VOLUME}:/data \\\n"
        f"#       {compose['services'][AGENT]['image']} -p /data/models\n"
        + helper
        + to_yaml(compose)
    )


# ---- dstack app-compose.json + hash ------------------------------------------------------------


def allowed_envs(options: Mapping[str, Any]) -> list[str]:
    return [] if options["DEV_MINER_KEY"] else [MINER_KEY_ENV]


def app_compose_dict(compose_yaml: str, options: Mapping[str, Any]) -> dict[str, Any]:
    provider = options["KEY_PROVIDER"]
    return {
        "pre_launch_script": pre_launch_script(options["PRELOAD_IMAGES"]),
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


def build_release(values: Mapping[str, Any], allow_tags: bool = False) -> dict[str, Any]:
    """Return {'docker_compose', 'app_compose' (bytes), 'compose_hash', 'record'}."""
    placeholders, options = normalize_values(values)
    compose_yaml = render(values, allow_tags)
    app_bytes = canonical_json(app_compose_dict(compose_yaml, options))
    chash = compose_hash(app_bytes)
    record = {
        "box_release_id": placeholders["BOX_RELEASE_ID"],
        "hardware_profile": placeholders["HARDWARE_PROFILE"],
        "compose_hash": chash,
        "images": {"agent": placeholders["AGENT_IMAGE"], "engine": placeholders["ENGINE_IMAGE"]},
        "dstack_os_image": options["DSTACK_OS_IMAGE"],
        "allowed_envs": allowed_envs(options),
        "key_provider": options["KEY_PROVIDER"],
        "dev_miner_key": bool(options["DEV_MINER_KEY"]),
        "preload_images": options["PRELOAD_IMAGES"],
        "restart_after_s": options["RESTART_AFTER_S"],
        "reboot_after_s": options["REBOOT_AFTER_S"],
        "manifest_version": MANIFEST_VERSION,
    }
    return {
        "docker_compose": compose_yaml,
        "app_compose": app_bytes,
        "compose_hash": chash,
        "record": record,
    }


def write_release(values: Mapping[str, Any], out: Path, allow_tags: bool = False) -> str:
    rel = build_release(values, allow_tags)
    out.mkdir(parents=True, exist_ok=True)
    (out / "docker-compose.yml").write_text(rel["docker_compose"])
    (out / "app-compose.json").write_bytes(rel["app_compose"])  # exact bytes: hashed as-is
    (out / "compose-hash.txt").write_text(rel["compose_hash"] + "\n")
    (out / "release.json").write_text(json.dumps(rel["record"], indent=2, sort_keys=True) + "\n")
    return str(rel["compose_hash"])


# ---- CLI ---------------------------------------------------------------------------------------


def _read_values(path: Path) -> dict[str, Any]:
    values = json.loads(path.read_text())
    if not isinstance(values, dict):
        raise ReleaseError(f"{path} must be a JSON object of values")
    return values


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="release.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="render compose + app-compose.json + hash")
    r.add_argument("--values", required=True, type=Path)
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--allow-tags", action="store_true", help="dev only: accept image tags")
    rs = sub.add_parser(
        "render-operator",
        help="render an operator-attested box's plain compose file",
        description=OPERATOR_RENDER_HELP,
    )
    rs.add_argument("--values", required=True, type=Path)
    rs.add_argument("--out", required=True, type=Path)
    t = sub.add_parser("template", help="(re)generate the committed compose templates")
    t.add_argument("--dir", required=True, type=Path)
    args = p.parse_args(argv)
    try:
        if args.cmd == "render":
            print(write_release(_read_values(args.values), args.out, args.allow_tags))
        elif args.cmd == "render-operator":
            text = render_operator(_read_values(args.values))
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "docker-compose.yml").write_text(text)
        else:
            args.dir.mkdir(parents=True, exist_ok=True)
            (args.dir / "docker-compose.template.yml").write_text(render_template(True))
            (args.dir / "docker-compose.cpu.template.yml").write_text(render_template(False))
            (args.dir / "docker-compose.operator.template.yml").write_text(
                render_operator_template()
            )
            (args.dir / "docker-compose.operator-training.template.yml").write_text(
                render_operator_template(training=True)
            )
    except (ReleaseError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
