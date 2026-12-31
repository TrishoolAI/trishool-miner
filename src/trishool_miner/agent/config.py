"""Agent configuration: the image's defaults file, an optional second network (TRISHOOL_ENV), then
the environment (measured compose file + Miner Key). The Miner Key only ever comes from the
environment or its secret file, never from a defaults file."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from trishool_miner.protocol import signing
from trishool_miner.protocol.messages import MAX_FRAME_BYTES

# The platform counts a declared value above this as this.
MAX_IN_FLIGHT_LIMIT = 256
DEFAULT_STATE_RELPATH = Path(".trishool") / "line-state.json"
DEFAULTS_DIR = Path("/etc/trishool")
_ENV_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
_SETTING = re.compile(r"TRISHOOL_[A-Z0-9_]+")
# Hardware the agent detects itself: never read from the
# environment. An old compose that still sets one starts; the value is logged and the measured
# hardware wins (`hardware_env`).
HARDWARE_ENV = (
    "TRISHOOL_DECLARED_PROFILE",
    "TRISHOOL_EXPECT_GPUS",
    "TRISHOOL_GPU_PROOF",
    "TRISHOOL_GPU_COUNT",
    "TRISHOOL_NVSWITCH_COUNT",
)
UNUSED_ENV = frozenset(HARDWARE_ENV)
# The device nodes NVIDIA's container runtime puts in a container it gave GPUs to.
GPU_DEVICE_GLOBS = ("nvidiactl", "nvidia[0-9]*")
DEV_DIR = Path("/dev")
GPU_PROOFS = ("auto", "boot_record", "ppcie")


def gpu_devices_present(dev_dir: Path = DEV_DIR) -> bool:
    """Whether the container was given GPUs: the compose's GPU reservation makes the runtime add
    /dev/nvidiactl and /dev/nvidiaN. A CPU box has neither. Measured, never declared."""
    return any(any(Path(dev_dir).glob(pattern)) for pattern in GPU_DEVICE_GLOBS)


class ConfigError(ValueError):
    pass


def _truthy(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def split_keys(value: str | None) -> list[str]:
    """Split a newline/semicolon separated list of OpenSSH public keys."""
    if not value:
        return []
    out: list[str] = []
    for part in value.replace(";", "\n").splitlines():
        part = part.strip()
        if part:
            out.append(part)
    return out


def read_env_file(path: Path) -> dict[str, str]:
    """`TRISHOOL_NAME=value` lines; `#` comments and blank lines skipped; one pair of quotes off.
    Refuses the Miner Key and any other name: a defaults file only carries our settings."""
    out: dict[str, str] = {}
    for number, raw in enumerate(Path(path).read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if not sep or not _SETTING.fullmatch(name):
            raise ConfigError(f"{path} line {number}: not a TRISHOOL_ setting")
        if name.startswith("TRISHOOL_MINER_KEY"):
            raise ConfigError(f"{path} line {number}: the Miner Key never goes in a defaults file")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[name] = value
    return out


def image_defaults(env: Mapping[str, str], defaults_dir: Path) -> dict[str, str]:
    """The image's `box.env`, then `env/<TRISHOOL_ENV>.env` on top when TRISHOOL_ENV is set."""
    defaults: dict[str, str] = {}
    box = Path(defaults_dir) / "box.env"
    if box.is_file():
        defaults.update(read_env_file(box))
    name = env.get("TRISHOOL_ENV", "")
    if name:
        overlay = Path(defaults_dir) / "env" / f"{name}.env"
        if not _ENV_NAME.fullmatch(name) or not overlay.is_file():
            raise ConfigError(f"TRISHOOL_ENV={name!r}: this image has no such network")
        defaults.update(read_env_file(overlay))
    return defaults


def layered_env(env: Mapping[str, str], defaults_dir: Path) -> dict[str, str]:
    """Image defaults < TRISHOOL_ENV overlay < the environment (an empty value counts as unset)."""
    merged = image_defaults(env, defaults_dir)
    merged.update({name: value for name, value in env.items() if value != ""})
    return merged


def _check_url(name: str, url: str, allow_insecure: bool) -> None:
    scheme = urlparse(url).scheme
    if scheme == "wss":
        return
    if scheme == "ws" and allow_insecure:
        return
    raise ConfigError(f"{name} must be a wss:// URL")


def _miner_key(value: str, path: str) -> str:
    """From the environment, or from a secret file (an operator-attested box's compose)."""
    if value and path:
        raise ConfigError("set TRISHOOL_MINER_KEY or TRISHOOL_MINER_KEY_FILE, not both")
    if not path:
        return value
    try:
        with open(path, "rb") as file:
            mode = os.fstat(file.fileno()).st_mode
            raw = file.read()
    except OSError as exc:
        raise ConfigError("TRISHOOL_MINER_KEY_FILE is unreadable") from exc
    # The compose asks for 0400 owned by the agent's uid; a key others can read is refused.
    if mode & 0o077:
        raise ConfigError("TRISHOOL_MINER_KEY_FILE is readable by others (make it mode 0400)")
    try:
        key = raw.decode().strip()
    except UnicodeDecodeError as exc:
        raise ConfigError("TRISHOOL_MINER_KEY_FILE is not text") from exc
    if not key:
        raise ConfigError("TRISHOOL_MINER_KEY_FILE is empty")
    return key


@dataclass
class AgentConfig:
    line_url: str
    control_pubkey: str  # b64url Ed25519
    miner_key: str = field(repr=False, default="")
    line_backup_url: str | None = None
    ssh_ca_pubkeys: list[str] = field(default_factory=list)
    ssh_principal: str = "trishool-ops"
    confidential: bool = False
    box_release_id: str = "dev"
    patch_id: str | None = None
    data_dir: Path = Path("/data")
    dstack_socket: str = "/var/run/dstack.sock"
    engine_url: str = "http://engine:8000"
    kv_events_url: str = "tcp://engine:5557"
    # Measured at start (gpu_devices_present), never read from the environment.
    expect_gpus: bool = True
    # Operator mode: sign an NVML GPU self-report into each proof. Off by default: a platform
    # that doesn't accept `gpu_report` refuses the whole statement.
    gpu_report: bool = False
    # Operator mode: sign the NVML GPU setup (NVLinks, fabric; no serials) into each proof. Off
    # by default: a platform that doesn't accept the statement's `gpu_setup` refuses it whole.
    operator_gpu_setup: bool = False
    # TEE boxes: send the NVML GPU setup self-report with each full GPU proof. On by default;
    # off once dstack reports these facts itself.
    gpu_setup: bool = True
    # How the box proves its GPUs. from_env always sets `auto`: the collector picks the proof
    # from what it measures (attest/collector.py `detect_gpu_plan`). A forced boot_record (this
    # default) or ppcie is for tests that build a config by hand.
    gpu_proof: str = "boot_record"
    state_file: Path = None  # type: ignore[assignment]  # resolved from data_dir
    reboot_command: str = ""
    boot_id_file: Path | None = None  # tests: stand-in for /proc/sys/kernel/random/boot_id
    tee_mode: str = "dstack"  # 'dstack' | 'fake' | 'operator' (operator-attested: no TEE)
    # operator mode: the digests of the images this box runs, written into its compose file.
    agent_image_digest: str = ""
    engine_image_digest: str = ""
    # v1 box: the launcher (the only Docker socket holder); "" on boxes without one.
    launcher_url: str = ""
    # v1 box: the training container's sshd as host:port; "" = no training on this box.
    training_sshd: str = ""
    # The folder the agent writes sshd's authorized_keys and host key/cert into (the training
    # container mounts it read-only), and sshd's log, which shows each login's key.
    training_access_dir: Path = Path("/run/trishool-training")
    training_sshd_log: Path = Path("/run/trishool-training-log/sshd.log")
    allow_insecure: bool = False
    # timing knobs
    gpu_every: int = 4
    backoff_base_s: float = 1.0
    backoff_cap_s: float = 10.0
    refusal_backoff_s: float = 30.0  # first wait after a refusal that may clear; doubles
    refusal_backoff_cap_s: float = 900.0
    standdown_recheck_s: float = 60.0  # first re-check after a permanent refusal; then x2, x5
    standdown_recheck_cap_s: float = 900.0  # every re-check after those three
    backup_after: int = 3
    restart_after_s: float = 300.0
    warm_up_first_try_s: float = 0.0  # dev only test aid; 0: no cut
    # Slow vs stuck S1: a serving engine with requests in flight and no token counter moving
    # this long is stuck. CPU boxes set it high: their first steps on a fresh engine take minutes.
    engine_no_progress_s: float = 30.0
    reboot_after_s: float = 900.0
    # Dev only: one synthetic local fault this long after the first line up of a boot (0: never).
    fault_drill_after_s: float = 0.0
    # Dev only: seconds after the agent starts until proofs treat the launcher as silent for
    # BINDING_FALLBACK_DRILL_S (binding-1 fallback, shown live). 0 = never.
    binding_fallback_drill_after_s: float = 0.0
    # How the watchdog heals a local fault: "container" (own-host releases) restarts the engine and
    # agent containers; "" (default, Phala) keeps the reboot chain.
    fault_heal: str = ""
    # When this leased test box is deleted, unix ms; 0: it is not leased, or does not know.
    deletes_at_ms: int = 0
    watchdog_interval_s: float = 5.0
    handshake_timeout_s: float = 30.0
    admit_timeout_s: float = 120.0
    weights_key_timeout_s: float = 120.0
    ping_interval_s: float = 20.0
    ping_timeout_s: float = 30.0
    open_timeout_s: float = 15.0
    max_message_bytes: int = MAX_FRAME_BYTES
    # answers run at once; declared in `hello`, enforced by the server. 128 from the 27 Dec window
    # (64 before): the gateway's KV booking and 95% cache rules still stop a box overfilling.
    max_in_flight: int = 128
    # Set in the environment though the image already carries them (or never read): logged once.
    redundant_env: tuple[str, ...] = ()
    # Hardware values an old compose still sets ({name: value}): logged, never used.
    hardware_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.state_file = (
            self.data_dir / DEFAULT_STATE_RELPATH
            if self.state_file is None
            else Path(self.state_file)
        )
        if not self.line_url or not self.control_pubkey:
            raise ConfigError(
                "this image has no platform address or key: TRISHOOL_LINE_URL and "
                "TRISHOOL_CONTROL_PUBKEY are required (staff: TRISHOOL_ENV)"
            )
        _check_url("TRISHOOL_LINE_URL", self.line_url, self.allow_insecure)
        if self.line_backup_url:
            _check_url("TRISHOOL_LINE_BACKUP_URL", self.line_backup_url, self.allow_insecure)
        else:
            self.line_backup_url = None
        if self.tee_mode not in {"dstack", "fake", "operator"}:
            raise ConfigError("TRISHOOL_TEE_MODE must be 'dstack', 'fake' or 'operator'")
        if self.gpu_proof not in GPU_PROOFS:
            raise ConfigError(f"gpu_proof must be one of {', '.join(GPU_PROOFS)}")
        if not 1 <= self.max_in_flight <= MAX_IN_FLIGHT_LIMIT:
            raise ConfigError(f"TRISHOOL_MAX_IN_FLIGHT must be 1 to {MAX_IN_FLIGHT_LIMIT}")
        try:
            signing.load_public_key(self.control_pubkey)
        except ValueError as exc:
            raise ConfigError("TRISHOOL_CONTROL_PUBKEY is not a valid Ed25519 key") from exc
        if self.confidential and self.ssh_ca_pubkeys:
            raise ConfigError("a confidential agent cannot have SSH CA keys")

    @property
    def control_key(self) -> Ed25519PublicKey:
        return signing.load_public_key(self.control_pubkey)

    def __repr__(self) -> str:
        masked = "***" if self.miner_key else "<unset>"
        return (
            f"AgentConfig(line_url={self.line_url!r}, backup={self.line_backup_url!r}, "
            f"box_release_id={self.box_release_id!r}, tee_mode={self.tee_mode!r}, "
            f"miner_key={masked})"
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, dev_dir: Path = DEV_DIR) -> AgentConfig:
        given = os.environ if env is None else env
        defaults_dir = Path(given.get("TRISHOOL_DEFAULTS_DIR") or DEFAULTS_DIR)
        defaults = image_defaults(given, defaults_dir)
        e = layered_env(given, defaults_dir)
        redundant = sorted(
            name
            for name, value in given.items()
            if name in UNUSED_ENV or (value != "" and defaults.get(name) == value)
        )

        def get(name: str, default: str = "") -> str:
            v = e.get(name)
            return default if v is None or v == "" else v

        def num(name: str, default: float) -> float:
            try:
                return float(get(name, str(default)))
            except ValueError as exc:
                raise ConfigError(f"{name} must be a number") from exc

        miner_key = _miner_key(get("TRISHOOL_MINER_KEY"), get("TRISHOOL_MINER_KEY_FILE"))
        if not miner_key:
            raise ConfigError("TRISHOOL_MINER_KEY is required")
        data_dir = Path(get("TRISHOOL_DATA_DIR", "/data"))
        return cls(
            line_url=get("TRISHOOL_LINE_URL"),
            line_backup_url=get("TRISHOOL_LINE_BACKUP_URL") or None,
            control_pubkey=get("TRISHOOL_CONTROL_PUBKEY"),
            ssh_ca_pubkeys=split_keys(e.get("TRISHOOL_SSH_CA_PUBKEYS")),
            ssh_principal=get("TRISHOOL_SSH_PRINCIPAL", "trishool-ops"),
            confidential=_truthy(e.get("TRISHOOL_CONFIDENTIAL"), False),
            miner_key=miner_key,
            box_release_id=get("TRISHOOL_BOX_RELEASE_ID", "dev"),
            patch_id=get("TRISHOOL_PATCH_ID") or None,
            data_dir=data_dir,
            dstack_socket=get("TRISHOOL_DSTACK_SOCKET", "/var/run/dstack.sock"),
            engine_url=get("TRISHOOL_ENGINE_URL", "http://engine:8000"),
            kv_events_url=get("TRISHOOL_KV_EVENTS_URL", "tcp://engine:5557"),
            expect_gpus=gpu_devices_present(dev_dir),
            gpu_report=_truthy(e.get("TRISHOOL_GPU_REPORT"), False),
            operator_gpu_setup=_truthy(e.get("TRISHOOL_OPERATOR_GPU_SETUP"), False),
            gpu_setup=_truthy(e.get("TRISHOOL_GPU_SETUP"), True),
            gpu_proof="auto",
            state_file=Path(get("TRISHOOL_STATE_FILE", str(data_dir / DEFAULT_STATE_RELPATH))),
            reboot_command=get("TRISHOOL_REBOOT_COMMAND"),
            boot_id_file=Path(get("TRISHOOL_BOOT_ID_FILE"))
            if get("TRISHOOL_BOOT_ID_FILE")
            else None,
            tee_mode=get("TRISHOOL_TEE_MODE", "dstack"),
            agent_image_digest=get("TRISHOOL_AGENT_IMAGE_DIGEST"),
            engine_image_digest=get("TRISHOOL_ENGINE_IMAGE_DIGEST"),
            launcher_url=get("TRISHOOL_LAUNCHER_URL"),
            training_sshd=get("TRISHOOL_TRAINING_SSHD"),
            training_access_dir=Path(get("TRISHOOL_TRAINING_ACCESS_DIR", "/run/trishool-training")),
            training_sshd_log=Path(
                get("TRISHOOL_TRAINING_SSHD_LOG", "/run/trishool-training-log/sshd.log")
            ),
            allow_insecure=_truthy(e.get("TRISHOOL_ALLOW_INSECURE_LINE"), False),
            gpu_every=int(num("TRISHOOL_GPU_EVERY", 4)),
            backoff_base_s=num("TRISHOOL_BACKOFF_BASE_S", 1.0),
            backoff_cap_s=num("TRISHOOL_BACKOFF_CAP_S", 10.0),
            refusal_backoff_s=num("TRISHOOL_REFUSAL_BACKOFF_S", 30.0),
            refusal_backoff_cap_s=num("TRISHOOL_REFUSAL_BACKOFF_CAP_S", 900.0),
            # at least a minute: a stood-down box never redials in a tight loop
            standdown_recheck_s=max(num("TRISHOOL_STANDDOWN_RECHECK_S", 60.0), 60.0),
            standdown_recheck_cap_s=max(num("TRISHOOL_STANDDOWN_RECHECK_CAP_S", 900.0), 60.0),
            max_in_flight=int(num("TRISHOOL_MAX_IN_FLIGHT", 128)),
            backup_after=int(num("TRISHOOL_BACKUP_AFTER", 3)),
            restart_after_s=num("TRISHOOL_RESTART_AFTER_S", 300.0),
            warm_up_first_try_s=num("TRISHOOL_WARM_UP_FIRST_TRY_S", 0.0),
            engine_no_progress_s=max(num("TRISHOOL_ENGINE_NO_PROGRESS_S", 30.0), 10.0),
            reboot_after_s=num("TRISHOOL_REBOOT_AFTER_S", 900.0),
            fault_drill_after_s=max(num("TRISHOOL_FAULT_DRILL_AFTER_S", 0.0), 0.0),
            binding_fallback_drill_after_s=max(
                num("TRISHOOL_BINDING_FALLBACK_DRILL_AFTER_S", 0.0), 0.0
            ),
            fault_heal=(get("TRISHOOL_FAULT_HEAL") or "").strip().lower(),
            deletes_at_ms=int(num("TRISHOOL_DELETES_AT_MS", 0)),
            redundant_env=tuple(redundant),
            hardware_env={name: e[name] for name in HARDWARE_ENV if e.get(name)},
        )
