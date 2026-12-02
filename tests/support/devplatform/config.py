"""Dev platform configuration (TOML file and/or CLI flags)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.protocol.signing import private_key_bytes, private_key_from_bytes


class ConfigError(ValueError):
    pass


@dataclass
class MinerEntry:
    key: str  # the Miner Key as the box sends it in hello (trmk_...)
    miner_key_id: str
    hotkey: str


def _port(spec: str) -> tuple[str, int]:
    host, _, port = spec.rpartition(":")
    return host or "127.0.0.1", int(port)


@dataclass
class DevConfig:
    listen: str = "127.0.0.1:8443"  # box connector (ws://, or wss:// with tls_cert/tls_key)
    admin_listen: str = "127.0.0.1:8444"  # admin + /v1/chat/completions, localhost only
    weights_listen: str = "127.0.0.1:8445"  # ciphertext server (what the box downloads from)
    weights_public_url: str | None = None  # base the box uses; default http://<weights_listen>
    tls_cert: str | None = None
    tls_key: str | None = None
    control_key: str = "control.key"
    state_dir: str = "devplatform-state"
    miners: list[MinerEntry] = field(default_factory=list)
    # model release (directory produced by `python -m trishool_miner.agent.weights.cli encrypt`)
    model_dir: str | None = None
    data_key_file: str | None = None
    engine_settings: dict[str, Any] = field(default_factory=dict)
    auto_declare_model: bool = False
    # liveness
    heartbeat_s: int = 15  # `admitted.heartbeat_s`: how often the box must send `heartbeat`
    offline_after_s: float = 120.0
    offline_check_s: float = 1.0
    recheck_min_s: float | None = None  # random recheck interval, disabled when None
    recheck_max_s: float | None = None
    recheck_window_s: float = 60.0
    # admission
    challenge_ttl_s: float = 60.0
    allow_fake_quotes: bool = True
    require_gpus: bool = True
    dstack_verifier_url: str | None = None
    expected_compose_hashes: list[str] = field(default_factory=list)  # empty: accept any, record
    # transport
    encrypt_line: bool = False  # aes-256-gcm after admitted; false keeps signed JSON (`enc: none`)
    ping_interval_s: float | None = 20.0
    request_timeout_s: float = 300.0
    base_dir: str = "."  # relative paths resolve here (config file directory)

    def path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else Path(self.base_dir) / p

    @property
    def listen_addr(self) -> tuple[str, int]:
        return _port(self.listen)

    @property
    def admin_addr(self) -> tuple[str, int]:
        return _port(self.admin_listen)

    @property
    def weights_addr(self) -> tuple[str, int]:
        return _port(self.weights_listen)

    def miner_by_key(self, key: str) -> MinerEntry | None:
        return next((m for m in self.miners if m.key == key), None)

    def load_control_key(self) -> Ed25519PrivateKey:
        return load_key_file(self.path(self.control_key))


def load_key_file(path: Path) -> Ed25519PrivateKey:
    """Ed25519 private key: 32 raw bytes or 64 hex characters."""
    raw = path.read_bytes()
    if len(raw) != 32:
        try:
            raw = bytes.fromhex(raw.decode().strip())
        except ValueError as exc:
            raise ConfigError(f"{path}: not a 32-byte key (raw or hex)") from exc
    return private_key_from_bytes(raw)


def write_key_file(path: Path, key: Ed25519PrivateKey) -> None:
    import os

    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(private_key_bytes(key).hex())


def load_config(path: Path | None, overrides: dict[str, Any] | None = None) -> DevConfig:
    data: dict[str, Any] = {}
    base = Path.cwd()
    if path is not None:
        data = tomllib.loads(path.read_text())
        base = path.resolve().parent
    data.update({k: v for k, v in (overrides or {}).items() if v is not None})
    known = {f.name for f in fields(DevConfig)}
    miners_raw = data.pop("miner", None) or data.pop("miners", None) or []
    extra = set(data) - known
    if extra:
        raise ConfigError(f"unknown config keys: {sorted(extra)}")
    cfg = DevConfig(**data)
    cfg.base_dir = str(base)
    cfg.miners = [m if isinstance(m, MinerEntry) else MinerEntry(**m) for m in miners_raw]
    return cfg
