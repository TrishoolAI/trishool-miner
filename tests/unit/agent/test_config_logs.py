from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.config import AgentConfig, ConfigError, split_keys
from trishool_miner.agent.logs import JsonFormatter, event_extra, log_event, register_secret
from trishool_miner.agent.ssh.config import SshConfig
from trishool_miner.protocol.signing import to_text

PUB = to_text(b"\x01" * 32)
ENV = {
    "TRISHOOL_LINE_URL": "wss://platform.example/v1/box/connect",
    "TRISHOOL_CONTROL_PUBKEY": PUB,
    "TRISHOOL_MINER_KEY": "trmk_supersecret",
}


def test_from_env_defaults_and_mask() -> None:
    cfg = AgentConfig.from_env(ENV)
    assert cfg.gpu_every == 4 and cfg.backup_after == 3 and cfg.max_in_flight == 128
    assert (cfg.backoff_base_s, cfg.backoff_cap_s) == (1, 10)
    assert (cfg.refusal_backoff_s, cfg.refusal_backoff_cap_s) == (30, 900)
    assert (cfg.standdown_recheck_s, cfg.standdown_recheck_cap_s) == (60, 900)
    assert (cfg.ping_interval_s, cfg.ping_timeout_s) == (20, 30)
    assert cfg.max_message_bytes == 64 * 1024 * 1024
    assert (cfg.restart_after_s, cfg.reboot_after_s) == (300, 900)
    assert cfg.tee_mode == "dstack"
    assert str(cfg.state_file) == "/data/.trishool/line-state.json"
    assert "trmk_supersecret" not in repr(cfg) and "trmk_supersecret" not in str(cfg)
    assert cfg.miner_key == "trmk_supersecret"
    assert cfg.ssh_principal == "trishool-ops"
    ssh = SshConfig(ca_public_keys=[])
    assert ssh.principal == "trishool-ops" and ssh.max_sessions == 2


def test_stood_down_recheck_waits_come_from_env() -> None:
    env = {
        **ENV,
        "TRISHOOL_STANDDOWN_RECHECK_S": "60",
        "TRISHOOL_STANDDOWN_RECHECK_CAP_S": "600",
    }
    cfg = AgentConfig.from_env(env)
    assert (cfg.standdown_recheck_s, cfg.standdown_recheck_cap_s) == (60, 600)
    zero = {**ENV, "TRISHOOL_STANDDOWN_RECHECK_S": "0", "TRISHOOL_STANDDOWN_RECHECK_CAP_S": "0"}
    cfg = AgentConfig.from_env(zero)
    assert (cfg.standdown_recheck_s, cfg.standdown_recheck_cap_s) == (60, 60)  # no tight loop


def test_engine_no_progress_window_comes_from_env_with_a_floor() -> None:
    assert AgentConfig.from_env(ENV).engine_no_progress_s == 30.0
    cfg = AgentConfig.from_env({**ENV, "TRISHOOL_ENGINE_NO_PROGRESS_S": "1800"})
    assert cfg.engine_no_progress_s == 1800.0
    assert (
        AgentConfig.from_env({**ENV, "TRISHOOL_ENGINE_NO_PROGRESS_S": "1"}).engine_no_progress_s
        == 10.0
    )


def test_state_file_defaults_under_data_dir_and_env_wins(tmp_path: Any) -> None:
    cfg = AgentConfig.from_env({**ENV, "TRISHOOL_DATA_DIR": str(tmp_path)})
    assert cfg.state_file == tmp_path / ".trishool" / "line-state.json"
    direct = AgentConfig(line_url=ENV["TRISHOOL_LINE_URL"], control_pubkey=PUB, data_dir=tmp_path)
    assert direct.state_file == cfg.state_file
    explicit = AgentConfig.from_env(
        {**ENV, "TRISHOOL_DATA_DIR": str(tmp_path), "TRISHOOL_STATE_FILE": "/x/state.json"}
    )
    assert str(explicit.state_file) == "/x/state.json"


def test_env_overrides_and_ssh_keys() -> None:
    cfg = AgentConfig.from_env(
        {
            **ENV,
            "TRISHOOL_SSH_CA_PUBKEYS": "ssh-ed25519 AAA ca1;ssh-ed25519 BBB ca2\n\nssh-ed25519 CCC",
            "TRISHOOL_MAX_IN_FLIGHT": "7",
            "TRISHOOL_TEE_MODE": "fake",
        }
    )
    assert len(cfg.ssh_ca_pubkeys) == 3
    assert not cfg.gpu_report  # off unless the image switches it on
    assert cfg.max_in_flight == 7 and cfg.tee_mode == "fake"
    assert split_keys(None) == []


HARDWARE_LINES = {
    "TRISHOOL_DECLARED_PROFILE": "4xB300",
    "TRISHOOL_EXPECT_GPUS": "false",
    "TRISHOOL_GPU_PROOF": "ppcie",
    "TRISHOOL_GPU_COUNT": "4",
    "TRISHOOL_NVSWITCH_COUNT": "0",
}


def test_the_gpu_proof_is_always_detected(tmp_path: Path) -> None:
    assert AgentConfig.from_env(ENV, dev_dir=tmp_path).gpu_proof == "auto"


@pytest.mark.parametrize(
    ("nodes", "expected"),
    [((), False), (("nvidiactl",), True), (("nvidia0",), True), (("nvidia-nvswitch0",), False)],
    ids=["cpu-box", "control-node", "gpu-node", "switch-only"],
)
def test_gpus_are_expected_only_when_the_container_was_given_gpu_devices(
    tmp_path: Path, nodes: tuple[str, ...], expected: bool
) -> None:
    for node in nodes:
        (tmp_path / node).touch()

    assert AgentConfig.from_env(ENV, dev_dir=tmp_path).expect_gpus is expected


def test_an_old_composes_hardware_lines_are_kept_for_the_log_and_never_used(
    tmp_path: Path,
) -> None:
    (tmp_path / "nvidiactl").touch()

    cfg = AgentConfig.from_env({**ENV, **HARDWARE_LINES}, dev_dir=tmp_path)

    assert cfg.hardware_env == HARDWARE_LINES
    assert cfg.expect_gpus and cfg.gpu_proof == "auto"
    assert set(HARDWARE_LINES) <= set(cfg.redundant_env)


@pytest.mark.parametrize(
    "patch",
    [{"TRISHOOL_GPU_PROOF": "none"}, {"TRISHOOL_GPU_COUNT": "8.0"}, {"TRISHOOL_GPU_COUNT": ""}],
    ids=["unknown-proof", "not-whole", "empty"],
)
def test_odd_hardware_lines_never_stop_the_agent(tmp_path: Path, patch: dict[str, str]) -> None:
    assert AgentConfig.from_env({**ENV, **patch}, dev_dir=tmp_path).gpu_proof == "auto"


@pytest.mark.parametrize(
    "patch",
    [
        {"TRISHOOL_LINE_URL": "ws://insecure/x"},
        {"TRISHOOL_LINE_URL": "https://nope"},
        {"TRISHOOL_LINE_BACKUP_URL": "ws://insecure/x"},
        {"TRISHOOL_CONTROL_PUBKEY": "short"},
        {"TRISHOOL_MINER_KEY": ""},
        {"TRISHOOL_TEE_MODE": "bogus"},
        {"TRISHOOL_MAX_IN_FLIGHT": "0"},
        {"TRISHOOL_MAX_IN_FLIGHT": "257"},
    ],
)
def test_validation(patch: dict[str, str]) -> None:
    with pytest.raises(ConfigError):
        AgentConfig.from_env({**ENV, **patch})


def test_insecure_allowed_only_with_flag() -> None:
    env = {**ENV, "TRISHOOL_LINE_URL": "ws://127.0.0.1:1/x", "TRISHOOL_ALLOW_INSECURE_LINE": "1"}
    assert AgentConfig.from_env(env).allow_insecure


def test_log_event_whitelist_and_secret_scrub() -> None:
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.setFormatter(JsonFormatter())
    lg = logging.getLogger("trishool_test_logs")
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    register_secret("sekrit-value-123")
    fields: dict[str, Any] = {
        "request_id": "r1",
        "code": "x",
        "prompt": "hello",
        "messages": ["a"],
        "key": "k",
    }
    log_event(lg, "evt", **fields)
    lg.info("free text sekrit-value-123 here")
    first, second = (json.loads(x) for x in buf.getvalue().splitlines())
    assert first["event"] == "evt" and first["request_id"] == "r1" and first["code"] == "x"
    assert not {"prompt", "messages", "key"} & set(first)
    assert "sekrit-value-123" not in buf.getvalue()
    assert set(second) == {"ts", "level", "logger", "event"}


def _raise_with_prompt_text() -> None:
    raise ValueError("the user asked: what is the launch code")


def test_a_logged_exception_keeps_its_type_and_code_locations_never_its_message() -> None:
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(JsonFormatter())
    lg = logging.getLogger("trishool_test_exc")
    lg.addHandler(handler)
    lg.setLevel(logging.DEBUG)
    lg.propagate = False

    try:
        _raise_with_prompt_text()
    except ValueError:
        lg.warning(
            "request_failed", exc_info=True, extra=event_extra("request_failed", request_id="r1")
        )

    line = json.loads(buf.getvalue())
    assert (line["event"], line["request_id"], line["error_type"]) == (
        "request_failed",
        "r1",
        "ValueError",
    )
    assert line["stack"][-1].startswith("test_config_logs.py:")
    assert line["stack"][-1].endswith(" _raise_with_prompt_text")
    assert "launch code" not in buf.getvalue() and "raise ValueError" not in buf.getvalue()


def test_boot_id_file_overrides_kernel_boot_id(tmp_path: Any) -> None:
    from trishool_miner.agent.line.watchdog import read_boot_id

    f = tmp_path / "boot"
    f.write_text("boot-A\n")
    cfg = AgentConfig.from_env({**ENV, "TRISHOOL_BOOT_ID_FILE": str(f)})
    assert cfg.boot_id_file == f and read_boot_id(cfg.boot_id_file) == "boot-A"
    assert AgentConfig.from_env(ENV).boot_id_file is None
    assert read_boot_id(tmp_path / "missing")  # falls back to a per-process id


def test_operator_mode_reads_the_image_digests_from_env() -> None:
    cfg = AgentConfig.from_env(
        {
            **ENV,
            "TRISHOOL_TEE_MODE": "operator",
            "TRISHOOL_AGENT_IMAGE_DIGEST": "sha256:" + "a" * 64,
            "TRISHOOL_ENGINE_IMAGE_DIGEST": "sha256:" + "b" * 64,
        }
    )

    assert cfg.tee_mode == "operator"
    assert (cfg.agent_image_digest, cfg.engine_image_digest) == (
        "sha256:" + "a" * 64,
        "sha256:" + "b" * 64,
    )


def test_an_unknown_tee_mode_is_refused() -> None:
    with pytest.raises(ConfigError, match="TRISHOOL_TEE_MODE"):
        AgentConfig.from_env({**ENV, "TRISHOOL_TEE_MODE": "none"})


def test_the_miner_key_can_come_from_a_secret_file(tmp_path: Any) -> None:
    secret = tmp_path / "miner_key"
    secret.write_text("trmk_fromfile\n")
    secret.chmod(0o400)
    env = {k: v for k, v in ENV.items() if k != "TRISHOOL_MINER_KEY"}

    cfg = AgentConfig.from_env({**env, "TRISHOOL_MINER_KEY_FILE": str(secret)})

    assert cfg.miner_key == "trmk_fromfile"


def test_the_miner_key_from_both_env_and_file_is_refused(tmp_path: Any) -> None:
    secret = tmp_path / "miner_key"
    secret.write_text("trmk_fromfile")

    with pytest.raises(ConfigError, match="not both"):
        AgentConfig.from_env({**ENV, "TRISHOOL_MINER_KEY_FILE": str(secret)})


def test_an_unreadable_miner_key_file_is_refused(tmp_path: Any) -> None:
    env = {k: v for k, v in ENV.items() if k != "TRISHOOL_MINER_KEY"}

    with pytest.raises(ConfigError, match="unreadable"):
        AgentConfig.from_env({**env, "TRISHOOL_MINER_KEY_FILE": str(tmp_path / "missing")})


def test_an_unset_or_empty_tee_mode_stays_tee_never_operator() -> None:
    assert AgentConfig.from_env(ENV).tee_mode == "dstack"
    assert AgentConfig.from_env({**ENV, "TRISHOOL_TEE_MODE": ""}).tee_mode == "dstack"


@pytest.mark.parametrize("mode", ["Operator", "OPERATOR", " operator", "operator ", "self", " "])
def test_a_tee_mode_that_is_almost_operator_is_refused(mode: str) -> None:
    with pytest.raises(ConfigError, match="TRISHOOL_TEE_MODE"):
        AgentConfig.from_env({**ENV, "TRISHOOL_TEE_MODE": mode})


def _secret(tmp_path: Any, data: bytes, mode: int = 0o400) -> Any:
    secret = tmp_path / "miner_key"
    secret.write_bytes(data)
    secret.chmod(mode)
    return secret


@pytest.mark.parametrize("mode", [0o440, 0o404, 0o644, 0o600 | 0o004])
def test_a_miner_key_file_others_can_read_is_refused(tmp_path: Any, mode: int) -> None:
    env = {k: v for k, v in ENV.items() if k != "TRISHOOL_MINER_KEY"}
    secret = _secret(tmp_path, b"trmk_fromfile", mode)

    with pytest.raises(ConfigError, match="TRISHOOL_MINER_KEY_FILE is readable by others"):
        AgentConfig.from_env({**env, "TRISHOOL_MINER_KEY_FILE": str(secret)})


def test_an_empty_miner_key_file_is_named_as_empty(tmp_path: Any) -> None:
    env = {k: v for k, v in ENV.items() if k != "TRISHOOL_MINER_KEY"}
    secret = _secret(tmp_path, b"  \n")

    with pytest.raises(ConfigError, match="TRISHOOL_MINER_KEY_FILE is empty"):
        AgentConfig.from_env({**env, "TRISHOOL_MINER_KEY_FILE": str(secret)})


def test_a_miner_key_file_that_is_not_text_is_refused_not_a_crash(tmp_path: Any) -> None:
    env = {k: v for k, v in ENV.items() if k != "TRISHOOL_MINER_KEY"}
    secret = _secret(tmp_path, b"\xff\xfe\x00")

    with pytest.raises(ConfigError, match="TRISHOOL_MINER_KEY_FILE is not text"):
        AgentConfig.from_env({**env, "TRISHOOL_MINER_KEY_FILE": str(secret)})


def test_the_gpu_setup_report_is_on_by_default_and_switched_off_by_its_setting() -> None:
    assert AgentConfig.from_env(ENV).gpu_setup
    assert not AgentConfig.from_env({**ENV, "TRISHOOL_GPU_SETUP": "0"}).gpu_setup


def test_the_operator_gpu_setup_is_switched_on_only_by_its_setting() -> None:
    assert not AgentConfig.from_env(ENV).operator_gpu_setup
    assert AgentConfig.from_env({**ENV, "TRISHOOL_OPERATOR_GPU_SETUP": "1"}).operator_gpu_setup


def test_the_gpu_self_report_is_switched_on_only_by_its_setting() -> None:
    cfg = AgentConfig.from_env({**ENV, "TRISHOOL_GPU_REPORT": "1"})

    assert cfg.gpu_report
